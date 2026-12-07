// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/l2"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

// D-DEP-13 (SRD MDL-16, PRL-02): a withdrawnSince from before the last
// declaration was left by a lost status write and restarts now; one from this
// withdrawal stands, also while pool.json is still declared, so a removal that
// keeps failing cannot push the bound out.
func TestL2WithdrawalStartFollowsTheLastDeclaration(t *testing.T) {
	now := time.Now().Truncate(time.Second)
	withdrawn := metav1.NewTime(now.Add(-2 * time.Hour))
	declaredBefore := metav1.NewTime(now.Add(-150 * time.Minute))
	declaredAfter := metav1.NewTime(now.Add(-time.Hour))
	for _, test := range []struct {
		name       string
		declaredAt *metav1.Time
		declared   bool
		wantHeld   bool
	}{
		{name: "withdrawnSince predates the last declaration: the withdrawal restarts now and holds", declaredAt: &declaredAfter, declared: true, wantHeld: true},
		{name: "withdrawnSince follows the last declaration, pool.json still declared: it stands and the bound has passed", declaredAt: &declaredBefore, declared: true},
		{name: "no declaredAt recorded: withdrawnSince stands and the bound has passed", declared: true},
		{name: "pool.json already removed: withdrawnSince stands and the bound has passed", declaredAt: &declaredBefore},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A DGD whose spec.l2 was removed, holding the finalizer, with a withdrawnSince two hours old and a one-hour bound")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 3,
				CreationTimestamp: metav1.NewTime(now.Add(-3 * time.Hour)), Finalizers: []string{l2.Finalizer},
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}}},
				Status: v1beta1.DynamoGraphDeploymentStatus{L2: &v1beta1.L2Status{Generation: 1796119200000, WithdrawnSince: withdrawn.DeepCopy(), DeclaredAt: test.declaredAt}}}
			declaration := &corev1.ConfigMap{Name: "graph-l2", Namespace: "ns", Labels: map[string]string{"app.kubernetes.io/component": l2.ComponentLabelValue},
				OwnerReferences: []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}}
			if test.declared {
				declaration.Data = map[string]string{l2.DeclarationFileKey: `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"desired_state":"active","generation":1796119200000}`}
			}
			kube := fake.NewClientBuilder().WithScheme(scheme).WithObjects(dgd, declaration).WithStatusSubresource(dgd).
				WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).Build()
			config := &configv1alpha1.OperatorConfiguration{L2: configv1alpha1.L2Configuration{
				Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
				WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 15 * time.Second}}}
			reconciler := newDGDL2Reconciler(kube, nil, config, l2.NewObserver(kube, nil, time.Second))
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))

			t.Log("Reconcile the withdrawal once")
			before := time.Now()
			result, err := reconciler.Reconcile(t.Context(), dgd)
			require.NoError(t, err)
			require.Equal(t, test.wantHeld, controllerutil.ContainsFinalizer(dgd, l2.Finalizer))
			require.NotNil(t, result.Status)
			require.True(t, test.declaredAt.Equal(result.Status.DeclaredAt))
			if !test.wantHeld {
				t.Log("The recorded start stands, and the released pool's empty declaration goes, since no wired Pod remains")
				require.True(t, withdrawn.Equal(result.Status.WithdrawnSince))
				require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), &corev1.ConfigMap{})))
				return
			}

			t.Log("The withdrawal restarted now: withdrawnSince is fresh, pool.json is removed and the pool is withdrawing")
			require.False(t, result.Status.WithdrawnSince.Time.Before(before.Truncate(time.Second)))
			require.Equal(t, int64(1796119200000), result.Status.Generation)
			require.Equal(t, v1beta1.DGDL2ReasonWithdrawing, result.Accepted.Reason)
			current := &corev1.ConfigMap{}
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), current))
			require.NotContains(t, current.Data, l2.DeclarationFileKey)
		})
	}
}

// D-DEP-03 (SRD MDL-01): a tenant-written generation is reported when the
// operator's declaration replaces it, so once per tenant write; a declaration
// the operator cannot write fails the reconcile instead of warning on every
// retry.
func TestL2ImplausibleGenerationIsReportedOncePerTenantWrite(t *testing.T) {
	for _, test := range []struct {
		name       string
		writable   bool
		wantEvents []int
	}{
		{name: "a writable declaration: replaced and reported once", writable: true, wantEvents: []int{1, 0, 0}},
		{name: "an unwritable declaration: every write fails and nothing is reported", wantEvents: []int{0, 0, 0}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A declared pool whose pool.json a tenant rewrote with generation 2^63")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			created := time.Now().Add(-time.Hour)
			declaredAt := metav1.NewTime(created)
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 2,
				CreationTimestamp: metav1.NewTime(created), Finalizers: []string{l2.Finalizer},
				Spec: v1beta1.DynamoGraphDeploymentSpec{L2: &v1beta1.L2Spec{Models: []string{"m"}}, Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}}},
				Status: v1beta1.DynamoGraphDeploymentStatus{L2: &v1beta1.L2Status{Generation: created.UnixMilli(), DeclaredAt: &declaredAt}}}
			namespace := &corev1.Namespace{Name: "ns", Labels: map[string]string{l2.RoutingKeyLabel: "k"}}
			declaration := &corev1.ConfigMap{Name: "graph-l2", Namespace: "ns", Labels: map[string]string{"app.kubernetes.io/component": l2.ComponentLabelValue},
				OwnerReferences: []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}},
				Data:            map[string]string{l2.DeclarationFileKey: `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"desired_state":"active","generation":9223372036854775808}`}}
			builder := fake.NewClientBuilder().WithScheme(scheme).WithObjects(dgd, namespace, declaration).WithStatusSubresource(dgd).
				WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues)
			if !test.writable {
				builder = builder.WithInterceptorFuncs(interceptor.Funcs{Update: refuseDeclarationUpdate})
			}
			kube := builder.Build()
			config := &configv1alpha1.OperatorConfiguration{L2: configv1alpha1.L2Configuration{
				Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
				WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 15 * time.Second}}}
			recorder := events.NewFakeRecorder(100)
			reconciler := newDGDL2Reconciler(kube, recorder, config, l2.NewObserver(kube, nil, time.Second))

			for i, want := range test.wantEvents {
				t.Log("Reconcile", i+1, "reports", want, "ImplausibleGeneration events")
				require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
				_, err := reconciler.Reconcile(t.Context(), dgd)
				require.Equal(t, test.writable, err == nil, "reconcile error: %v", err)
				got := 0
				for len(recorder.Events) > 0 {
					if strings.Contains(<-recorder.Events, "ImplausibleGeneration") {
						got++
					}
				}
				require.Equal(t, want, got)
			}

			t.Log("A writable declaration holds the operator's generation again")
			if test.writable {
				current := &corev1.ConfigMap{}
				require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), current))
				require.Equal(t, new(uint64(created.UnixMilli())), l2.DeclaredGeneration(current.Data[l2.DeclarationFileKey]))
			}
		})
	}
}

// refuseDeclarationUpdate fails every update of the declaration ConfigMap
// `graph-l2`, as an immutable one or a denying policy would.
func refuseDeclarationUpdate(ctx context.Context, kube client.WithWatch, object client.Object, opts ...client.UpdateOption) error {
	if _, isConfigMap := object.(*corev1.ConfigMap); isConfigMap && object.GetName() == "graph-l2" {
		return apierrors.NewForbidden(corev1.Resource("configmaps"), object.GetName(), errors.New("the ConfigMap is immutable"))
	}
	return kube.Update(ctx, object, opts...)
}

// D-DEP-13 (SRD MDL-16): the retained declaration's requeue backs off with
// the time since the withdrawal started, between the status interval and
// five minutes.
func TestL2RetentionRequeueBacksOff(t *testing.T) {
	now := time.Now()
	for _, test := range []struct {
		name   string
		status *v1beta1.L2Status
		want   time.Duration
	}{
		{name: "no status: the interval", want: 15 * time.Second},
		{name: "no withdrawal recorded: the interval", status: &v1beta1.L2Status{Generation: 1}, want: 15 * time.Second},
		{name: "a fresh withdrawal: the interval", status: &v1beta1.L2Status{WithdrawnSince: &metav1.Time{Time: now.Add(-5 * time.Second)}}, want: 15 * time.Second},
		{name: "a minute in: a minute", status: &v1beta1.L2Status{WithdrawnSince: &metav1.Time{Time: now.Add(-time.Minute)}}, want: time.Minute},
		{name: "hours in: capped at five minutes", status: &v1beta1.L2Status{WithdrawnSince: &metav1.Time{Time: now.Add(-2 * time.Hour)}}, want: 5 * time.Minute},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("The requeue follows the withdrawal's age")
			require.Equal(t, test.want, retentionRequeue(test.status, 15*time.Second, now))
		})
	}
}

// D-DEP-12 (SRD MDL-15, OBS-11), D-DEP-03 (SRD MDL-01): a pool Stargate
// withdrew is reported by one Warning event when L2Routable enters reason
// PoolWithdrawnByStargate, not on every reconcile while it stays there.
func TestL2PoolWithdrawnByStargateEventOnTransition(t *testing.T) {
	for _, test := range []struct {
		name       string
		previous   string
		next       string
		wantEvents int
	}{
		{name: "entering the reason from Member", previous: v1beta1.DGDL2ReasonMember, next: v1beta1.DGDL2ReasonPoolWithdrawnByStargate, wantEvents: 1},
		{name: "entering the reason without an earlier condition", next: v1beta1.DGDL2ReasonPoolWithdrawnByStargate, wantEvents: 1},
		{name: "staying in the reason", previous: v1beta1.DGDL2ReasonPoolWithdrawnByStargate, next: v1beta1.DGDL2ReasonPoolWithdrawnByStargate},
		{name: "leaving the reason", previous: v1beta1.DGDL2ReasonPoolWithdrawnByStargate, next: v1beta1.DGDL2ReasonMember},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A program result initialized from the persisted status")
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", Generation: 4}
			if test.previous != "" {
				dgd.Status.Conditions = []metav1.Condition{{Type: v1beta1.DGDConditionL2Routable, Status: metav1.ConditionFalse, Reason: test.previous, Message: "before"}}
			}
			result := newWorkloadProgramResult(dgd)

			t.Log("Apply the L2 result and count the queued events")
			routable := metav1.Condition{Type: v1beta1.DGDConditionL2Routable, Status: metav1.ConditionFalse, ObservedGeneration: 4, Reason: test.next, Message: "frontend replicas f-0 withdrew the pool"}
			result.applyL2Status(dgdL2Result{Routable: &routable})
			require.Len(t, result.Events, test.wantEvents)
			for _, queued := range result.Events {
				require.Equal(t, corev1.EventTypeWarning, queued.Type)
				require.Equal(t, v1beta1.DGDL2ReasonPoolWithdrawnByStargate, queued.Reason)
				require.Equal(t, routable.Message, queued.Message)
			}
		})
	}
}
