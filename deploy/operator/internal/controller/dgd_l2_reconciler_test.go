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
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/l2"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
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

// D-DEP-13 (SRD MDL-17, PRL-02): a withdrawnAt from before the last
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
		{name: "withdrawnAt predates the last declaration: the withdrawal restarts now and holds", declaredAt: &declaredAfter, declared: true, wantHeld: true},
		{name: "withdrawnAt follows the last declaration, pool.json still declared: it stands and the bound has passed", declaredAt: &declaredBefore, declared: true},
		{name: "no declaredAt recorded: withdrawnAt stands and the bound has passed", declared: true},
		{name: "pool.json already removed: withdrawnAt stands and the bound has passed", declaredAt: &declaredBefore},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A DGD whose spec.l2 was removed, holding the finalizer, with a withdrawnAt two hours old and a one-hour bound")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 3,
				CreationTimestamp: metav1.NewTime(now.Add(-3 * time.Hour)), Finalizers: []string{l2.Finalizer},
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}, {ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker}}},
				Status: v1beta1.DynamoGraphDeploymentStatus{L2: &v1beta1.L2Status{Generation: 1796119200000, WithdrawnAt: withdrawn.DeepCopy(), DeclaredAt: test.declaredAt}}}
			declaration := &corev1.ConfigMap{Name: "graph-l2", Namespace: "ns", Labels: map[string]string{"app.kubernetes.io/component": l2.ComponentLabelValue},
				OwnerReferences: []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}}
			if test.declared {
				declaration.Data = map[string]string{l2.DeclarationFileKey: `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"generation":1796119200000}`}
			}
			kube := fake.NewClientBuilder().WithScheme(scheme).WithObjects(dgd, declaration).WithStatusSubresource(dgd).
				WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).Build()
			config := &configv1alpha1.OperatorConfiguration{Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes}, L2: configv1alpha1.L2Configuration{
				RelayImage: "example/dynamo:1", Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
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
				require.True(t, withdrawn.Equal(result.Status.WithdrawnAt))
				require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), &corev1.ConfigMap{})))
				return
			}

			t.Log("The withdrawal restarted now: withdrawnAt is fresh, pool.json is removed and the pool is withdrawing")
			require.False(t, result.Status.WithdrawnAt.Time.Before(before.Truncate(time.Second)))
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
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}, {ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker}}},
				Status: v1beta1.DynamoGraphDeploymentStatus{L2: &v1beta1.L2Status{Generation: created.UnixMilli(), DeclaredAt: &declaredAt}}}
			namespace := &corev1.Namespace{Name: "ns", Labels: map[string]string{l2.RoutingKeyLabel: "k"}}
			declaration := &corev1.ConfigMap{Name: "graph-l2", Namespace: "ns", Labels: map[string]string{"app.kubernetes.io/component": l2.ComponentLabelValue},
				OwnerReferences: []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}},
				Data:            map[string]string{l2.DeclarationFileKey: `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"generation":9223372036854775808}`}}
			builder := fake.NewClientBuilder().WithScheme(scheme).WithObjects(dgd, namespace, declaration, &corev1.Secret{Name: "graph-l2-feed-tls", Namespace: "ns"}).WithStatusSubresource(dgd).
				WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues)
			if !test.writable {
				builder = builder.WithInterceptorFuncs(interceptor.Funcs{Update: refuseDeclarationUpdate})
			}
			kube := builder.Build()
			config := &configv1alpha1.OperatorConfiguration{Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes}, L2: configv1alpha1.L2Configuration{
				RelayImage: "example/dynamo:1", Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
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

// D-DEP-13 (SRD MDL-17): the retained declaration's requeue backs off with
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
		{name: "a fresh withdrawal: the interval", status: &v1beta1.L2Status{WithdrawnAt: &metav1.Time{Time: now.Add(-5 * time.Second)}}, want: 15 * time.Second},
		{name: "a minute in: a minute", status: &v1beta1.L2Status{WithdrawnAt: &metav1.Time{Time: now.Add(-time.Minute)}}, want: time.Minute},
		{name: "hours in: capped at five minutes", status: &v1beta1.L2Status{WithdrawnAt: &metav1.Time{Time: now.Add(-2 * time.Hour)}}, want: 5 * time.Minute},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("The requeue follows the withdrawal's age")
			require.Equal(t, test.want, retentionRequeue(test.status, 15*time.Second, now))
		})
	}
}

// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): the Pylon Operator's condition
// events: one per L2 condition status or reason change, Normal when it
// becomes True, Warning when it becomes False or changes reason while False,
// none for Unknown, a new message or a removed condition.
func TestL2ConditionTransitionEvents(t *testing.T) {
	for _, test := range []struct {
		name         string
		previous     *metav1.Condition
		next         *metav1.Condition
		wantType     string
		wantReason   string
		wantNoEvents bool
	}{
		{name: "becomes True without an earlier condition", next: &metav1.Condition{Status: metav1.ConditionTrue, Reason: v1beta1.DGDL2ReasonMember},
			wantType: corev1.EventTypeNormal, wantReason: v1beta1.DGDL2ReasonMember},
		{name: "stays True with a new message", previous: &metav1.Condition{Status: metav1.ConditionTrue, Reason: v1beta1.DGDL2ReasonMember, Message: "before"},
			next: &metav1.Condition{Status: metav1.ConditionTrue, Reason: v1beta1.DGDL2ReasonMember}, wantNoEvents: true},
		{name: "becomes False", previous: &metav1.Condition{Status: metav1.ConditionTrue, Reason: v1beta1.DGDL2ReasonMember},
			next: &metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonNotMember}, wantType: corev1.EventTypeWarning, wantReason: v1beta1.DGDL2ReasonNotMember},
		{name: "a new reason while False", previous: &metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonNotMember},
			next:     &metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonPoolWithdrawnByStargate},
			wantType: corev1.EventTypeWarning, wantReason: v1beta1.DGDL2ReasonPoolWithdrawnByStargate},
		{name: "the same reason while False", previous: &metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonPoolWithdrawnByStargate},
			next: &metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonPoolWithdrawnByStargate}, wantNoEvents: true},
		{name: "becomes Unknown", previous: &metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonNotMember},
			next: &metav1.Condition{Status: metav1.ConditionUnknown, Reason: v1beta1.DGDL2ReasonPending}, wantNoEvents: true},
		{name: "removed", previous: &metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonNotMember}, wantNoEvents: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A program result initialized from the persisted status")
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", Generation: 4}
			if test.previous != nil {
				previous := *test.previous
				previous.Type = v1beta1.DGDConditionL2Routable
				dgd.Status.Conditions = []metav1.Condition{previous}
			}
			result := newWorkloadProgramResult(dgd)

			t.Log("Apply the L2 result and read the queued events")
			var routable *metav1.Condition
			if test.next != nil {
				routable = test.next.DeepCopy()
				routable.Type, routable.ObservedGeneration, routable.Message = v1beta1.DGDConditionL2Routable, 4, "frontend replicas f-0"
			}
			result.applyL2Status(dgdL2Result{Routable: routable})
			if test.wantNoEvents {
				require.Empty(t, result.Events)
				return
			}
			require.Len(t, result.Events, 1)
			require.Equal(t, test.wantType, result.Events[0].Type)
			require.Equal(t, test.wantReason, result.Events[0].Reason)
			require.Equal(t, "L2Routable is "+string(routable.Status)+": frontend replicas f-0", result.Events[0].Message)
		})
	}
}

// D-DEP-13 (SRD MDL-17, PRL-02): removing pool.json discards every reading
// begun before it, also when the server applied the removal but the client
// saw it fail, so only a pass begun after the removal releases the
// finalizer; a removal that succeeded is reported with PoolWithdrawing.
func TestL2RemovalInvalidatesEarlierReadings(t *testing.T) {
	for _, test := range []struct {
		name          string
		failAfterSave bool
		wantEvent     bool
	}{
		{name: "the removal succeeds", wantEvent: true},
		{name: "the server applies the removal but the client sees an error", failAfterSave: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A DGD whose spec.l2 was removed 30 s ago, pool.json still declared, and a pass of its (no) frontend Pods from after that")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			now := time.Now().Truncate(time.Second)
			declaredAt := metav1.NewTime(now.Add(-time.Hour))
			withdrawnAt := metav1.NewTime(now.Add(-30 * time.Second))
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 3,
				CreationTimestamp: metav1.NewTime(now.Add(-3 * time.Hour)), Finalizers: []string{l2.Finalizer},
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}, {ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker}}},
				Status: v1beta1.DynamoGraphDeploymentStatus{L2: &v1beta1.L2Status{Generation: 1796119200000, DeclaredAt: &declaredAt, WithdrawnAt: &withdrawnAt}}}
			declaration := &corev1.ConfigMap{Name: "graph-l2", Namespace: "ns", Labels: map[string]string{"app.kubernetes.io/component": l2.ComponentLabelValue},
				OwnerReferences: []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}},
				Data:            map[string]string{l2.DeclarationFileKey: `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"generation":1796119200000}`}}
			builder := fake.NewClientBuilder().WithScheme(scheme).WithObjects(dgd, declaration).WithStatusSubresource(dgd).
				WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues)
			if test.failAfterSave {
				builder = builder.WithInterceptorFuncs(interceptor.Funcs{Update: saveDeclarationThenFail})
			}
			kube := builder.Build()
			config := &configv1alpha1.OperatorConfiguration{Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes}, L2: configv1alpha1.L2Configuration{
				RelayImage: "example/dynamo:1", Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
				Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
				WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 15 * time.Second}}}
			observer := l2.NewObserver(kube, nil, time.Second)
			recorder := events.NewFakeRecorder(100)
			reconciler := newDGDL2Reconciler(kube, recorder, config, observer)
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
			observer.Track(observerTarget(dgd))
			observer.Observe(t.Context(), client.ObjectKeyFromObject(dgd))
			snapshot, found := observer.Snapshot(client.ObjectKeyFromObject(dgd))
			require.True(t, found)
			require.True(t, snapshot.Withdrawn(withdrawnAt.Time, 1796119200000), "the pass alone would count as evidence")
			observer.OpenRedeclaration(client.ObjectKeyFromObject(dgd), 1796119200000)

			t.Log("Reconcile the removal: the pass begun before it no longer counts")
			result, err := reconciler.Reconcile(t.Context(), dgd)
			require.Equal(t, test.failAfterSave, err != nil, "reconcile error: %v", err)
			require.True(t, controllerutil.ContainsFinalizer(dgd, l2.Finalizer))

			t.Log("Also when the removal fails, L2Routable and L2Coverage stay (NotAccepted, NotRoutable), so a failure that comes and goes emits no new events")
			require.False(t, result.KeepConditions)
			require.NotNil(t, result.Routable)
			require.NotNil(t, result.Coverage)
			require.Equal(t, v1beta1.DGDL2ReasonNotAccepted, result.Routable.Reason)
			require.Equal(t, v1beta1.DGDL2ReasonNotRoutable, result.Coverage.Reason)
			_, found = observer.Snapshot(client.ObjectKeyFromObject(dgd))
			require.False(t, found)
			_, open := observer.Redeclaration(client.ObjectKeyFromObject(dgd))
			require.False(t, open, "a withdrawal closes the re-declaration window")
			current := &corev1.ConfigMap{}
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), current))
			require.NotContains(t, current.Data, l2.DeclarationFileKey)
			withdrawing := 0
			for len(recorder.Events) > 0 {
				if strings.Contains(<-recorder.Events, "PoolWithdrawing") {
					withdrawing++
				}
			}
			require.Equal(t, test.wantEvent, withdrawing == 1)

			t.Log("Reconciling again before a new pass still holds the finalizer")
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
			_, err = reconciler.Reconcile(t.Context(), dgd)
			require.NoError(t, err)
			require.True(t, controllerutil.ContainsFinalizer(dgd, l2.Finalizer))

			t.Log("A pass begun after the removal is evidence: the finalizer is released")
			observer.Observe(t.Context(), client.ObjectKeyFromObject(dgd))
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
			_, err = reconciler.Reconcile(t.Context(), dgd)
			require.NoError(t, err)
			require.False(t, controllerutil.ContainsFinalizer(dgd, l2.Finalizer))
		})
	}
}

// saveDeclarationThenFail applies an update of the declaration ConfigMap
// `graph-l2` and then reports an error, as when the server applied a write
// whose response the client lost.
func saveDeclarationThenFail(ctx context.Context, kube client.WithWatch, object client.Object, opts ...client.UpdateOption) error {
	if err := kube.Update(ctx, object, opts...); err != nil {
		return err
	}
	if _, isConfigMap := object.(*corev1.ConfigMap); isConfigMap && object.GetName() == "graph-l2" {
		return apierrors.NewTimeoutError("the response was lost", 1)
	}
	return nil
}

// D-DEP-12 (SRD MDL-16, OBS-11): a new generation's frontends are judged
// only by readings begun after it was written, and a pool declared again
// after an in-place withdrawal is Unknown with reason Pending, never a stale
// False, until a read shows a member or the grace passes; a declaration
// change at the same generation (weight, models, features) keeps the
// readings and opens no window. A first declaration opens the same window,
// so a new DGD raises no Warning while its first frontends start, but it is
// no re-declaration: no PoolRedeclared.
func TestL2NewGenerationInvalidatesReadings(t *testing.T) {
	for _, test := range []struct {
		name           string
		status         *v1beta1.L2Status
		poolJSON       string
		wantGenerated  bool
		wantKept       bool
		wantReason     string
		wantRedeclared bool
	}{
		{name: "declared again after an in-place withdrawal: Pending", wantGenerated: true, wantReason: v1beta1.DGDL2ReasonPending, wantRedeclared: true,
			status: &v1beta1.L2Status{Generation: 1796119200000, WithdrawnAt: new(metav1.NewTime(time.Now().Add(-time.Minute)))}},
		{name: "declared again by a reconcile whose status was not persisted: still a re-declaration", wantGenerated: true, wantReason: v1beta1.DGDL2ReasonPending, wantRedeclared: true,
			status:   &v1beta1.L2Status{Generation: 1796119200000, WithdrawnAt: new(metav1.NewTime(time.Now().Add(-time.Minute)))},
			poolJSON: `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"weight":50,"generation":1796119200005}`},
		{name: "the weight changes at the same generation: no window", wantKept: true, wantReason: v1beta1.DGDL2ReasonNoReplicas,
			status:   &v1beta1.L2Status{Generation: 1796119200000, DeclaredAt: new(metav1.NewTime(time.Now().Add(-time.Hour)))},
			poolJSON: `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"generation":1796119200000}`},
		{name: "a first declaration: the same window, Pending, without PoolRedeclared", wantGenerated: true, wantReason: v1beta1.DGDL2ReasonPending},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A declared DGD with weight 50, its declaration ConfigMap and a pass of its relay Pods")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 2,
				CreationTimestamp: metav1.NewTime(time.Now().Add(-3 * time.Hour)), Finalizers: []string{l2.Finalizer},
				Spec: v1beta1.DynamoGraphDeploymentSpec{L2: &v1beta1.L2Spec{Models: []string{"m"}, Weight: new(int32(50))}, Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}, {ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker}}},
				Status: v1beta1.DynamoGraphDeploymentStatus{L2: test.status}}
			namespace := &corev1.Namespace{Name: "ns", Labels: map[string]string{l2.RoutingKeyLabel: "k"}}
			declaration := &corev1.ConfigMap{Name: "graph-l2", Namespace: "ns", Labels: map[string]string{"app.kubernetes.io/component": l2.ComponentLabelValue},
				OwnerReferences: []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}}
			if test.poolJSON != "" {
				declaration.Data = map[string]string{l2.DeclarationFileKey: test.poolJSON}
			}
			kube := fake.NewClientBuilder().WithScheme(scheme).WithObjects(dgd, namespace, declaration, &corev1.Secret{Name: "graph-l2-feed-tls", Namespace: "ns"}).WithStatusSubresource(dgd).
				WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).Build()
			config := &configv1alpha1.OperatorConfiguration{Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes}, L2: configv1alpha1.L2Configuration{
				RelayImage: "example/dynamo:1", Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
				Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}, ClusterID: "cluster-a",
				WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 15 * time.Second}}}
			observer := l2.NewObserver(kube, nil, time.Second)
			reconciler := newDGDL2Reconciler(kube, nil, config, observer)
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))
			observer.Track(observerTarget(dgd))
			observer.Observe(t.Context(), client.ObjectKeyFromObject(dgd))

			t.Log("Reconcile the declaration")
			result, err := reconciler.Reconcile(t.Context(), dgd)
			require.NoError(t, err)
			require.NotNil(t, result.Status)
			require.Equal(t, test.wantGenerated, result.Status.Generation > 1796119200000)
			require.Equal(t, "cluster-a/ns/graph-l2", result.Status.PoolID)
			require.Equal(t, "k", result.Status.RoutingKey)
			current := &corev1.ConfigMap{}
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), current))
			require.Contains(t, current.Data[l2.DeclarationFileKey], `"weight":50`, "the declaration was written")
			_, found := observer.Snapshot(client.ObjectKeyFromObject(dgd))
			require.Equal(t, test.wantKept, found)
			require.Equal(t, test.wantReason, result.Routable.Reason, result.Routable.Message)
			if test.wantReason == v1beta1.DGDL2ReasonPending {
				require.Equal(t, metav1.ConditionUnknown, result.Routable.Status)
				require.Equal(t, metav1.ConditionUnknown, result.Coverage.Status)
				require.Equal(t, v1beta1.DGDL2ReasonPending, result.Coverage.Reason)
			}
			_, open := observer.Redeclaration(client.ObjectKeyFromObject(dgd))
			require.Equal(t, test.wantReason == v1beta1.DGDL2ReasonPending, open)
			redeclared := 0
			for _, queued := range result.Events {
				if queued.Reason == "PoolRedeclared" && queued.Type == corev1.EventTypeNormal {
					redeclared++
				}
			}
			require.Equal(t, test.wantRedeclared, redeclared == 1, "PoolRedeclared is queued once for a re-declaration only")
			if test.wantKept {
				t.Log("A tuning change keeps declaredAt, so it never restarts the DeclarationNotApplied clock")
				require.True(t, result.Status.DeclaredAt.Time.Equal(test.status.DeclaredAt.Truncate(time.Second)), "%v", result.Status.DeclaredAt)
			}
			if test.wantReason != v1beta1.DGDL2ReasonNoReplicas {
				t.Log("While L2Routable is Unknown the status interval is requeued, since a pass that reads the same wakes nothing")
				require.Equal(t, 15*time.Second, result.RequeueAfter)
			}
		})
	}
}

// D-DEP-13 (SRD MDL-17): a DGD whose status.l2 was lost, without spec.l2 or
// the finalizer, still retires the pool's objects it controls once no wired
// Pod runs, and keeps them while one does; a graph without them is left
// alone.
func TestL2StatusLossStillRetiresThePoolObjects(t *testing.T) {
	for _, test := range []struct {
		name        string
		objects     bool
		wiredPod    bool
		wantDeleted bool
		wantRequeue bool
	}{
		{name: "pool objects and no wired Pod: they go", objects: true, wantDeleted: true},
		{name: "pool objects and a wired Pod: they stay and the operator looks again", objects: true, wiredPod: true, wantRequeue: true},
		{name: "no pool objects: nothing to do"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A DGD without spec.l2, the finalizer or status.l2")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 5,
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}}}}
			owner := []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}
			objects := []client.Object{dgd}
			if test.objects {
				objects = append(objects,
					&corev1.ServiceAccount{Name: "graph-l2", Namespace: "ns", OwnerReferences: owner},
					&corev1.ConfigMap{Name: "graph-l2", Namespace: "ns", OwnerReferences: owner},
					&corev1.ConfigMap{Name: "graph-l2-platform", Namespace: "ns", OwnerReferences: owner})
			}
			if test.wiredPod {
				objects = append(objects,
					&v1beta1.DynamoComponentDeployment{Name: "graph-frontend", Namespace: "ns", UID: "dcd-uid", OwnerReferences: owner},
					&appsv1.Deployment{Name: "graph-frontend", Namespace: "ns", UID: "deploy-uid", OwnerReferences: []metav1.OwnerReference{{
						APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoComponentDeployment", Name: "graph-frontend", UID: "dcd-uid", Controller: new(true)}}},
					&corev1.Pod{Name: "graph-frontend-abc12-x", Namespace: "ns", UID: "pod-uid",
						Labels: map[string]string{consts.KubeLabelDynamoGraphDeploymentName: "graph", consts.KubeLabelDynamoComponent: "frontend",
							appsv1.DefaultDeploymentUniqueLabelKey: "abc12"},
						OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "graph-frontend-abc12", UID: "rs-uid", Controller: new(true)}},
						Spec:            corev1.PodSpec{ServiceAccountName: "graph-l2"},
						Status:          corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"}})
			}
			kube := fake.NewClientBuilder().WithScheme(scheme).WithObjects(objects...).WithStatusSubresource(dgd).
				WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).Build()
			config := &configv1alpha1.OperatorConfiguration{Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes}, L2: configv1alpha1.L2Configuration{
				RelayImage: "example/dynamo:1", Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
				Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
				WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 15 * time.Second}}}
			reconciler := newDGDL2Reconciler(kube, nil, config, l2.NewObserver(kube, nil, time.Second))
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(dgd), dgd))

			t.Log("Reconcile")
			result, err := reconciler.Reconcile(t.Context(), dgd)
			require.NoError(t, err)
			require.Equal(t, test.wantRequeue, result.RequeueAfter > 0)
			for _, object := range []client.Object{&corev1.ServiceAccount{}, &corev1.ConfigMap{}} {
				err := kube.Get(t.Context(), client.ObjectKey{Namespace: "ns", Name: "graph-l2"}, object)
				require.Equal(t, test.wantDeleted || !test.objects, apierrors.IsNotFound(err), "%T: %v", object, err)
			}
		})
	}
}

// D-DEP-12 (SRD MDL-16, OBS-11): an Unknown L2Routable is requeued with a
// backoff from the time it has been Unknown, between one and four status
// intervals, and never later than the next set time (the end of a
// re-declaration window or of the DeclarationNotApplied grace); a known one
// is not requeued here.
func TestL2UnknownRequeueBacksOff(t *testing.T) {
	now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)
	unknown := metav1.Condition{Status: metav1.ConditionUnknown, Reason: v1beta1.DGDL2ReasonMetricsUnavailable}
	for _, test := range []struct {
		name     string
		previous *metav1.Condition
		current  metav1.Condition
		deadline time.Time
		want     time.Duration
	}{
		{name: "known: no requeue", current: metav1.Condition{Status: metav1.ConditionFalse, Reason: v1beta1.DGDL2ReasonNotMember}},
		{name: "just turned Unknown: one interval", previous: &metav1.Condition{Status: metav1.ConditionTrue}, current: unknown, want: 15 * time.Second},
		{name: "no earlier condition: one interval", current: unknown, want: 15 * time.Second},
		{name: "Unknown for 40 s: 40 s", previous: &metav1.Condition{Status: metav1.ConditionUnknown, LastTransitionTime: metav1.NewTime(now.Add(-40 * time.Second))},
			current: unknown, want: 40 * time.Second},
		{name: "Unknown for an hour: four intervals", previous: &metav1.Condition{Status: metav1.ConditionUnknown, LastTransitionTime: metav1.NewTime(now.Add(-time.Hour))},
			current: unknown, want: time.Minute},
		{name: "a set time comes first", previous: &metav1.Condition{Status: metav1.ConditionUnknown, LastTransitionTime: metav1.NewTime(now.Add(-time.Hour))},
			current: unknown, deadline: now.Add(20 * time.Second), want: 20 * time.Second},
		{name: "a set time just passed: a second", current: unknown, deadline: now.Add(-time.Millisecond), want: time.Second},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Decide the requeue")
			require.Equal(t, test.want, unknownRequeue(test.previous, test.current, 15*time.Second, test.deadline, now))
		})
	}
}

// D-DEP-12 (SRD MDL-16, OBS-11): the conditions the reconciler reports from
// the Observer. While the pool is not declared (refused, removed, during the
// withdrawal and after) they are NotAccepted and NotRoutable whatever the
// replicas report, with no requeue; a replica that has not applied the
// declaration is Pending, requeued for the end of its grace, so
// DeclarationNotApplied is reported on time even when no pass reads
// differently.
func TestL2MembershipConditionsFromTheObserver(t *testing.T) {
	for _, test := range []struct {
		name        string
		member      bool
		declared    l2.Declared
		wantReason  string
		wantCover   string
		wantRequeue bool
	}{
		{name: "not declared, the replica a member: NotAccepted whatever it reports", member: true,
			wantReason: v1beta1.DGDL2ReasonNotAccepted, wantCover: v1beta1.DGDL2ReasonNotRoutable},
		{name: "declared, the replica has not applied it 2 min 50 s in: Pending, requeued at the grace",
			declared:   l2.Declared{Generation: 1796119300000, At: time.Now().Add(-2*time.Minute - 50*time.Second)},
			wantReason: v1beta1.DGDL2ReasonPending, wantCover: v1beta1.DGDL2ReasonPending, wantRequeue: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A DGD with one running relay replica, read once by the Observer")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			owner := []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 2,
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}}}}
			relayLabels := l2.RelayPodSelector("graph")
			relayLabels[appsv1.DefaultDeploymentUniqueLabelKey] = "abc12"
			kube := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(dgd).
				WithObjects(dgd,
					&appsv1.Deployment{Name: "graph-l2-relay", Namespace: "ns", UID: "deploy-uid", OwnerReferences: owner},
					&corev1.Pod{Name: "graph-l2-relay-abc12-x", Namespace: "ns", UID: "pod-uid", Labels: relayLabels,
						OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "graph-l2-relay-abc12", UID: "rs-uid", Controller: new(true)}},
						Status:          corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"}}).Build()
			membership := newFakeL2Membership()
			if test.member {
				membership.set("graph-l2-relay-abc12-x", 1)
			} else {
				membership.withdraw("graph-l2-relay-abc12-x", l2.WithdrawalDeleted, 1796119200000)
			}
			observer := l2.NewObserver(kube, membership.scrape, time.Second)
			config := &configv1alpha1.OperatorConfiguration{L2: configv1alpha1.L2Configuration{StatusInterval: metav1.Duration{Duration: 15 * time.Second}}}
			reconciler := newDGDL2Reconciler(kube, nil, config, observer)
			observer.Track(observerTarget(dgd))
			observer.Observe(t.Context(), client.ObjectKeyFromObject(dgd))

			t.Log("Derive the conditions and the requeue")
			routable, coverage, requeue := reconciler.membershipConditions(dgd, test.declared)
			require.Equal(t, test.wantReason, routable.Reason, routable.Message)
			require.Equal(t, test.wantCover, coverage.Reason)
			if !test.wantRequeue {
				require.Zero(t, requeue)
				return
			}
			require.LessOrEqual(t, requeue, 10*time.Second)
			require.GreaterOrEqual(t, requeue, time.Second)
		})
	}
}
