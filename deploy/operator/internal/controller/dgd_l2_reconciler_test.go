// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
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
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

// D-DEP-13 (SRD MDL-16, PRL-02): a withdrawal that finds pool.json still
// declared starts now, so a withdrawnSince left stale by a failed status
// write cannot end it at once; one that finds the key already removed keeps
// the recorded start.
func TestL2WithdrawalStartsNowWhilePoolJSONIsDeclared(t *testing.T) {
	stale := metav1.NewTime(time.Now().Add(-2 * time.Hour))
	for _, test := range []struct {
		name     string
		declared bool
		wantHeld bool
	}{
		{name: "pool.json still declared: the withdrawal starts now and holds", declared: true, wantHeld: true},
		{name: "pool.json already removed: the recorded start stands and the bound has passed", declared: false, wantHeld: false},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A DGD whose spec.l2 was removed, holding the finalizer, with a withdrawnSince two hours old")
			scheme := runtime.NewScheme()
			require.NoError(t, clientgoscheme.AddToScheme(scheme))
			require.NoError(t, v1beta1.AddToScheme(scheme))
			dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 3,
				CreationTimestamp: metav1.NewTime(time.Now().Add(-3 * time.Hour)), Finalizers: []string{l2.Finalizer},
				Spec: v1beta1.DynamoGraphDeploymentSpec{Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
					{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}}},
				Status: v1beta1.DynamoGraphDeploymentStatus{L2: &v1beta1.L2Status{Generation: 1796119200000, WithdrawnSince: &stale}}}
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
			if !test.wantHeld {
				t.Log("The released pool's empty declaration goes, since no wired Pod remains")
				require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), &corev1.ConfigMap{})))
				return
			}

			t.Log("The withdrawal restarted now: withdrawnSince is fresh, pool.json is removed and the pool is withdrawing")
			require.NotNil(t, result.Status)
			require.False(t, result.Status.WithdrawnSince.Time.Before(before.Truncate(time.Second)))
			require.Equal(t, int64(1796119200000), result.Status.Generation)
			require.Equal(t, v1beta1.DGDL2ReasonWithdrawing, result.Accepted.Reason)
			current := &corev1.ConfigMap{}
			require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(declaration), current))
			require.NotContains(t, current.Data, l2.DeclarationFileKey)
		})
	}
}
