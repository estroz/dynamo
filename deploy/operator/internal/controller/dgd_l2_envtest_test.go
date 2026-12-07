//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/l2"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/util/retry"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

// fakeL2Membership stands in for the frontends' metrics: the number of
// Stargate replicas each frontend Pod is a member of, of one known replica.
type fakeL2Membership struct {
	mu      sync.Mutex
	members map[string]int64
}

func (f *fakeL2Membership) set(pod string, member int64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.members[pod] = member
}

func (f *fakeL2Membership) scrape(_ context.Context, pod *corev1.Pod) (l2.ReplicaMembership, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	member := f.members[pod.Name]
	return l2.ReplicaMembership{Pod: pod.Name, Running: true, Member: member, NotMember: 1 - member}, nil
}

// l2PoolDGD is the test DSL for a DGD with one frontend and one worker serving
// Qwen/Qwen3-0.6B that declares spec.l2.
func l2PoolDGD(name, namespace string, spec *v1beta1.L2Spec) *v1beta1.DynamoGraphDeployment {
	return &v1beta1.DynamoGraphDeployment{Name: name, Namespace: namespace, Spec: v1beta1.DynamoGraphDeploymentSpec{
		BackendFramework: "vllm",
		Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "gateway", ComponentType: v1beta1.ComponentTypeFrontend,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/frontend:1.8.0"}}}}},
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/worker:1.8.0",
					Command: []string{"python3", "-m", "dynamo.vllm"}, Args: []string{"--model", "Qwen/Qwen3-0.6B"}}}}}},
		},
		L2: spec,
	}}
}

// l2RunningFrontendPod creates a Running frontend Pod of dgd's gateway with a
// Pod IP, as the kubelet would report it.
func l2RunningFrontendPod(t *testing.T, writer client.Client, dgd *v1beta1.DynamoGraphDeployment, name string) {
	t.Helper()
	pod := &corev1.Pod{Name: name, Namespace: dgd.Namespace, Labels: map[string]string{
		consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
		consts.KubeLabelDynamoComponent:           "gateway",
	}, Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/frontend:1.8.0"}}}}
	require.NoError(t, writer.Create(t.Context(), pod))
	pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.5"}
	require.NoError(t, writer.Status().Update(t.Context(), pod))
}

// l2FrontendDCD returns the generated DCD of dgd's gateway, or nil.
func l2FrontendDCD(ctx context.Context, reader client.Reader, dgd *v1beta1.DynamoGraphDeployment) (*v1beta1.DynamoComponentDeployment, error) {
	children := &v1beta1.DynamoComponentDeploymentList{}
	if err := reader.List(ctx, children, client.InNamespace(dgd.Namespace)); err != nil {
		return nil, err
	}
	for i := range children.Items {
		if children.Items[i].Spec.ComponentName == "gateway" {
			return &children.Items[i], nil
		}
	}
	return nil, fmt.Errorf("no gateway DCD yet")
}

// D-DEP-08 (SRD MDL-11, MDL-12), D-DEP-10 (SRD MDL-01, MDL-13, PSA-08),
// D-DEP-11 (SRD MDL-14), D-DEP-12 (SRD MDL-15, OBS-11), D-DEP-13 (SRD MDL-16,
// PRL-02), D-DEP-14 (SRD MDL-17): the whole lifecycle of a Dynamo pool through
// the real DGD controller and admission, with a fake membership source.
func TestL2PoolLifecycleThroughDGDController(t *testing.T) {
	t.Log("Start production admission and the DGD controller on an L2 cluster")
	env := operatorenv.New(operatorenv.Options{
		RuntimeConfig: &commoncontroller.RuntimeConfig{},
		Admission:     operatorenv.AdmissionWebhooks{Mutating: true, Validating: true},
		SetupWebhooks: setupProductionWebhooks,
	}).RunT(t)
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	config.L2 = configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}, ClusterID: "k3d-a",
		AllowedFeatures:   []string{"kv_aware_selection"},
		WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}
	membership := &fakeL2Membership{members: map[string]int64{}}
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{
			Config: config, RuntimeConfig: env.RuntimeConfig(),
			L2Membership: membership.scrape,
		})
	})
	kube := env.Client()
	source := l2PoolDGD("pool", env.Namespace(), &v1beta1.L2Spec{Features: []v1beta1.L2Feature{v1beta1.L2FeatureKVAwareSelection, v1beta1.L2FeatureTokenInput}})
	require.NoError(t, kube.Create(t.Context(), source))
	key := client.ObjectKeyFromObject(source)
	declarationKey := client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2"}

	t.Log("Without the namespace routing key the pool is refused and nothing is rendered")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, metav1.ConditionFalse, accepted.Status)
			assert.Equal(c, v1beta1.DGDL2ReasonNoRoutingKey, accepted.Reason)
		}
		assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
	}, 20*time.Second, 50*time.Millisecond)
	assert.True(t, apierrors.IsNotFound(kube.Get(t.Context(), declarationKey, &corev1.ConfigMap{})))

	t.Log("The platform labels the namespace; the namespace watch declares the pool")
	namespace := &corev1.Namespace{}
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), client.ObjectKey{Name: env.Namespace()}, namespace); err != nil {
			return err
		}
		metav1.SetMetaDataLabel(&namespace.ObjectMeta, l2.RoutingKeyLabel, "function-42")
		return kube.Update(t.Context(), namespace)
	}))
	declaration := &corev1.ConfigMap{}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) || !assert.NoError(c, kube.Get(t.Context(), declarationKey, declaration)) {
			return
		}
		assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, metav1.ConditionTrue, accepted.Status)
			assert.Contains(c, accepted.Message, "pool k3d-a/"+env.Namespace()+"/pool-l2 declared")
			assert.Contains(c, accepted.Message, "dropped requested features: token_input (not allowed by the platform)")
		}
		routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
		if assert.NotNil(c, routable) {
			assert.Equal(c, v1beta1.DGDL2ReasonNoReplicas, routable.Reason)
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("pool.json is the only key: the namespace key, the served model, the creation-time generation")
	require.Len(t, declaration.Data, 1)
	var file l2.PoolDeclaration
	require.NoError(t, json.Unmarshal([]byte(declaration.Data["pool.json"]), &file))
	require.Equal(t, l2.PoolDeclaration{
		BackendKind: "dynamo", Features: []string{"kv_aware_selection"}, RoutingKey: "function-42",
		Models: []l2.DeclaredModel{{Name: "Qwen/Qwen3-0.6B"}}, DesiredState: "active", Generation: uint64(source.CreationTimestamp.UnixMilli()),
	}, file)
	require.True(t, metav1.IsControlledBy(declaration, source))
	require.Equal(t, "dynamo-operator", declaration.Labels["app.kubernetes.io/managed-by"])

	t.Log("The identity, its discovery grant and the platform settings exist and are owned")
	serviceAccount := &corev1.ServiceAccount{}
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2"}, serviceAccount))
	require.True(t, metav1.IsControlledBy(serviceAccount, source))
	require.Equal(t, "dynamo-operator", serviceAccount.Labels["app.kubernetes.io/managed-by"])
	binding := &rbacv1.RoleBinding{}
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2-k8s-service-discovery"}, binding))
	require.Equal(t, "pool-k8s-service-discovery-role", binding.RoleRef.Name)
	platform := &corev1.ConfigMap{}
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2-platform"}, platform))
	require.Equal(t, map[string]string{"DYN_L2_SEED": "stargate.l2.svc:4433", "DYN_L2_TLS_INSECURE": "true"}, platform.Data)

	t.Log("The frontend's child DCD carries the pool proxy wiring")
	frontend, err := l2FrontendDCD(t.Context(), kube, source)
	require.NoError(t, err)
	require.Equal(t, "pool-l2", frontend.Spec.PodTemplate.Spec.ServiceAccountName)
	require.NotNil(t, findEnv(dynamo.GetMainContainerFromPodSpec(&frontend.Spec.PodTemplate.Spec).Env, "DYN_L2_POOL_CONFIG"))

	t.Log("A running frontend replica that joins Stargate makes the pool routable with full coverage")
	l2RunningFrontendPod(t, kube, source, "pool-gateway-0")
	membership.set("pool-gateway-0", 1)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
		coverage := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Coverage)
		if assert.NotNil(c, routable) && assert.NotNil(c, coverage) {
			assert.Equal(c, metav1.ConditionTrue, routable.Status)
			assert.Equal(c, metav1.ConditionTrue, coverage.Status)
			assert.Equal(c, source.Generation, routable.ObservedGeneration)
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("A weight change rewrites pool.json and leaves the frontend's child spec untouched")
	frontendGeneration := frontend.Generation
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), key, source); err != nil {
			return err
		}
		source.Spec.L2.Weight = new(int32(30))
		return kube.Update(t.Context(), source)
	}))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), declarationKey, declaration)) {
			return
		}
		assert.Contains(c, declaration.Data["pool.json"], `"weight":30`)
	}, 20*time.Second, 50*time.Millisecond)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.Equal(c, source.Generation, source.Status.ObservedGeneration)
	}, 20*time.Second, 50*time.Millisecond)
	frontend, err = l2FrontendDCD(t.Context(), kube, source)
	require.NoError(t, err)
	require.Equal(t, frontendGeneration, frontend.Generation)

	t.Log("Removing spec.l2 withdraws first: the key goes, the ConfigMap and the wiring stay while a replica is a member")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), key, source); err != nil {
			return err
		}
		source.Spec.L2 = nil
		return kube.Update(t.Context(), source)
	}))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) || !assert.NoError(c, kube.Get(t.Context(), declarationKey, declaration)) {
			return
		}
		assert.NotContains(c, declaration.Data, "pool.json")
		assert.NotEmpty(c, declaration.Annotations[l2.WithdrawalStartedAnnotation])
		assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, v1beta1.DGDL2ReasonWithdrawing, accepted.Reason)
		}
	}, 20*time.Second, 50*time.Millisecond)
	frontend, err = l2FrontendDCD(t.Context(), kube, source)
	require.NoError(t, err)
	require.Equal(t, "pool-l2", frontend.Spec.PodTemplate.Spec.ServiceAccountName)

	t.Log("Once no replica is a member the finalizer is released, the wiring and the pool objects go")
	membership.set("pool-gateway-0", 0)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		assert.Nil(c, meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted))
		assert.Nil(c, meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable))
		child, err := l2FrontendDCD(t.Context(), kube, source)
		if assert.NoError(c, err) {
			assert.Empty(c, child.Spec.PodTemplate.Spec.ServiceAccountName)
			assert.Nil(c, findEnv(dynamo.GetMainContainerFromPodSpec(&child.Spec.PodTemplate.Spec).Env, "DYN_L2_POOL_CONFIG"))
		}
		for _, leftover := range []client.Object{&corev1.ConfigMap{Name: "pool-l2"}, &corev1.ConfigMap{Name: "pool-l2-platform"}, &corev1.ServiceAccount{Name: "pool-l2"}, &rbacv1.RoleBinding{Name: "pool-l2-k8s-service-discovery"}} {
			assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: leftover.GetName()}, leftover)), leftover.GetName())
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Declaring the pool again, then deleting the DGD, withdraws before the DGD goes")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), key, source); err != nil {
			return err
		}
		source.Spec.L2 = &v1beta1.L2Spec{}
		return kube.Update(t.Context(), source)
	}))
	membership.set("pool-gateway-0", 1)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), declarationKey, declaration)) {
			return
		}
		assert.Contains(c, declaration.Data, "pool.json")
	}, 20*time.Second, 50*time.Millisecond)
	require.NoError(t, kube.Delete(t.Context(), source))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) || !assert.NoError(c, kube.Get(t.Context(), declarationKey, declaration)) {
			return
		}
		assert.False(c, source.DeletionTimestamp.IsZero())
		assert.NotContains(c, declaration.Data, "pool.json")
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, v1beta1.DGDL2ReasonWithdrawing, accepted.Reason)
		}
	}, 20*time.Second, 50*time.Millisecond)
	membership.set("pool-gateway-0", 0)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), key, source)))
	}, 20*time.Second, 50*time.Millisecond)
}

// D-DEP-13 (SRD MDL-16, PRL-02): a replica that never reports leaving cannot
// hold the DGD forever; the finalizer is released when the bound expires.
func TestL2WithdrawalBoundReleasesTheFinalizer(t *testing.T) {
	t.Log("Start the DGD controller with a one-second withdrawal bound")
	env := operatorenv.New(operatorenv.Options{
		RuntimeConfig: &commoncontroller.RuntimeConfig{},
		Admission:     operatorenv.AdmissionWebhooks{Mutating: true, Validating: true},
		SetupWebhooks: setupProductionWebhooks,
	}).RunT(t)
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	config.L2 = configv1alpha1.L2Configuration{
		DiscoverySeed: "https://stargate.l2.example", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Second}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}
	membership := &fakeL2Membership{members: map[string]int64{}}
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{
			Config: config, RuntimeConfig: env.RuntimeConfig(),
			L2Membership: membership.scrape,
		})
	})
	kube := env.Client()
	namespace := &corev1.Namespace{}
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), client.ObjectKey{Name: env.Namespace()}, namespace); err != nil {
			return err
		}
		metav1.SetMetaDataLabel(&namespace.ObjectMeta, l2.RoutingKeyLabel, "function-7")
		return kube.Update(t.Context(), namespace)
	}))

	t.Log("Declare a pool whose one replica stays a member")
	source := l2PoolDGD("stuck", env.Namespace(), &v1beta1.L2Spec{Models: []string{"stuck-model"}})
	require.NoError(t, kube.Create(t.Context(), source))
	key := client.ObjectKeyFromObject(source)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
	}, 20*time.Second, 50*time.Millisecond)
	l2RunningFrontendPod(t, kube, source, "stuck-gateway-0")
	membership.set("stuck-gateway-0", 1)

	t.Log("Deleting the DGD withdraws, waits for the bound, then lets the DGD go")
	require.NoError(t, kube.Delete(t.Context(), source))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), key, source)))
	}, 20*time.Second, 50*time.Millisecond)
}
