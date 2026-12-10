//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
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
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	eventsv1 "k8s.io/api/events/v1"
	networkingv1 "k8s.io/api/networking/v1"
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
// Stargate replicas each frontend Pod is a member of, of one known replica
// (the older metrics shape), a withdrawal (the newer shape), or a failed
// scrape. It counts the scrapes.
type fakeL2Membership struct {
	mu          sync.Mutex
	members     map[string]int64
	failing     map[string]bool
	withdrawals map[string]l2.ReplicaWithdrawal
	scrapes     int
}

func newFakeL2Membership() *fakeL2Membership {
	return &fakeL2Membership{members: map[string]int64{}, failing: map[string]bool{}, withdrawals: map[string]l2.ReplicaWithdrawal{}}
}

func (f *fakeL2Membership) set(pod string, member int64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.members[pod], f.failing[pod] = member, false
	delete(f.withdrawals, pod)
}

// withdraw makes pod report, in the newer metrics shape, that it withdrew the
// pool with cause at generation; its one Stargate replica answers `pool
// withdrawn`.
func (f *fakeL2Membership) withdraw(pod, cause string, generation uint64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.withdrawals[pod], f.failing[pod] = l2.ReplicaWithdrawal{Cause: cause, Generation: generation}, false
}

func (f *fakeL2Membership) fail(pod string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.failing[pod] = true
}

// scraped returns how many scrapes were answered so far.
func (f *fakeL2Membership) scraped() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.scrapes
}

func (f *fakeL2Membership) scrape(_ context.Context, pod *corev1.Pod) (l2.ReplicaMembership, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.scrapes++
	if f.failing[pod.Name] {
		return l2.ReplicaMembership{}, errors.New("connection refused")
	}
	if withdrawal, found := f.withdrawals[pod.Name]; found {
		return l2.ReplicaMembership{Pod: pod.Name, Proxy: true, NotMember: 1, Refusals: map[string]int64{l2.RefusalPoolWithdrawn: 1}, Withdrawal: &withdrawal}, nil
	}
	member := f.members[pod.Name]
	return l2.ReplicaMembership{Pod: pod.Name, Proxy: true, Member: member, NotMember: 1 - member}, nil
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

// l2StartController starts production admission and the DGD controller with
// L2 platform settings and a fake membership source, and returns the test
// environment.
func l2StartController(t *testing.T, platform configv1alpha1.L2Configuration, membership *fakeL2Membership) *operatorenv.TestEnv {
	t.Helper()
	env := operatorenv.New(operatorenv.Options{
		RuntimeConfig: &commoncontroller.RuntimeConfig{},
		Admission:     operatorenv.AdmissionWebhooks{Mutating: true, Validating: true},
		SetupWebhooks: setupProductionWebhooks,
	}).RunT(t)
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	config.L2 = platform
	if config.L2.Feed == (configv1alpha1.L2FeedConfiguration{}) {
		config.L2.Feed.Insecure = true
	}
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{
			Config: config, RuntimeConfig: env.RuntimeConfig(),
			L2Membership: membership.scrape,
		})
	})
	return env
}

// l2SetRoutingKey sets, or with an empty key removes, the namespace's routing
// key label.
func l2SetRoutingKey(t *testing.T, kube client.Client, namespace, routingKey string) {
	t.Helper()
	object := &corev1.Namespace{}
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), client.ObjectKey{Name: namespace}, object); err != nil {
			return err
		}
		if routingKey == "" {
			delete(object.Labels, l2.RoutingKeyLabel)
		} else {
			metav1.SetMetaDataLabel(&object.ObjectMeta, l2.RoutingKeyLabel, routingKey)
		}
		return kube.Update(t.Context(), object)
	}))
}

// l2SetSpec replaces the DGD's spec.l2.
func l2SetSpec(t *testing.T, kube client.Client, key client.ObjectKey, spec *v1beta1.L2Spec) {
	t.Helper()
	dgd := &v1beta1.DynamoGraphDeployment{}
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), key, dgd); err != nil {
			return err
		}
		dgd.Spec.L2 = spec
		return kube.Update(t.Context(), dgd)
	}))
}

// l2RunningFrontendPod creates what the DCD controller and the kubelet would
// for dgd's gateway: a Deployment controlled by the gateway's DCD and a
// Running Pod of one of its ReplicaSets, with a Pod IP, running as
// serviceAccount (the pool identity for a wired Pod; empty for none).
func l2RunningFrontendPod(t *testing.T, kube client.Client, dgd *v1beta1.DynamoGraphDeployment, name, serviceAccount string) {
	t.Helper()
	dcd, err := l2FrontendDCD(t.Context(), kube, dgd)
	require.NoError(t, err)
	labels := map[string]string{"app": dcd.Name}
	deployment := &appsv1.Deployment{Name: dcd.Name, Namespace: dgd.Namespace, OwnerReferences: []metav1.OwnerReference{{
		APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoComponentDeployment", Name: dcd.Name, UID: dcd.UID, Controller: new(true)}},
		Spec: appsv1.DeploymentSpec{Selector: &metav1.LabelSelector{MatchLabels: labels}, Template: corev1.PodTemplateSpec{
			Labels: labels, Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/frontend:1.8.0"}}}}}}
	if err := kube.Create(t.Context(), deployment); err != nil && !apierrors.IsAlreadyExists(err) {
		require.NoError(t, err)
	}
	pod := &corev1.Pod{Name: name, Namespace: dgd.Namespace, Labels: map[string]string{
		consts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
		consts.KubeLabelDynamoComponent:           "gateway",
		appsv1.DefaultDeploymentUniqueLabelKey:    "5d8f7c9b6",
	}, OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: dcd.Name + "-5d8f7c9b6", UID: "replicaset-uid", Controller: new(true)}},
		Spec: corev1.PodSpec{ServiceAccountName: serviceAccount, Containers: []corev1.Container{{Name: "main", Image: "example/frontend:1.8.0"}}}}
	require.NoError(t, kube.Create(t.Context(), pod))
	pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.5"}
	require.NoError(t, kube.Status().Update(t.Context(), pod))
}

// l2RunningRelayPod creates what the ReplicaSet controller and the kubelet
// would for dgd's relay Deployment `<dgd>-l2-relay` (the DGD controller
// creates the Deployment itself): a Running Pod of one of its ReplicaSets,
// with a Pod IP.
func l2RunningRelayPod(t *testing.T, kube client.Client, dgd *v1beta1.DynamoGraphDeployment, name string) {
	t.Helper()
	labels := l2.RelayPodSelector(dgd.Name)
	labels[appsv1.DefaultDeploymentUniqueLabelKey] = "5d8f7c9b6"
	pod := &corev1.Pod{Name: name, Namespace: dgd.Namespace, Labels: labels,
		OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: l2.RelayName(dgd.Name) + "-5d8f7c9b6", UID: "relay-replicaset-uid", Controller: new(true)}},
		Spec:            corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/frontend:1.8.0"}}}}
	require.NoError(t, kube.Create(t.Context(), pod))
	pod.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.7"}
	require.NoError(t, kube.Status().Update(t.Context(), pod))
}

// l2FeedCertificate creates the Secret `<dgd>-l2-feed-tls` the platform (or
// cert-manager) provides, with placeholder content: the operator reads only
// its existence.
func l2FeedCertificate(t *testing.T, kube client.Client, dgd *v1beta1.DynamoGraphDeployment) {
	t.Helper()
	require.NoError(t, kube.Create(t.Context(), &corev1.Secret{Name: l2.FeedCertificateSecretName(dgd.Name), Namespace: dgd.Namespace,
		Data: map[string][]byte{"tls.crt": []byte("crt"), "tls.key": []byte("key")}}))
}

// l2FrontendDCD returns the generated DCD of dgd's gateway.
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

// l2DeclaredFile returns the pool.json the declaration ConfigMap holds, or
// false when it holds none.
func l2DeclaredFile(ctx context.Context, reader client.Reader, key client.ObjectKey) (l2.PoolDeclaration, bool, error) {
	configMap := &corev1.ConfigMap{}
	if err := reader.Get(ctx, client.ObjectKey{Namespace: key.Namespace, Name: key.Name + "-l2"}, configMap); err != nil {
		return l2.PoolDeclaration{}, false, client.IgnoreNotFound(err)
	}
	file, found := configMap.Data[l2.DeclarationFileKey]
	if !found {
		return l2.PoolDeclaration{}, false, nil
	}
	var declaration l2.PoolDeclaration
	return declaration, true, json.Unmarshal([]byte(file), &declaration)
}

// D-DEP-08 (SRD MDL-12, MDL-13), D-DEP-10 (SRD MDL-01, MDL-14, PSA-08),
// D-DEP-11 (SRD MDL-15), D-DEP-12 (SRD MDL-16, OBS-11), D-DEP-14 (SRD
// MDL-18): declaring a Dynamo pool, its status and its tuning through the real
// DGD controller, admission and Observer, with a fake membership source.
func TestL2PoolDeclarationThroughDGDController(t *testing.T) {
	t.Log("Start production admission and the DGD controller on an L2 cluster")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}, ClusterID: "k3d-a",
		AllowedFeatures:   []string{"kv_aware_selection"},
		WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	source := l2PoolDGD("pool", env.Namespace(), &v1beta1.L2Spec{Features: []v1beta1.L2Feature{v1beta1.L2FeatureKVAwareSelection, v1beta1.L2FeatureTokenInput}})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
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

	t.Log("The platform labels the namespace; the namespace watch declares the pool, stamped with the current time, Pending (no Warning) while no frontend runs yet")
	l2SetRoutingKey(t, kube, env.Namespace(), "function-42")
	labelled := time.Now()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, metav1.ConditionTrue, accepted.Status)
			assert.Contains(c, accepted.Message, "pool k3d-a/"+env.Namespace()+"/pool-l2 declared")
			assert.Contains(c, accepted.Message, "dropped requested features: token_input (not allowed by the platform)")
		}
		for _, conditionType := range []string{v1beta1.DGDConditionL2Routable, v1beta1.DGDConditionL2Coverage} {
			condition := meta.FindStatusCondition(source.Status.Conditions, conditionType)
			if assert.NotNil(c, condition, conditionType) {
				assert.Equal(c, metav1.ConditionUnknown, condition.Status, conditionType)
				assert.Equal(c, v1beta1.DGDL2ReasonPending, condition.Reason, conditionType)
			}
		}
		if assert.NotNil(c, source.Status.L2) {
			assert.GreaterOrEqual(c, source.Status.L2.Generation, labelled.Add(-time.Second).UnixMilli())
		}
	}, 20*time.Second, 50*time.Millisecond)
	declaration := &corev1.ConfigMap{}
	require.NoError(t, kube.Get(t.Context(), declarationKey, declaration))
	require.Len(t, declaration.Data, 1)
	file, declared, err := l2DeclaredFile(t.Context(), kube, key)
	require.NoError(t, err)
	require.True(t, declared)
	firstGeneration := uint64(source.Status.L2.Generation)
	require.GreaterOrEqual(t, firstGeneration, uint64(source.CreationTimestamp.UnixMilli()))
	require.Equal(t, l2.PoolDeclaration{
		BackendKind: "dynamo", Features: []string{"kv_aware_selection"}, RoutingKey: "function-42",
		Models: []l2.DeclaredModel{{Name: "Qwen/Qwen3-0.6B"}}, Generation: firstGeneration,
	}, file)
	require.True(t, metav1.IsControlledBy(declaration, source))
	require.Equal(t, "dynamo-operator", declaration.Labels["app.kubernetes.io/managed-by"])

	t.Log("The identity, its discovery grant and the platform settings exist and are owned")
	serviceAccount := &corev1.ServiceAccount{}
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2"}, serviceAccount))
	require.True(t, metav1.IsControlledBy(serviceAccount, source))
	binding := &rbacv1.RoleBinding{}
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2-k8s-service-discovery"}, binding))
	require.Equal(t, "pool-k8s-service-discovery-role", binding.RoleRef.Name)
	platform := &corev1.ConfigMap{}
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2-platform"}, platform))
	require.Equal(t, map[string]string{"DYN_L2_SEED": "stargate.l2.svc:4433", "DYN_L2_TLS_INSECURE": "true",
		"L2_RELAY_STARGATE": "stargate.l2.svc:4433", "L2_RELAY_STARGATE_INSECURE": "true", "L2_RELAY_FEED_INSECURE": "true", "DYN_L2_FEED_LISTEN": "4434"}, platform.Data)

	t.Log("The relay, its identity, its grants and the feed's NetworkPolicy exist and are owned; the frontend carries the feed wiring")
	relayKey := client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2-relay"}
	relayDeployment := &appsv1.Deployment{}
	require.NoError(t, kube.Get(t.Context(), relayKey, relayDeployment))
	require.True(t, metav1.IsControlledBy(relayDeployment, source))
	require.Equal(t, int32(2), *relayDeployment.Spec.Replicas)
	require.Equal(t, "pool-l2-relay", relayDeployment.Spec.Template.Spec.ServiceAccountName)
	require.Equal(t, []string{"dynamo-l2-relay"}, relayDeployment.Spec.Template.Spec.Containers[0].Command)
	require.Equal(t, "example/frontend:1.8.0", relayDeployment.Spec.Template.Spec.Containers[0].Image, "the relay runs the frontend's image unless l2.relayImage is set")
	require.Equal(t, "pool-gateway", findEnv(relayDeployment.Spec.Template.Spec.Containers[0].Env, "L2_RELAY_PROXY_SERVICE").Value)
	require.Equal(t, env.Namespace()+"-pool", findEnv(relayDeployment.Spec.Template.Spec.Containers[0].Env, "L2_RELAY_DYNAMO_NAMESPACES").Value)
	for _, object := range []client.Object{&corev1.ServiceAccount{}, &rbacv1.Role{}, &rbacv1.RoleBinding{}} {
		require.NoError(t, kube.Get(t.Context(), relayKey, object), "%T", object)
		require.True(t, metav1.IsControlledBy(object, source), "%T", object)
	}
	t.Log("The feed's NetworkPolicy is the platform's opt-in, off by default")
	require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2-feed"}, &networkingv1.NetworkPolicy{})))
	t.Log("A namespace-restricted operator writes no cluster-scoped object")
	require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Name: l2.FeedClusterRoleBindingName(env.Namespace(), "pool")}, &rbacv1.ClusterRoleBinding{})))

	t.Log("The frontend's child DCD carries the pool proxy wiring")
	frontend, err := l2FrontendDCD(t.Context(), kube, source)
	require.NoError(t, err)
	require.Equal(t, "pool-l2", frontend.Spec.PodTemplate.Spec.ServiceAccountName)
	require.NotNil(t, findEnv(dynamo.GetMainContainerFromPodSpec(&frontend.Spec.PodTemplate.Spec).Env, "DYN_L2_POOL_CONFIG"))
	require.NotNil(t, findEnv(dynamo.GetMainContainerFromPodSpec(&frontend.Spec.PodTemplate.Spec).Env, "DYN_L2_FEED_CERT_PATH"), "the feed Secret exists, so the frontend is rendered with its feed")

	t.Log("An owned relay replica that joins Stargate makes the pool routable with full coverage; an impostor is ignored")
	l2RunningRelayPod(t, kube, source, "pool-relay-0")
	impostor := &corev1.Pod{Name: "impostor", Namespace: env.Namespace(), Labels: l2.RelayPodSelector("pool"),
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/frontend:1.8.0"}}}}
	require.NoError(t, kube.Create(t.Context(), impostor))
	impostor.Status = corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.6"}
	require.NoError(t, kube.Status().Update(t.Context(), impostor))
	membership.set("pool-relay-0", 1)
	membership.fail("impostor")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
		coverage := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Coverage)
		if assert.NotNil(c, routable) && assert.NotNil(c, coverage) {
			assert.Equal(c, metav1.ConditionTrue, routable.Status)
			assert.Equal(c, "1 of 1 running relay replicas are members of at least one Stargate replica", routable.Message)
			assert.Equal(c, metav1.ConditionTrue, coverage.Status)
		}
	}, 20*time.Second, 50*time.Millisecond)
	recorded := &eventsv1.EventList{}
	require.NoError(t, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace())))
	for _, item := range recorded.Items {
		require.NotEqual(t, v1beta1.DGDL2ReasonNoReplicas, item.Reason, "the first declaration's window raises no Warning while the first frontend starts")
	}

	t.Log("Metrics that stay unreadable past the reuse window make the conditions Unknown, never False")
	membership.fail("pool-relay-0")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
		if assert.NotNil(c, routable) {
			assert.Equal(c, metav1.ConditionUnknown, routable.Status)
			assert.Equal(c, v1beta1.DGDL2ReasonMetricsUnavailable, routable.Reason)
		}
	}, 20*time.Second, 50*time.Millisecond)
	membership.set("pool-relay-0", 1)

	t.Log("A weight change rewrites pool.json and leaves the frontend's child spec untouched")
	frontendGeneration := frontend.Generation
	l2SetSpec(t, kube, key, &v1beta1.L2Spec{Weight: new(int32(30))})
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		file, declared, err := l2DeclaredFile(t.Context(), kube, key)
		if assert.NoError(c, err) && assert.True(c, declared) {
			assert.Equal(c, new(int32(30)), file.Weight)
			assert.Equal(c, firstGeneration, file.Generation)
		}
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.Equal(c, source.Generation, source.Status.ObservedGeneration)
		}
	}, 20*time.Second, 50*time.Millisecond)
	frontend, err = l2FrontendDCD(t.Context(), kube, source)
	require.NoError(t, err)
	require.Equal(t, frontendGeneration, frontend.Generation)

}

// D-DEP-13 (SRD MDL-17, PRL-02), D-DEP-03 (SRD MDL-01), D-PRL-02 (SRD PRL-02,
// DSC-07): withdrawing a Dynamo pool in place and declaring it again, before
// and after the withdrawal finished, always with a strictly higher
// generation, then deleting the DGD.
func TestL2PoolWithdrawalAndRedeclarationThroughDGDController(t *testing.T) {
	t.Log("Declare a pool with one owned member replica")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-42")
	source := l2PoolDGD("pool", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	declarationKey := client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2"}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
		_, err := l2FrontendDCD(t.Context(), kube, source)
		assert.NoError(c, err)
	}, 20*time.Second, 50*time.Millisecond)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.NotNil(c, source.Status.L2)
		}
	}, 20*time.Second, 50*time.Millisecond)
	firstGeneration := uint64(source.Status.L2.Generation)
	l2RunningRelayPod(t, kube, source, "pool-relay-0")
	membership.set("pool-relay-0", 1)

	t.Log("Removing spec.l2 withdraws first: the key goes, the wiring stays while a replica is a member")
	l2SetSpec(t, kube, key, nil)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		_, declared, err := l2DeclaredFile(t.Context(), kube, key)
		assert.NoError(c, err)
		assert.False(c, declared)
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		if assert.NotNil(c, source.Status.L2) {
			assert.NotNil(c, source.Status.L2.WithdrawnAt)
		}
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, v1beta1.DGDL2ReasonWithdrawing, accepted.Reason)
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Restoring spec.l2 before the withdrawal finished declares a strictly higher generation")
	l2SetSpec(t, kube, key, &v1beta1.L2Spec{})
	var secondGeneration uint64
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		file, declared, err := l2DeclaredFile(t.Context(), kube, key)
		if !assert.NoError(c, err) || !assert.True(c, declared) || !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.Greater(c, file.Generation, firstGeneration)
		if assert.NotNil(c, source.Status.L2) {
			assert.Equal(c, int64(file.Generation), source.Status.L2.Generation)
			assert.Nil(c, source.Status.L2.WithdrawnAt)
			assert.NotNil(c, source.Status.L2.DeclaredAt)
		}
		secondGeneration = file.Generation
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Removing the routing-key label refuses the declaration and withdraws; after the release L2Routable is NotAccepted and L2Coverage NotRoutable, never removed; the pool's objects stay while spec.l2 is set, the declaration empty")
	l2SetRoutingKey(t, kube, env.Namespace(), "")
	membership.set("pool-relay-0", 0)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, v1beta1.DGDL2ReasonNoRoutingKey, accepted.Reason)
		}
		routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
		if assert.NotNil(c, routable) {
			assert.Equal(c, metav1.ConditionFalse, routable.Status)
			assert.Equal(c, v1beta1.DGDL2ReasonNotAccepted, routable.Reason)
		}
		coverage := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Coverage)
		if assert.NotNil(c, coverage) {
			assert.Equal(c, metav1.ConditionFalse, coverage.Status)
			assert.Equal(c, v1beta1.DGDL2ReasonNotRoutable, coverage.Reason)
		}
		_, declared, err := l2DeclaredFile(t.Context(), kube, key)
		assert.NoError(c, err)
		assert.False(c, declared)
		assert.NoError(c, kube.Get(t.Context(), declarationKey, &corev1.ConfigMap{}))
		assert.NoError(c, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2-platform"}, &corev1.ConfigMap{}))
		assert.NoError(c, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "pool-l2"}, &corev1.ServiceAccount{}))
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Restoring the label clears the refusal and declares a strictly higher generation again")
	membership.set("pool-relay-0", 1)
	l2SetRoutingKey(t, kube, env.Namespace(), "function-42")
	var thirdGeneration uint64
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		file, declared, err := l2DeclaredFile(t.Context(), kube, key)
		if !assert.NoError(c, err) || !assert.True(c, declared) {
			return
		}
		assert.Greater(c, file.Generation, secondGeneration)
		thirdGeneration = file.Generation
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Once spec.l2 is removed and no replica is a member, the finalizer is released and the wiring goes; the pool's objects stay while the wired Pod runs")
	l2SetSpec(t, kube, key, nil)
	membership.set("pool-relay-0", 0)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		assert.Nil(c, meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted))
		assert.Nil(c, meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable))
		if assert.NotNil(c, source.Status.L2) {
			assert.Equal(c, int64(thirdGeneration), source.Status.L2.Generation)
		}
		child, err := l2FrontendDCD(t.Context(), kube, source)
		if assert.NoError(c, err) {
			assert.Empty(c, child.Spec.PodTemplate.Spec.ServiceAccountName)
			assert.Nil(c, findEnv(dynamo.GetMainContainerFromPodSpec(&child.Spec.PodTemplate.Spec).Env, "DYN_L2_POOL_CONFIG"))
		}
		for _, kept := range []client.Object{&corev1.ConfigMap{Name: "pool-l2-platform"}, &corev1.ServiceAccount{Name: "pool-l2"}, &corev1.ConfigMap{Name: "pool-l2"}} {
			assert.NoError(c, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: kept.GetName()}, kept), kept.GetName())
		}
		_, declared, err := l2DeclaredFile(t.Context(), kube, key)
		assert.NoError(c, err)
		assert.False(c, declared)
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("When the last wired Pod is gone, the pool's objects go: identity, grant, platform settings and declaration")
	require.NoError(t, kube.Delete(t.Context(), &corev1.Pod{Name: "pool-relay-0", Namespace: env.Namespace()}, client.GracePeriodSeconds(0)))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for _, leftover := range []client.Object{&corev1.ConfigMap{Name: "pool-l2-platform"}, &corev1.ServiceAccount{Name: "pool-l2"},
			&rbacv1.RoleBinding{Name: "pool-l2-k8s-service-discovery"}, &corev1.ConfigMap{Name: "pool-l2"}} {
			assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: leftover.GetName()}, leftover)), leftover.GetName())
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Restoring spec.l2 after the withdrawal finished declares a strictly higher generation")
	l2SetSpec(t, kube, key, &v1beta1.L2Spec{})
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		file, declared, err := l2DeclaredFile(t.Context(), kube, key)
		if assert.NoError(c, err) && assert.True(c, declared) {
			assert.Greater(c, file.Generation, thirdGeneration)
		}
	}, 20*time.Second, 50*time.Millisecond)
	l2RunningRelayPod(t, kube, source, "pool-relay-1")
	membership.set("pool-relay-1", 1)

	t.Log("Deleting the DGD withdraws before the DGD goes")
	require.NoError(t, kube.Get(t.Context(), key, source))
	require.NoError(t, kube.Delete(t.Context(), source))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		_, declared, err := l2DeclaredFile(t.Context(), kube, key)
		if !assert.NoError(c, err) || !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.False(c, source.DeletionTimestamp.IsZero())
		assert.False(c, declared)
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, v1beta1.DGDL2ReasonWithdrawing, accepted.Reason)
		}
	}, 20*time.Second, 50*time.Millisecond)
	membership.set("pool-relay-1", 0)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), key, source)))
	}, 20*time.Second, 50*time.Millisecond)
}

// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11), D-DEP-03 (SRD MDL-01): a replica
// that Stargate refused as withdrawn at the declared generation is reported
// as PoolWithdrawnByStargate, with one Warning event and the refusal code on
// L2Accepted, and the operator does not raise the generation on its own.
// D-DEP-13 (SRD MDL-17, PRL-02): removing spec.l2 then counts that
// withdrawal as the replica's, so the finalizer goes well before the bound.
func TestL2PoolWithdrawnByStargateIsReportedNotRaised(t *testing.T) {
	t.Log("Declare a pool with an hour bound, whose one replica is a member")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-19")
	source := l2PoolDGD("fenced", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) && assert.NotNil(c, source.Status.L2) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
		_, err := l2FrontendDCD(t.Context(), kube, source)
		assert.NoError(c, err)
	}, 20*time.Second, 50*time.Millisecond)
	declared := uint64(source.Status.L2.Generation)
	l2RunningRelayPod(t, kube, source, "fenced-relay-0")
	membership.set("fenced-relay-0", 1)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
			if assert.NotNil(c, routable) {
				assert.Equal(c, v1beta1.DGDL2ReasonMember, routable.Reason)
			}
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Stargate refuses the declared generation as withdrawn: L2Routable says so, L2Accepted names the code, and a Warning is recorded")
	membership.withdraw("fenced-relay-0", l2.WithdrawalRefused, declared)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
		if assert.NotNil(c, routable) {
			assert.Equal(c, metav1.ConditionFalse, routable.Status)
			assert.Equal(c, v1beta1.DGDL2ReasonPoolWithdrawnByStargate, routable.Reason)
		}
		accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
		if assert.NotNil(c, accepted) {
			assert.Equal(c, metav1.ConditionTrue, accepted.Status)
			assert.Contains(c, accepted.Message, "pool_withdrawn (1)")
		}
		recorded := &eventsv1.EventList{}
		if assert.NoError(c, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace()))) {
			reasons := []string{}
			for _, item := range recorded.Items {
				reasons = append(reasons, item.Reason)
			}
			assert.Contains(c, reasons, v1beta1.DGDL2ReasonPoolWithdrawnByStargate)
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("The operator keeps the declared generation: no raise without a withdrawal of its own")
	file, declaredNow, err := l2DeclaredFile(t.Context(), kube, key)
	require.NoError(t, err)
	require.True(t, declaredNow)
	require.Equal(t, declared, file.Generation)
	require.Equal(t, int64(declared), source.Status.L2.Generation)

	t.Log("Removing spec.l2 counts the refused withdrawal of the declared generation: the finalizer goes before the bound")
	l2SetSpec(t, kube, key, nil)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
		recorded := &eventsv1.EventList{}
		if assert.NoError(c, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace()))) {
			reasons := []string{}
			for _, item := range recorded.Items {
				reasons = append(reasons, item.Reason)
			}
			assert.Contains(c, reasons, "PoolWithdrawn")
			assert.NotContains(c, reasons, "PoolWithdrawalTimedOut")
		}
	}, 20*time.Second, 50*time.Millisecond)
}

// D-DEP-13 (SRD MDL-17, PRL-02), D-DEP-12 (SRD MDL-16, OBS-11): a removal of
// pool.json that keeps failing (the declaration ConfigMap is immutable)
// invalidates the readings once, not on every reconcile, so the frontends
// are read at the status interval and the DGD controller does not spin
// until the bound.
func TestL2FailingRemovalDoesNotSpinTheObserver(t *testing.T) {
	t.Log("Declare a pool with a half-second status interval and an hour bound, whose wired replica is a member")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 500 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-23")
	source := l2PoolDGD("spin", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
		_, err := l2FrontendDCD(t.Context(), kube, source)
		assert.NoError(c, err)
	}, 20*time.Second, 50*time.Millisecond)
	l2RunningRelayPod(t, kube, source, "spin-relay-0")
	membership.set("spin-relay-0", 1)

	t.Log("The tenant marks the declaration immutable and the owner removes spec.l2: the removal keeps failing")
	configMap := &corev1.ConfigMap{}
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "spin-l2"}, configMap); err != nil {
			return err
		}
		configMap.Immutable = new(true)
		return kube.Update(t.Context(), configMap)
	}))
	l2SetSpec(t, kube, key, nil)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			accepted := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Accepted)
			if assert.NotNil(c, accepted) {
				assert.Equal(c, v1beta1.DGDL2ReasonWithdrawing, accepted.Reason)
			}
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Over five seconds of the failing removal the one replica is read about once per status interval")
	before := membership.scraped()
	time.Sleep(5 * time.Second)
	scrapes := membership.scraped() - before
	t.Log("scrapes in 5 s:", scrapes)
	require.LessOrEqual(t, scrapes, 20, "the Observer reads at the status interval, not in a loop")
	require.NoError(t, kube.Get(t.Context(), key, source))
	require.True(t, controllerutil.ContainsFinalizer(source, l2.Finalizer), "the bound has not passed")
}

// D-DEP-13 (SRD MDL-17, PRL-02), D-DEP-10 (SRD MDL-14, PSA-08): an in-place
// withdrawal while spec.l2 stays set keeps the pool's ServiceAccount, so a
// wired frontend Pod created meanwhile keeps a valid token, and the
// declaration accepted again reuses the same ServiceAccount (same UID).
// D-DEP-12 (SRD MDL-16, OBS-11): status.l2 names the pool ID and, while
// declared, the routing key; the removal of pool.json is reported with a
// PoolWithdrawing event and the declaration after it with PoolRedeclared.
func TestL2PoolIdentityOutlivesAnInPlaceRelease(t *testing.T) {
	t.Log("Declare a pool with an hour bound, whose wired replica is a member")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}, ClusterID: "cluster-a",
		WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-21")
	source := l2PoolDGD("steady", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	identityKey := client.ObjectKey{Namespace: env.Namespace(), Name: "steady-l2"}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) && assert.NotNil(c, source.Status.L2) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
			assert.Equal(c, "cluster-a/"+env.Namespace()+"/steady-l2", source.Status.L2.PoolID)
			assert.Equal(c, "function-21", source.Status.L2.RoutingKey)
		}
		assert.NoError(c, kube.Get(t.Context(), identityKey, &corev1.ServiceAccount{}))
	}, 20*time.Second, 50*time.Millisecond)
	firstGeneration := source.Status.L2.Generation
	identity := &corev1.ServiceAccount{}
	require.NoError(t, kube.Get(t.Context(), identityKey, identity))
	identityUID := identity.UID
	l2RunningRelayPod(t, kube, source, "steady-relay-0")
	l2RunningFrontendPod(t, kube, source, "steady-gateway-0", "steady-l2")
	membership.set("steady-relay-0", 1)

	t.Log("The platform removes the routing-key label and the replica leaves: the finalizer goes, the identity and the platform settings stay")
	l2SetRoutingKey(t, kube, env.Namespace(), "")
	membership.set("steady-relay-0", 0)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) || !assert.NotNil(c, source.Status.L2) {
			return
		}
		assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		assert.Equal(c, "cluster-a/"+env.Namespace()+"/steady-l2", source.Status.L2.PoolID)
		assert.Empty(c, source.Status.L2.RoutingKey)
		recorded := &eventsv1.EventList{}
		if assert.NoError(c, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace()))) {
			reasons := []string{}
			for _, item := range recorded.Items {
				reasons = append(reasons, item.Reason)
			}
			assert.Contains(c, reasons, "PoolWithdrawing")
			assert.Contains(c, reasons, "PoolWithdrawn")
		}
	}, 20*time.Second, 50*time.Millisecond)
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "steady-l2-platform"}, &corev1.ConfigMap{}))

	t.Log("D-DEP-13: once the pool left L2 the relay Deployment goes, while its identity and declaration stay for the relay Pod that still runs")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "steady-l2-relay"}, &appsv1.Deployment{})))
	}, 20*time.Second, 50*time.Millisecond)
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "steady-l2-relay"}, &corev1.ServiceAccount{}))
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "steady-l2"}, &corev1.ConfigMap{}))

	t.Log("A wired frontend Pod created meanwhile runs as the same ServiceAccount")
	l2RunningRelayPod(t, kube, source, "steady-relay-1")
	l2RunningFrontendPod(t, kube, source, "steady-gateway-1", "steady-l2")
	require.NoError(t, kube.Delete(t.Context(), &corev1.Pod{Name: "steady-relay-0", Namespace: env.Namespace()}, client.GracePeriodSeconds(0)))
	require.NoError(t, kube.Delete(t.Context(), &corev1.Pod{Name: "steady-gateway-0", Namespace: env.Namespace()}, client.GracePeriodSeconds(0)))
	require.NoError(t, kube.Get(t.Context(), identityKey, identity))
	require.Equal(t, identityUID, identity.UID)

	t.Log("The label returns: the pool is declared again at a higher generation with the same ServiceAccount, Pending while no replica is a member yet")
	l2SetRoutingKey(t, kube, env.Namespace(), "function-21")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) || !assert.NotNil(c, source.Status.L2) {
			return
		}
		assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		assert.Greater(c, source.Status.L2.Generation, firstGeneration)
		assert.Equal(c, "function-21", source.Status.L2.RoutingKey)
		for _, conditionType := range []string{v1beta1.DGDConditionL2Routable, v1beta1.DGDConditionL2Coverage} {
			condition := meta.FindStatusCondition(source.Status.Conditions, conditionType)
			if assert.NotNil(c, condition, conditionType) {
				assert.Equal(c, metav1.ConditionUnknown, condition.Status, conditionType)
				assert.Equal(c, v1beta1.DGDL2ReasonPending, condition.Reason, conditionType)
			}
		}
	}, 20*time.Second, 50*time.Millisecond)
	require.NoError(t, kube.Get(t.Context(), identityKey, identity))
	require.Equal(t, identityUID, identity.UID)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		recorded := &eventsv1.EventList{}
		if assert.NoError(c, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace()))) {
			reasons := []string{}
			for _, item := range recorded.Items {
				reasons = append(reasons, item.Reason)
			}
			assert.Contains(c, reasons, "PoolRedeclared")
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("A read that shows the replica a member ends the window: routable with full coverage")
	membership.set("steady-relay-1", 1)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		routable := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Routable)
		coverage := meta.FindStatusCondition(source.Status.Conditions, v1beta1.DGDConditionL2Coverage)
		if assert.NotNil(c, routable) && assert.NotNil(c, coverage) {
			assert.Equal(c, v1beta1.DGDL2ReasonMember, routable.Reason)
			assert.Equal(c, v1beta1.DGDL2ReasonAllStargates, coverage.Reason)
		}
	}, 20*time.Second, 50*time.Millisecond)
}

// D-DEP-13 (SRD MDL-17, PRL-02): a replica that never reports leaving cannot
// hold the DGD forever; the finalizer is released when the bound expires.
func TestL2WithdrawalBoundReleasesTheFinalizer(t *testing.T) {
	t.Log("Start the DGD controller with a one-second withdrawal bound")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		DiscoverySeed: "https://stargate.l2.example", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Second}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-7")

	t.Log("Declare a pool whose one replica stays a member")
	source := l2PoolDGD("stuck", env.Namespace(), &v1beta1.L2Spec{Models: []string{"stuck-model"}})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
		_, err := l2FrontendDCD(t.Context(), kube, source)
		assert.NoError(c, err)
	}, 20*time.Second, 50*time.Millisecond)
	l2RunningRelayPod(t, kube, source, "stuck-relay-0")
	membership.set("stuck-relay-0", 1)

	t.Log("Deleting the DGD withdraws, waits for the bound, then lets the DGD go")
	require.NoError(t, kube.Delete(t.Context(), source))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), key, source)))
	}, 20*time.Second, 50*time.Millisecond)
}

// D-DEP-13 (SRD MDL-17, PRL-02): deleting the namespace of an L2 DGD never
// wedges its finalizer: nothing is recreated in the terminating namespace,
// and the bound runs from the DGD's deletion, whatever the writes do.
func TestL2NamespaceDeletionReleasesWithinTheBound(t *testing.T) {
	t.Log("Declare a pool whose replica stays a member, with a two-second bound")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: 2 * time.Second}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-9")
	source := l2PoolDGD("doomed", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
		_, err := l2FrontendDCD(t.Context(), kube, source)
		assert.NoError(c, err)
	}, 20*time.Second, 50*time.Millisecond)
	l2RunningRelayPod(t, kube, source, "doomed-relay-0")
	membership.set("doomed-relay-0", 1)

	t.Log("Delete the namespace, then, as its controller would, the DGD and the pool's ConfigMaps")
	require.NoError(t, kube.Delete(t.Context(), &corev1.Namespace{Name: env.Namespace()}))
	require.NoError(t, kube.Delete(t.Context(), source))
	for _, name := range []string{"doomed-l2", "doomed-l2-platform"} {
		require.NoError(t, client.IgnoreNotFound(kube.Delete(t.Context(), &corev1.ConfigMap{Name: name, Namespace: env.Namespace()})))
	}

	t.Log("The DGD goes within the bound, and no declaration ConfigMap is recreated in the terminating namespace")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), key, source)))
	}, 20*time.Second, 50*time.Millisecond)
	assert.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "doomed-l2"}, &corev1.ConfigMap{})))
}

// D-DEP-13 (SRD MDL-17, PRL-02), D-DEP-14 (SRD MDL-18): a declaration
// ConfigMap the operator may not write (here a foreign one of the same name)
// holds the finalizer only until the bound; the release is reported.
func TestL2WithdrawalBoundReleasesWhenTheDeclarationCannotBeRemoved(t *testing.T) {
	t.Log("Declare a pool with a one-second bound")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Second}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-11")
	source := l2PoolDGD("blocked", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("Replace the declaration ConfigMap with a foreign one the operator refuses to write, then delete the DGD")
	require.NoError(t, kube.Delete(t.Context(), &corev1.ConfigMap{Name: "blocked-l2", Namespace: env.Namespace()}))
	foreign := &corev1.ConfigMap{Name: "blocked-l2", Namespace: env.Namespace(), Data: map[string]string{l2.DeclarationFileKey: "{}"}}
	require.NoError(t, kube.Create(t.Context(), foreign))
	require.NoError(t, kube.Delete(t.Context(), source))

	t.Log("The DGD goes at the bound, the foreign ConfigMap is left as it was, and a Warning explains the release")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), key, source)))
	}, 20*time.Second, 50*time.Millisecond)
	require.NoError(t, kube.Get(t.Context(), client.ObjectKeyFromObject(foreign), foreign))
	require.Equal(t, map[string]string{l2.DeclarationFileKey: "{}"}, foreign.Data)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		recorded := &eventsv1.EventList{}
		if !assert.NoError(c, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace()))) {
			return
		}
		reasons := []string{}
		for _, item := range recorded.Items {
			reasons = append(reasons, item.Reason)
		}
		assert.Contains(c, reasons, "PoolDeclarationNotRemoved")
	}, 20*time.Second, 50*time.Millisecond)
}

// D-DEP-13 (SRD MDL-17, PRL-02): a declaration ConfigMap a tenant marked
// immutable cannot lose pool.json, and the in-place withdrawal still ends at
// its bound: withdrawnAt stands while the removal keeps failing. Without a
// wired Pod, the ConfigMap is then deleted.
func TestL2InPlaceBoundReleasesWithAnImmutableDeclaration(t *testing.T) {
	t.Log("Declare a pool with a one-second bound")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Second}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-17")
	source := l2PoolDGD("frozen", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	declarationKey := client.ObjectKey{Namespace: env.Namespace(), Name: "frozen-l2"}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		_, declared, err := l2DeclaredFile(t.Context(), kube, key)
		assert.NoError(c, err)
		assert.True(c, declared)
		if assert.NoError(c, kube.Get(t.Context(), key, source)) && assert.NotNil(c, source.Status.L2) {
			assert.True(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
			assert.NotNil(c, source.Status.L2.DeclaredAt)
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("The tenant marks the declaration ConfigMap immutable, then the owner removes spec.l2")
	configMap := &corev1.ConfigMap{}
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := kube.Get(t.Context(), declarationKey, configMap); err != nil {
			return err
		}
		configMap.Immutable = new(true)
		return kube.Update(t.Context(), configMap)
	}))
	l2SetSpec(t, kube, key, nil)

	t.Log("The finalizer is released at the bound, the wiring goes and a Warning reports the declaration that could not be removed")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		if assert.NotNil(c, source.Status.L2) {
			assert.NotNil(c, source.Status.L2.WithdrawnAt)
		}
		child, err := l2FrontendDCD(t.Context(), kube, source)
		if assert.NoError(c, err) {
			assert.Empty(c, child.Spec.PodTemplate.Spec.ServiceAccountName)
			assert.Nil(c, findEnv(dynamo.GetMainContainerFromPodSpec(&child.Spec.PodTemplate.Spec).Env, "DYN_L2_POOL_CONFIG"))
		}
		recorded := &eventsv1.EventList{}
		if assert.NoError(c, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace()))) {
			reasons := []string{}
			for _, item := range recorded.Items {
				reasons = append(reasons, item.Reason)
			}
			assert.Contains(c, reasons, "PoolDeclarationNotRemoved")
		}
	}, 20*time.Second, 50*time.Millisecond)

	t.Log("No wired Pod mounts the immutable declaration, so it is deleted")
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.True(c, apierrors.IsNotFound(kube.Get(t.Context(), declarationKey, &corev1.ConfigMap{})))
	}, 20*time.Second, 50*time.Millisecond)
}

// D-DEP-03 (SRD MDL-01), D-PRL-02 (SRD PRL-02, DSC-07): a generation a tenant
// writes into the declaration ConfigMap (2^63, 2^64-1) is never adopted: the
// operator restores its own, reports the write, keeps status.l2 positive,
// and a later re-declaration still rises above the operator's generation.
func TestL2TenantGenerationIsNeverAdopted(t *testing.T) {
	t.Log("Declare a pool")
	membership := newFakeL2Membership()
	env := l2StartController(t, configv1alpha1.L2Configuration{
		Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 100 * time.Millisecond},
	}, membership)
	kube := env.Client()
	l2SetRoutingKey(t, kube, env.Namespace(), "function-13")
	source := l2PoolDGD("tenant", env.Namespace(), &v1beta1.L2Spec{})
	require.NoError(t, kube.Create(t.Context(), source))
	l2FeedCertificate(t, kube, source)
	key := client.ObjectKeyFromObject(source)
	var operatorGeneration uint64
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		file, declared, err := l2DeclaredFile(t.Context(), kube, key)
		if !assert.NoError(c, err) || !assert.True(c, declared) || !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		if assert.NotNil(c, source.Status.L2) {
			assert.Equal(c, int64(file.Generation), source.Status.L2.Generation)
		}
		operatorGeneration = file.Generation
	}, 20*time.Second, 50*time.Millisecond)

	for _, tenantGeneration := range []string{"9223372036854775808", "18446744073709551615"} {
		t.Log("The tenant writes generation", tenantGeneration, "into pool.json; the operator restores its own and reports the write")
		configMap := &corev1.ConfigMap{}
		require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
			if err := kube.Get(t.Context(), client.ObjectKey{Namespace: env.Namespace(), Name: "tenant-l2"}, configMap); err != nil {
				return err
			}
			configMap.Data[l2.DeclarationFileKey] = `{"backend_kind":"dynamo","routing_key":"function-13","models":[{"name":"Qwen/Qwen3-0.6B"}],"generation":` + tenantGeneration + `}`
			return kube.Update(t.Context(), configMap)
		}))
		require.EventuallyWithT(t, func(c *assert.CollectT) {
			file, declared, err := l2DeclaredFile(t.Context(), kube, key)
			if !assert.NoError(c, err) || !assert.True(c, declared) || !assert.NoError(c, kube.Get(t.Context(), key, source)) {
				return
			}
			assert.Equal(c, operatorGeneration, file.Generation)
			if assert.NotNil(c, source.Status.L2) {
				assert.Equal(c, int64(operatorGeneration), source.Status.L2.Generation)
			}
			recorded := &eventsv1.EventList{}
			if assert.NoError(c, kube.List(t.Context(), recorded, client.InNamespace(env.Namespace()))) {
				// The events recorder folds repeats of one reason into a series, so
				// the first write's note stands for both.
				found := false
				for _, item := range recorded.Items {
					found = found || (item.Reason == "ImplausibleGeneration" && strings.Contains(item.Note, "9223372036854775808"))
				}
				assert.True(c, found, "an ImplausibleGeneration event reports the tenant write")
			}
		}, 20*time.Second, 50*time.Millisecond)
	}

	t.Log("Withdrawing and declaring again still rises above the operator's generation")
	l2SetSpec(t, kube, key, nil)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		if assert.NoError(c, kube.Get(t.Context(), key, source)) {
			assert.False(c, controllerutil.ContainsFinalizer(source, l2.Finalizer))
		}
	}, 20*time.Second, 50*time.Millisecond)
	l2SetSpec(t, kube, key, &v1beta1.L2Spec{})
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		file, declared, err := l2DeclaredFile(t.Context(), kube, key)
		if !assert.NoError(c, err) || !assert.True(c, declared) || !assert.NoError(c, kube.Get(t.Context(), key, source)) {
			return
		}
		assert.Greater(c, file.Generation, operatorGeneration)
		assert.LessOrEqual(c, file.Generation, uint64(math.MaxInt64))
		if assert.NotNil(c, source.Status.L2) {
			assert.Equal(c, int64(file.Generation), source.Status.L2.Generation)
		}
	}, 20*time.Second, 50*time.Millisecond)
}
