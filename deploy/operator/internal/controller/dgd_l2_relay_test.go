//go:build !clustertest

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
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// relayTestGraph is a DGD with one frontend and one worker (with the given
// extra worker env) that declares spec.l2 with a model, finalizer optional.
func relayTestGraph(wired bool, change func(*v1beta1.DynamoGraphDeployment)) *v1beta1.DynamoGraphDeployment {
	dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", UID: "graph-uid", Generation: 1,
		CreationTimestamp: metav1.NewTime(time.Now().Add(-time.Hour)),
		Spec: v1beta1.DynamoGraphDeploymentSpec{L2: &v1beta1.L2Spec{Models: []string{"m"}}, Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "Frontend.v1", ComponentType: v1beta1.ComponentTypeFrontend,
				PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "example/frontend:1", ImagePullPolicy: corev1.PullAlways}}}}},
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker},
		}}}
	if wired {
		dgd.Finalizers = []string{l2.Finalizer}
	}
	if change != nil {
		change(dgd)
	}
	return dgd
}

// relayTestWorkerEnv is a worker pod template whose main container sets one variable.
func relayTestWorkerEnv(name, value string) *corev1.PodTemplateSpec {
	return &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Env: []corev1.EnvVar{{Name: name, Value: value}}}}}}
}

func relayTestReconciler(t *testing.T, config *configv1alpha1.OperatorConfiguration, objects ...client.Object) (*dgdL2Reconciler, client.Client) {
	t.Helper()
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	require.NoError(t, v1beta1.AddToScheme(scheme))
	kube := fake.NewClientBuilder().WithScheme(scheme).WithObjects(objects...).
		WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).Build()
	return newDGDL2Reconciler(kube, nil, config, l2.NewObserver(kube, nil, time.Second)), kube
}

func relayTestConfig(change func(*configv1alpha1.OperatorConfiguration)) *configv1alpha1.OperatorConfiguration {
	config := &configv1alpha1.OperatorConfiguration{
		Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes},
		L2: configv1alpha1.L2Configuration{Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
			Feed:              configv1alpha1.L2FeedConfiguration{Insecure: true},
			WithdrawalTimeout: metav1.Duration{Duration: time.Hour}, StatusInterval: metav1.Duration{Duration: 15 * time.Second}},
	}
	if change != nil {
		change(config)
	}
	return config
}

// D-PRL-09 (SRD PRL-01, PRL-03), D-DEP-10 (SRD MDL-01, MDL-14), D-DEP-12 (SRD
// MDL-16): what the relay watches and runs, and which graphs have no relay.
func TestL2ResolveRelay(t *testing.T) {
	for _, test := range []struct {
		name       string
		config     func(*configv1alpha1.OperatorConfiguration)
		change     func(*v1beta1.DynamoGraphDeployment)
		wantReason string
		wantInputs *l2.RelayInputs
	}{
		{name: "the frontend's image, its Service and the worker's namespace",
			wantInputs: &l2.RelayInputs{Image: "example/frontend:1", ImagePullPolicy: corev1.PullAlways, ProxyService: "graph-frontend-v1",
				DynamoNamespace: "ns-graph", SourceNamespaces: []string{"ns-graph"}}},
		{name: "the operator's relay image wins",
			config:     func(c *configv1alpha1.OperatorConfiguration) { c.L2.RelayImage = "example/relay:2" },
			wantInputs: &l2.RelayInputs{Image: "example/relay:2", ImagePullPolicy: corev1.PullAlways, ProxyService: "graph-frontend-v1", DynamoNamespace: "ns-graph", SourceNamespaces: []string{"ns-graph"}}},
		{name: "a status-reported runtime namespace is the source, as Pool Relay computes it",
			change: func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Status.Components = map[string]v1beta1.ComponentReplicaStatus{"decode": {RuntimeNamespace: "ns-graph-abc123"}}
			},
			wantInputs: &l2.RelayInputs{Image: "example/frontend:1", ImagePullPolicy: corev1.PullAlways, ProxyService: "graph-frontend-v1", DynamoNamespace: "ns-graph", SourceNamespaces: []string{"ns-graph-abc123"}}},
		{name: "the graph's event plane is copied from spec.env and the worker",
			change: func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Env = []corev1.EnvVar{{Name: "DYN_EVENT_PLANE", Value: "nats"}}
				dgd.Spec.Components[1].PodTemplate = relayTestWorkerEnv("NATS_SERVER", "nats://own:4222")
			},
			wantInputs: &l2.RelayInputs{Image: "example/frontend:1", ImagePullPolicy: corev1.PullAlways, ProxyService: "graph-frontend-v1", DynamoNamespace: "ns-graph", SourceNamespaces: []string{"ns-graph"},
				Env: []corev1.EnvVar{{Name: "DYN_EVENT_PLANE", Value: "nats"}, {Name: "NATS_SERVER", Value: "nats://own:4222"}}}},
		{name: "the NATS event plane falls back to the operator's NATS address",
			config: func(c *configv1alpha1.OperatorConfiguration) { c.Infrastructure.NATSAddress = "nats://operator:4222" },
			change: func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Env = []corev1.EnvVar{{Name: "DYN_EVENT_PLANE", Value: "NATS"}}
			},
			wantInputs: &l2.RelayInputs{Image: "example/frontend:1", ImagePullPolicy: corev1.PullAlways, ProxyService: "graph-frontend-v1", DynamoNamespace: "ns-graph", SourceNamespaces: []string{"ns-graph"},
				Env: []corev1.EnvVar{{Name: "DYN_EVENT_PLANE", Value: "NATS"}, {Name: "NATS_SERVER", Value: "nats://operator:4222"}}}},
		{name: "etcd discovery is refused", config: func(c *configv1alpha1.OperatorConfiguration) {
			c.Discovery.Backend = configv1alpha1.DiscoveryBackendEtcd
		},
			wantReason: v1beta1.DGDL2ReasonUnsupportedDiscovery},
		{name: "container-mode discovery is refused",
			change: func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[1].PodTemplate = relayTestWorkerEnv("DYN_KUBE_DISCOVERY_MODE", "container")
			},
			wantReason: v1beta1.DGDL2ReasonUnsupportedDiscovery},
		{name: "a worker in the global Dynamo namespace is refused",
			change:     func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Spec.Components[1].GlobalDynamoNamespace = true },
			wantReason: v1beta1.DGDL2ReasonUnsupportedSourceScope},
		{name: "a frontend in the global Dynamo namespace is refused",
			change:     func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Spec.Components[0].GlobalDynamoNamespace = true },
			wantReason: v1beta1.DGDL2ReasonUnsupportedSourceScope},
		{name: "a graph with no worker is refused",
			change:     func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Spec.Components = dgd.Spec.Components[:1] },
			wantReason: v1beta1.DGDL2ReasonNoWorkers},
		{name: "no image anywhere is refused",
			change: func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = ""
			},
			wantReason: v1beta1.DGDL2ReasonInvalid},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Resolve the relay of a graph")
			dgd := relayTestGraph(false, test.change)
			reconciler, _ := relayTestReconciler(t, relayTestConfig(test.config))
			inputs, refusal, err := reconciler.resolveRelay(dgd)
			require.NoError(t, err)

			t.Log("A refusal has a reason and no relay inputs; otherwise the inputs are exactly those")
			if test.wantReason != "" {
				require.Nil(t, inputs)
				require.NotNil(t, refusal)
				require.Equal(t, test.wantReason, refusal.Reason, refusal.Message)
				require.Nil(t, refusal.Declaration)
				return
			}
			require.Nil(t, refusal)
			require.Equal(t, test.wantInputs, inputs)
		})
	}
}

// D-PXY-15 (SRD PXY-07), D-DEP-12 (SRD MDL-16): the feed certificate Secret is
// a prerequisite. A pool not wired yet is refused until it exists; a wired
// pool keeps serving and the message names the missing Secret.
func TestL2FeedCertificatePrerequisite(t *testing.T) {
	namespace := &corev1.Namespace{Name: "ns", Labels: map[string]string{l2.RoutingKeyLabel: "k"}}
	for _, test := range []struct {
		name         string
		wired        bool
		secret       bool
		wantAccepted metav1.ConditionStatus
		wantReason   string
		wantMissing  bool
	}{
		{name: "not wired, no Secret: refused", wantAccepted: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonFeedCertificateMissing, wantMissing: true},
		{name: "not wired, the Secret exists: declared", secret: true, wantAccepted: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonAccepted},
		{name: "wired, the Secret went: still declared, named in the message", wired: true, wantAccepted: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonAccepted, wantMissing: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Reconcile a graph whose frontend certificate Secret is present or not")
			dgd := relayTestGraph(test.wired, nil)
			objects := []client.Object{dgd, namespace.DeepCopy()}
			if test.secret {
				objects = append(objects, &corev1.Secret{Name: "graph-l2-feed-tls", Namespace: "ns"})
			}
			reconciler, kube := relayTestReconciler(t, relayTestConfig(nil), objects...)
			result, err := reconciler.Reconcile(t.Context(), dgd)
			require.NoError(t, err)

			t.Log("L2Accepted carries the verdict, and the message the prerequisite")
			require.NotNil(t, result.Accepted)
			require.Equal(t, test.wantAccepted, result.Accepted.Status, result.Accepted.Message)
			require.Equal(t, test.wantReason, result.Accepted.Reason)
			if test.wantMissing {
				require.Contains(t, result.Accepted.Message, `Secret "graph-l2-feed-tls"`)
				require.Contains(t, result.Accepted.Message, "graph-frontend-v1.ns.svc")
			} else {
				require.NotContains(t, result.Accepted.Message, "feed-tls")
			}

			t.Log("The frontend is rendered with its feed only while the Secret exists: a wired pool without it runs degraded, never stuck")
			if test.wantAccepted == metav1.ConditionTrue {
				require.NotNil(t, dgd.Status.L2)
				require.Equal(t, test.secret, dgd.Status.L2.FeedCertificate)
				require.Equal(t, test.secret, l2.ResolveFrontendWiring(dgd).Feed)
			}

			t.Log("A refused pool writes no relay and no finalizer; a declared one writes the relay")
			relay := &appsv1.Deployment{}
			err = kube.Get(t.Context(), client.ObjectKey{Namespace: "ns", Name: "graph-l2-relay"}, relay)
			if test.wantAccepted == metav1.ConditionFalse {
				require.True(t, apierrors.IsNotFound(err))
				return
			}
			require.NoError(t, err)
		})
	}
}

// D-PRL-09, D-DEP-10, D-DEP-14 (SRD MDL-18): a declared pool writes every relay
// object, owned by the DGD with the managed-by label, and the feed's
// ClusterRoleBinding in cluster-wide mode only.
func TestL2WritesTheRelayObjects(t *testing.T) {
	namespace := &corev1.Namespace{Name: "ns", Labels: map[string]string{l2.RoutingKeyLabel: "k"}}
	for _, test := range []struct {
		name          string
		restricted    bool
		networkPolicy bool
		wantBinding   bool
	}{
		{name: "cluster-wide, no NetworkPolicy by default", wantBinding: true},
		{name: "cluster-wide, NetworkPolicy asked for", networkPolicy: true, wantBinding: true},
		{name: "namespace-restricted", restricted: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Reconcile a declarable graph")
			dgd := relayTestGraph(false, nil)
			config := relayTestConfig(func(c *configv1alpha1.OperatorConfiguration) {
				if test.restricted {
					c.Namespace.Restricted = "ns"
				}
				c.L2.Feed.NetworkPolicy = test.networkPolicy
			})
			reconciler, kube := relayTestReconciler(t, config, dgd, namespace.DeepCopy(), &corev1.Secret{Name: "graph-l2-feed-tls", Namespace: "ns"})
			_, err := reconciler.Reconcile(t.Context(), dgd)
			require.NoError(t, err)

			t.Log("Every namespaced relay object exists, is controlled by the DGD and carries the managed-by label")
			t.Log("The finalizer is held before the relay objects, and status records the feed certificate for the frontend's rendering")
			require.Contains(t, dgd.Finalizers, l2.Finalizer)
			require.NotNil(t, dgd.Status.L2)
			require.True(t, dgd.Status.L2.FeedCertificate)
			require.True(t, l2.ResolveFrontendWiring(dgd).Feed)
			for _, object := range []client.Object{&corev1.ServiceAccount{}, &rbacv1.Role{}, &rbacv1.RoleBinding{}, &appsv1.Deployment{}} {
				require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: "ns", Name: "graph-l2-relay"}, object), "%T", object)
				require.True(t, metav1.IsControlledBy(object, dgd), "%T", object)
				require.Equal(t, "dynamo-operator", object.GetLabels()["app.kubernetes.io/managed-by"], "%T", object)
			}
			policy := &networkingv1.NetworkPolicy{}
			err = kube.Get(t.Context(), client.ObjectKey{Namespace: "ns", Name: "graph-l2-feed"}, policy)
			if test.networkPolicy {
				require.NoError(t, err)
				require.True(t, metav1.IsControlledBy(policy, dgd))
				require.Equal(t, "Frontend.v1", policy.Spec.PodSelector.MatchLabels["nvidia.com/dynamo-component"])
			} else {
				require.True(t, apierrors.IsNotFound(err), "the feed NetworkPolicy is the platform's opt-in")
			}

			t.Log("The feed's ClusterRoleBinding exists only where the operator may write cluster objects")
			binding := &rbacv1.ClusterRoleBinding{}
			err = kube.Get(t.Context(), client.ObjectKey{Name: l2.FeedClusterRoleBindingName("ns", "graph")}, binding)
			if !test.wantBinding {
				require.True(t, apierrors.IsNotFound(err))
				return
			}
			require.NoError(t, err)
			require.Equal(t, "system:auth-delegator", binding.RoleRef.Name)
			require.Empty(t, binding.OwnerReferences)
		})
	}
}

// D-DEP-14 (SRD MDL-18): the feed's ClusterRoleBinding is never taken from
// another writer, is taken over from an earlier DGD of the same name, is
// repaired when edited and is deleted only when the operator wrote it for
// this DGD.
func TestL2FeedClusterRoleBindingOwnership(t *testing.T) {
	dgd := relayTestGraph(true, nil)
	desired := l2.RenderFeedClusterRoleBinding(dgd)

	t.Log("A binding of that name that the operator did not write is a conflict and is not deleted")
	foreign := &rbacv1.ClusterRoleBinding{Name: desired.Name, RoleRef: desired.RoleRef}
	reconciler, kube := relayTestReconciler(t, relayTestConfig(nil), foreign.DeepCopy())
	require.ErrorContains(t, reconciler.syncFeedClusterRoleBinding(t.Context(), dgd), "was not written by the operator")
	require.NoError(t, reconciler.deleteFeedClusterRoleBinding(t.Context(), dgd))
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Name: desired.Name}, &rbacv1.ClusterRoleBinding{}))

	t.Log("The binding of an earlier DGD of the same name is taken over, and an edited subject is repaired")
	previous := desired.DeepCopy()
	previous.Annotations = map[string]string{l2.AnnotationOwnerUID: "old-uid"}
	previous.Subjects = nil
	reconciler, kube = relayTestReconciler(t, relayTestConfig(nil), previous)
	require.NoError(t, reconciler.syncFeedClusterRoleBinding(t.Context(), dgd))
	current := &rbacv1.ClusterRoleBinding{}
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Name: desired.Name}, current))
	require.Equal(t, desired.Subjects, current.Subjects)
	require.Equal(t, string(dgd.UID), current.Annotations[l2.AnnotationOwnerUID])

	t.Log("A binding with another roleRef is replaced, since roleRef is immutable")
	other := desired.DeepCopy()
	other.RoleRef.Name = "cluster-admin"
	reconciler, kube = relayTestReconciler(t, relayTestConfig(nil), other)
	require.NoError(t, reconciler.syncFeedClusterRoleBinding(t.Context(), dgd))
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Name: desired.Name}, current))
	require.Equal(t, "system:auth-delegator", current.RoleRef.Name)

	t.Log("The operator's own binding is deleted with the pool")
	require.NoError(t, reconciler.deleteFeedClusterRoleBinding(t.Context(), dgd))
	require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Name: desired.Name}, current)))
}

// D-DEP-13 (SRD MDL-17, PRL-02), D-PRL-09: after spec.l2 is removed and the
// finalizer released, the relay stops first and its identity and declaration
// stay until its Pods are gone; then everything it wrote goes, the feed's
// ClusterRoleBinding included.
func TestL2RetirePoolRemovesTheRelayAfterItsPods(t *testing.T) {
	t.Log("A graph whose spec.l2 was removed, with the pool's objects, a relay Pod and the feed's binding")
	dgd := relayTestGraph(false, func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Spec.L2 = nil })
	owner := []metav1.OwnerReference{{APIVersion: v1beta1.GroupVersion.String(), Kind: "DynamoGraphDeployment", Name: "graph", UID: "graph-uid", Controller: new(true)}}
	labels := map[string]string{"app.kubernetes.io/managed-by": "dynamo-operator", "app.kubernetes.io/component": "l2-relay"}
	owned := func(object client.Object, name string) client.Object {
		object.SetName(name)
		object.SetNamespace("ns")
		object.SetLabels(labels)
		object.SetOwnerReferences(owner)
		return object
	}
	relayLabels := l2.RelayPodSelector("graph")
	relayLabels[appsv1.DefaultDeploymentUniqueLabelKey] = "abc12"
	relayPod := &corev1.Pod{Name: "graph-l2-relay-abc12-x", Namespace: "ns", UID: "pod-uid", Labels: relayLabels,
		OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "graph-l2-relay-abc12", UID: "rs-uid", Controller: new(true)}},
		Status:          corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"}}
	objects := []client.Object{dgd, relayPod,
		owned(&appsv1.Deployment{}, "graph-l2-relay"), owned(&networkingv1.NetworkPolicy{}, "graph-l2-feed"),
		owned(&rbacv1.RoleBinding{}, "graph-l2-relay"), owned(&rbacv1.Role{}, "graph-l2-relay"), owned(&corev1.ServiceAccount{}, "graph-l2-relay"),
		owned(&corev1.ConfigMap{}, "graph-l2"), owned(&corev1.ConfigMap{}, "graph-l2-platform"), owned(&corev1.ServiceAccount{}, "graph-l2"),
		l2.RenderFeedClusterRoleBinding(dgd)}
	reconciler, kube := relayTestReconciler(t, relayTestConfig(nil), objects...)

	t.Log("The Deployment goes at once; its Pod still runs, so the rest waits (pending)")
	pending, err := reconciler.retirePool(t.Context(), dgd)
	require.NoError(t, err)
	require.True(t, pending)
	require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Namespace: "ns", Name: "graph-l2-relay"}, &appsv1.Deployment{})))
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: "ns", Name: "graph-l2-relay"}, &corev1.ServiceAccount{}))
	require.NoError(t, kube.Get(t.Context(), client.ObjectKey{Namespace: "ns", Name: "graph-l2"}, &corev1.ConfigMap{}))

	t.Log("With the Pod gone everything the pool wrote is deleted, and nothing is pending")
	require.NoError(t, kube.Delete(t.Context(), relayPod))
	pending, err = reconciler.retirePool(t.Context(), dgd)
	require.NoError(t, err)
	require.False(t, pending)
	for _, gone := range []struct {
		object client.Object
		key    client.ObjectKey
	}{
		{&networkingv1.NetworkPolicy{}, client.ObjectKey{Namespace: "ns", Name: "graph-l2-feed"}},
		{&rbacv1.RoleBinding{}, client.ObjectKey{Namespace: "ns", Name: "graph-l2-relay"}},
		{&rbacv1.Role{}, client.ObjectKey{Namespace: "ns", Name: "graph-l2-relay"}},
		{&corev1.ServiceAccount{}, client.ObjectKey{Namespace: "ns", Name: "graph-l2-relay"}},
		{&corev1.ServiceAccount{}, client.ObjectKey{Namespace: "ns", Name: "graph-l2"}},
		{&corev1.ConfigMap{}, client.ObjectKey{Namespace: "ns", Name: "graph-l2"}},
		{&corev1.ConfigMap{}, client.ObjectKey{Namespace: "ns", Name: "graph-l2-platform"}},
		{&rbacv1.ClusterRoleBinding{}, client.ObjectKey{Name: l2.FeedClusterRoleBindingName("ns", "graph")}},
	} {
		require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), gone.key, gone.object)), "%T %s", gone.object, gone.key.Name)
	}
}

// D-DEP-13 (SRD MDL-17): the feed's cluster-scoped binding is deleted for a
// deleting DGD that is not wired, so it never outlives its DGD.
func TestL2RetirePoolDeletesTheFeedBindingOfADeletingDGD(t *testing.T) {
	t.Log("A deleting DGD with the feed's binding")
	dgd := relayTestGraph(false, func(dgd *v1beta1.DynamoGraphDeployment) {
		dgd.DeletionTimestamp, dgd.Finalizers = new(metav1.Now()), []string{"example.com/hold"}
	})
	reconciler, kube := relayTestReconciler(t, relayTestConfig(nil), dgd, l2.RenderFeedClusterRoleBinding(dgd))

	t.Log("Retiring deletes the binding and reports nothing pending")
	pending, err := reconciler.retirePool(t.Context(), dgd)
	require.NoError(t, err)
	require.False(t, pending)
	require.True(t, apierrors.IsNotFound(kube.Get(t.Context(), client.ObjectKey{Name: l2.FeedClusterRoleBindingName("ns", "graph")}, &rbacv1.ClusterRoleBinding{})))
}
