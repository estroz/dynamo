// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamo

import (
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/l2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// l2RenderGraph is the test DSL for a graph with a frontend whose owner env
// collides with operator-owned names and a worker; change edits it.
func l2RenderGraph(change func(*v1beta1.DynamoGraphDeployment)) *v1beta1.DynamoGraphDeployment {
	dgd := &v1beta1.DynamoGraphDeployment{Name: "graph", Namespace: "ns", Spec: v1beta1.DynamoGraphDeploymentSpec{
		BackendFramework: "vllm",
		Env:              []corev1.EnvVar{{Name: "GENERAL", Value: "1"}},
		Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
			{ComponentName: "gateway", ComponentType: v1beta1.ComponentTypeFrontend, PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
				Containers: []corev1.Container{{Name: "main", Image: "frontend:1.8.0", Env: []corev1.EnvVar{
					{Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "hard"},
					{Name: "UNRELATED", Value: "retained"},
				}}},
			}}},
			{ComponentName: "decode", ComponentType: v1beta1.ComponentTypeWorker, PodTemplate: &corev1.PodTemplateSpec{Spec: corev1.PodSpec{
				Containers: []corev1.Container{{Name: "main", Image: "worker:1.8.0", Args: []string{"--model", "Qwen/Qwen3-0.6B"}}},
			}}},
		},
		L2: &v1beta1.L2Spec{},
	}}
	if change != nil {
		change(dgd)
	}
	return dgd
}

// l2RenderedFrontends renders dgd's frontend through the generated-DCD path
// and the Grove path and returns both Pod specs, in that order.
func l2RenderedFrontends(t *testing.T, dgd *v1beta1.DynamoGraphDeployment, config *configv1alpha1.OperatorConfiguration) []*corev1.PodSpec {
	t.Helper()
	children, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)
	child := children["gateway"]
	child.OwnerReferences = []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: dgd.Name, Controller: new(true)}}
	childPod, err := renderStoredEnvironment(child, config, RoleMain)
	require.NoError(t, err)
	pcs, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, config, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
	require.NoError(t, err)
	clique := cliqueByName(pcs, "gateway")
	require.NotNil(t, clique)
	return []*corev1.PodSpec{childPod, &clique.Spec.PodSpec}
}

// D-DEP-10 (SRD MDL-01, MDL-14, PSA-08): spec.l2 is compiled into the frontend
// before rendering, so the generated DCD and the Grove clique carry the same
// pool proxy wiring, and only while the L2 finalizer is held.
func TestL2FrontendRenderingAcrossProviders(t *testing.T) {
	for _, origin := range []string{"1.7.0", "1.8.0", ""} {
		t.Run("origin="+origin, func(t *testing.T) {
			t.Log("Render a declared pool's graph through both providers")
			dgd := l2RenderGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Finalizers = []string{l2.Finalizer}
				if origin != "" {
					dgd.Annotations = map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: origin}
				}
			})
			original := dgd.DeepCopy()
			config := &configv1alpha1.OperatorConfiguration{Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes}}
			pods := l2RenderedFrontends(t, dgd, config)

			for _, pod := range pods {
				t.Log("The frontend runs as the pool identity, not the discovery ServiceAccount")
				require.Equal(t, "graph-l2", pod.ServiceAccountName)
				main := GetMainContainerFromPodSpec(pod)
				require.NotNil(t, main)

				t.Log("Operator-owned L2 and affinity settings win over the owner's")
				require.Equal(t, &corev1.EnvVar{Name: "DYN_L2_POOL_CONFIG", Value: "/etc/dynamo/l2/pool/pool.json"}, findEnvVar(main.Env, "DYN_L2_POOL_CONFIG"))
				require.Equal(t, &corev1.EnvVar{Name: "DYN_L2_REPLICA_ID", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.uid"}}}, findEnvVar(main.Env, "DYN_L2_REPLICA_ID"))
				require.Equal(t, "soft", findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_MODE").Value)
				require.Equal(t, "900", findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS").Value)
				require.Equal(t, "retained", findEnvVar(main.Env, "UNRELATED").Value)
				t.Log("The pool serves the Anthropic Messages format too (D-PXY-14)")
				require.Equal(t, &corev1.EnvVar{Name: "DYN_ENABLE_ANTHROPIC_API", Value: "true"}, findEnvVar(main.Env, "DYN_ENABLE_ANTHROPIC_API"))
				require.NotNil(t, findEnvVar(main.Env, "DYN_L2_DISCOVERY_SEED").ValueFrom.ConfigMapKeyRef)

				t.Log("The declaration is mounted as a directory, never through subPath")
				require.Contains(t, main.VolumeMounts, corev1.VolumeMount{Name: "dynamo-l2-pool", MountPath: "/etc/dynamo/l2/pool", ReadOnly: true})
				for _, mount := range main.VolumeMounts {
					require.Empty(t, mount.SubPath, mount.Name)
				}
				require.Contains(t, pod.Volumes, corev1.Volume{Name: "dynamo-l2-token", Projected: &corev1.ProjectedVolumeSource{
					Sources: []corev1.VolumeProjection{{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{Audience: "stargate", ExpirationSeconds: new(int64(3600)), Path: "token"}}},
				}})
			}
			require.Equal(t, pods[0].Containers[0].Env, pods[1].Containers[0].Env)

			t.Log("Workers are never wired and the authored DGD is not mutated")
			children, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
			require.NoError(t, err)
			workerMain := GetMainContainerFromPodSpec(&children["decode"].Spec.PodTemplate.Spec)
			require.Nil(t, findEnvVar(workerMain.Env, "DYN_L2_POOL_CONFIG"))
			require.Equal(t, original, dgd)

			t.Log("Without the finalizer (not yet declared, or withdrawn) the frontend is not wired")
			unwired := l2RenderedFrontends(t, l2RenderGraph(nil), config)
			for _, pod := range unwired {
				require.Equal(t, "graph-k8s-service-discovery", pod.ServiceAccountName)
				main := GetMainContainerFromPodSpec(pod)
				require.Nil(t, findEnvVar(main.Env, "DYN_L2_POOL_CONFIG"))
				require.Nil(t, findEnvVar(main.Env, "DYN_ENABLE_ANTHROPIC_API"), "an unwired frontend is not changed")
				require.Equal(t, "hard", findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_MODE").Value)
			}
		})
	}
}

// D-DEP-10 (SRD MDL-14), D-SG-32 (SRD PXY-14): in ordered-env mode (origin
// 1.8.0) graph env is a layer of its own that the frontend's env does not
// replace, so admission keeps the affinity mode and TTL out of it when
// spec.l2 is set. With the graph env admission accepts, the frontend's
// affinity is the operator's alone: soft, with spec.l2's TTL, or no TTL when
// affinity is disabled. The owner's table size reaches it, and workers keep
// the mode and TTL of their own Pod template.
func TestL2AffinityInOrderedEnvMode(t *testing.T) {
	for _, test := range []struct {
		name    string
		enabled bool
		wantTTL *corev1.EnvVar
	}{
		{name: "affinity enabled: the operator's TTL", enabled: true, wantTTL: &corev1.EnvVar{Name: "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", Value: "900"}},
		{name: "affinity disabled: no TTL reaches the frontend"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("A declared pool in ordered-env mode, with the graph env admission accepts and a worker that sets its own affinity")
			dgd := l2RenderGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Finalizers = []string{l2.Finalizer}
				dgd.Annotations = map[string]string{consts.KubeAnnotationDynamoOperatorOriginVersion: "1.8.0"}
				dgd.Spec.Env = append(dgd.Spec.Env, corev1.EnvVar{Name: "DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES", Value: "100000"})
				dgd.Spec.L2.SessionAffinity = &v1beta1.L2SessionAffinitySpec{Enabled: new(test.enabled)}
				dgd.Spec.Components[1].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{
					{Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "hard"}, {Name: "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", Value: "60"}}
			})
			config := &configv1alpha1.OperatorConfiguration{}

			t.Log("Both providers render the frontend's affinity as the operator's, with the owner's table size")
			for _, pod := range l2RenderedFrontends(t, dgd, config) {
				main := GetMainContainerFromPodSpec(pod)
				require.NotNil(t, main)
				require.Equal(t, &corev1.EnvVar{Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "soft"}, findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_MODE"))
				require.Equal(t, test.wantTTL, findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"))
				require.Equal(t, "100000", findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES").Value)
				require.Equal(t, "1", findEnvVar(main.Env, "GENERAL").Value)
			}

			t.Log("Both providers render the worker with its own mode and TTL")
			children, err := GenerateDynamoComponentsDeployments(dgd, nil, nil, RollingUpdateContext{})
			require.NoError(t, err)
			worker := children["decode"]
			worker.OwnerReferences = []metav1.OwnerReference{{APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment", Name: dgd.Name, Controller: new(true)}}
			workerPod, err := renderStoredEnvironment(worker, config, RoleMain)
			require.NoError(t, err)
			pcs, err := GenerateGrovePodCliqueSet(t.Context(), dgd, nil, config, &controller_common.RuntimeConfig{}, nil, nil, nil, nil, false, nil)
			require.NoError(t, err)
			clique := cliqueByName(pcs, "decode")
			require.NotNil(t, clique)
			for _, pod := range []*corev1.PodSpec{workerPod, &clique.Spec.PodSpec} {
				main := GetMainContainerFromPodSpec(pod)
				require.NotNil(t, main)
				require.Equal(t, "hard", findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_MODE").Value)
				require.Equal(t, "60", findEnvVar(main.Env, "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS").Value)
				require.Nil(t, findEnvVar(main.Env, "DYN_L2_POOL_CONFIG"))
			}
		})
	}
}

// D-DEP-11 (SRD MDL-15, BKD-07): the declaration and the platform settings
// are outside the Pod template. Changing models, features or weight (the
// declaration's content), or the operator's L2 platform settings, renders the
// same frontend template, so neither changes its hash or restarts a Pod.
func TestL2DeclarationChangeKeepsFrontendTemplate(t *testing.T) {
	t.Log("Render the frontend of a declared pool")
	config := &configv1alpha1.OperatorConfiguration{}
	before := l2RenderGraph(func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Finalizers = []string{l2.Finalizer} })
	beforeChildren, err := GenerateDynamoComponentsDeployments(before, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)
	beforeHash, err := controller_common.GetSpecHash(beforeChildren["gateway"])
	require.NoError(t, err)
	beforePods := l2RenderedFrontends(t, before, config)

	t.Log("Change every declaration field and every platform setting")
	after := l2RenderGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
		dgd.Finalizers = []string{l2.Finalizer}
		dgd.Spec.L2 = &v1beta1.L2Spec{Models: []string{"other"}, Weight: new(int32(10)), Features: []v1beta1.L2Feature{v1beta1.L2FeatureKVAwareSelection}}
	})
	otherPlatform := &configv1alpha1.OperatorConfiguration{L2: configv1alpha1.L2Configuration{
		DiscoverySeed: "https://other", TLS: configv1alpha1.L2TLSConfiguration{CABundle: "PEM"}, DefaultInputTPSCapacity: new(1.0),
		AllowedFeatures: []string{"kv_aware_selection"},
	}}
	afterChildren, err := GenerateDynamoComponentsDeployments(after, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)
	afterHash, err := controller_common.GetSpecHash(afterChildren["gateway"])
	require.NoError(t, err)
	afterPods := l2RenderedFrontends(t, after, otherPlatform)

	t.Log("The child DCD, its spec hash and both rendered Pod templates are unchanged")
	require.Equal(t, beforeChildren["gateway"].Spec, afterChildren["gateway"].Spec)
	require.Equal(t, beforeHash, afterHash)
	require.Equal(t, beforePods, afterPods)

	t.Log("Session affinity is a launch setting: changing it does change the frontend template")
	affinity := l2RenderGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
		dgd.Finalizers = []string{l2.Finalizer}
		dgd.Spec.L2.SessionAffinity = &v1beta1.L2SessionAffinitySpec{TTLSeconds: new(int32(60))}
	})
	affinityChildren, err := GenerateDynamoComponentsDeployments(affinity, nil, nil, RollingUpdateContext{})
	require.NoError(t, err)
	require.NotEqual(t, beforeChildren["gateway"].Spec, affinityChildren["gateway"].Spec)
}

// D-PXY-15 (SRD PXY-07): the feed port is added to the frontend's ports, never
// in place of them. A non-nil authored port list replaces the default `http`
// port, whose name the frontend's probes use, so the feed port must not make
// an unauthored list non-nil.
func TestL2FrontendFeedPortIsAdditive(t *testing.T) {
	for _, test := range []struct {
		name      string
		authored  []corev1.ContainerPort
		wantPorts []corev1.ContainerPort
	}{
		{name: "no authored ports keeps the default http port",
			wantPorts: []corev1.ContainerPort{{Name: "http", ContainerPort: consts.DynamoServicePort, Protocol: corev1.ProtocolTCP}, {Name: "l2-feed", ContainerPort: 4434, Protocol: corev1.ProtocolUDP}}},
		{name: "authored ports are kept, plus the feed port",
			authored:  []corev1.ContainerPort{{Name: "metrics", ContainerPort: 9090, Protocol: corev1.ProtocolTCP}},
			wantPorts: []corev1.ContainerPort{{Name: "metrics", ContainerPort: 9090, Protocol: corev1.ProtocolTCP}, {Name: "l2-feed", ContainerPort: 4434, Protocol: corev1.ProtocolUDP}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Render a wired pool with its feed on, through both providers")
			dgd := l2RenderGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Finalizers = []string{l2.Finalizer}
				dgd.Status.L2 = &v1beta1.L2Status{FeedCertificate: true}
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Ports = test.authored
			})
			config := &configv1alpha1.OperatorConfiguration{Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes}}

			t.Log("The frontend's ports are the authored or default ones plus l2-feed")
			for _, pod := range l2RenderedFrontends(t, dgd, config) {
				require.Equal(t, test.wantPorts, GetMainContainerFromPodSpec(pod).Ports)
			}

			t.Log("Without the feed (its Secret is missing) no feed port is rendered and the defaults stay")
			dgd.Status.L2.FeedCertificate = false
			for _, pod := range l2RenderedFrontends(t, dgd, config) {
				for _, port := range GetMainContainerFromPodSpec(pod).Ports {
					require.NotEqual(t, "l2-feed", port.Name)
				}
			}
		})
	}
}
