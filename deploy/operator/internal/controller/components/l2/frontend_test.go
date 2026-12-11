// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"testing"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
)

// D-DEP-10 (SRD MDL-01, MDL-14, PSA-08), D-DEP-13 (SRD MDL-17): the finalizer,
// not spec.l2, selects the wiring, and session affinity follows spec.l2.
func TestResolveFrontendWiring(t *testing.T) {
	for _, test := range []struct {
		name string
		dgd  *v1beta1.DynamoGraphDeployment
		want *FrontendWiring
	}{
		{name: "spec.l2 without the finalizer is not wired yet", dgd: poolGraph(nil)},
		{name: "declared pool uses soft affinity with the default TTL",
			dgd:  poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Finalizers = []string{Finalizer} }),
			want: &FrontendWiring{DGDName: "llama", Namespace: "team-a", SessionAffinityEnabled: true, SessionAffinityTTLSeconds: 900}},
		{name: "the feed follows status.l2.feedCertificate",
			dgd: poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Finalizers = []string{Finalizer}
				dgd.Status.L2 = &v1beta1.L2Status{FeedCertificate: true}
			}),
			want: &FrontendWiring{DGDName: "llama", Namespace: "team-a", Feed: true, SessionAffinityEnabled: true, SessionAffinityTTLSeconds: 900}},
		{name: "owner TTL",
			dgd: poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Finalizers = []string{Finalizer}
				dgd.Spec.L2.SessionAffinity = &v1beta1.L2SessionAffinitySpec{TTLSeconds: new(int32(60))}
			}),
			want: &FrontendWiring{DGDName: "llama", Namespace: "team-a", SessionAffinityEnabled: true, SessionAffinityTTLSeconds: 60}},
		{name: "owner disables affinity",
			dgd: poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Finalizers = []string{Finalizer}
				dgd.Spec.L2.SessionAffinity = &v1beta1.L2SessionAffinitySpec{Enabled: new(false)}
			}),
			want: &FrontendWiring{DGDName: "llama", Namespace: "team-a", SessionAffinityEnabled: false, SessionAffinityTTLSeconds: 900}},
		{name: "withdrawing pool without spec.l2 stays wired",
			dgd: poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Finalizers = []string{"nvidia.com/finalizer", Finalizer}
				dgd.Spec.L2 = nil
			}),
			want: &FrontendWiring{DGDName: "llama", Namespace: "team-a", SessionAffinityEnabled: true, SessionAffinityTTLSeconds: 900}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Resolve the wiring from the DGD alone")
			require.Equal(t, test.want, ResolveFrontendWiring(test.dgd))
		})
	}
}

// D-DEP-10 (SRD MDL-14, PSA-08), D-DEP-11 (SRD MDL-15), D-SEC-03 (SRD PSA-02),
// D-SG-32 (SRD PXY-14): the rendered proxy wiring of a frontend Pod.
func TestFrontendWiringApply(t *testing.T) {
	t.Log("Wire a frontend whose owner env repeats operator-owned names")
	wiring := &FrontendWiring{DGDName: "llama", Namespace: "team-a", Feed: true, SessionAffinityEnabled: true, SessionAffinityTTLSeconds: 900}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}
	pod := &corev1.PodSpec{
		Volumes:    []corev1.Volume{{Name: "models"}},
		Containers: []corev1.Container{{Name: "main", Env: []corev1.EnvVar{{Name: "A", Value: "1"}, {Name: EnvPoolConfig, Value: "/owner"}, {Name: EnvEnableAnthropicAPI, Value: "false"}, {Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "hard"}}, VolumeMounts: []corev1.VolumeMount{{Name: "models", MountPath: "/models"}}}},
	}
	require.NoError(t, wiring.Apply(component, pod, &pod.Containers[0]))
	main := pod.Containers[0]

	t.Log("The frontend runs as the pool identity")
	require.Equal(t, "llama-l2", pod.ServiceAccountName)

	t.Log("Operator-owned env comes first, platform values from the platform ConfigMap, owner duplicates dropped")
	platformRef := func(name string) corev1.EnvVar {
		return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
			Name: "llama-l2-platform", Key: name, Optional: new(true)}}}
	}
	require.Equal(t, []corev1.EnvVar{
		{Name: "DYN_L2_POOL_CONFIG", Value: "/etc/dynamo/l2/pool/pool.json"},
		{Name: "DYN_L2_TOKEN_FILE", Value: "/var/run/secrets/l2.nvidia.com/serviceaccount/token"},
		{Name: "DYN_L2_REPLICA_ID", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.uid"}}},
		platformRef("DYN_L2_DISCOVERY_SEED"),
		platformRef("DYN_L2_SEED"),
		platformRef("DYN_L2_TLS_CA_PATH"),
		platformRef("DYN_L2_TLS_SERVER_NAME"),
		platformRef("DYN_L2_TLS_INSECURE"),
		platformRef("DYN_L2_INPUT_TPS_CAPACITY"),
		platformRef("DYN_L2_PRODUCTION_CONFIG_CHECK"),
		{Name: "DYN_ENABLE_ANTHROPIC_API", Value: "true"},
		platformRef("DYN_L2_FEED_LISTEN"),
		{Name: "DYN_L2_FEED_CERT_PATH", Value: "/etc/dynamo/l2-feed/tls.crt"},
		{Name: "DYN_L2_FEED_KEY_PATH", Value: "/etc/dynamo/l2-feed/tls.key"},
		{Name: "DYN_L2_FEED_RELAY_ACCOUNT", Value: "team-a/llama-l2-relay"},
		{Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "soft"},
		{Name: "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", Value: "900"},
		{Name: "A", Value: "1"},
	}, main.Env)

	t.Log("The declaration is a directory mount without subPath; the token is projected for audience stargate")
	require.Equal(t, []corev1.VolumeMount{
		{Name: "models", MountPath: "/models"},
		{Name: "dynamo-l2-pool", MountPath: "/etc/dynamo/l2/pool", ReadOnly: true},
		{Name: "dynamo-l2-platform", MountPath: "/etc/dynamo/l2/platform", ReadOnly: true},
		{Name: "dynamo-l2-token", MountPath: "/var/run/secrets/l2.nvidia.com/serviceaccount", ReadOnly: true},
		{Name: "dynamo-l2-feed-tls", MountPath: "/etc/dynamo/l2-feed", ReadOnly: true},
	}, main.VolumeMounts)
	t.Log("Apply leaves the ports alone (a non-nil port list would replace the frontend's default http port); EnsureFeedPort adds the UDP feed port after the defaults, once")
	require.Empty(t, main.Ports)
	main.Ports = []corev1.ContainerPort{{Name: "http", ContainerPort: 8000}}
	EnsureFeedPort(&main)
	EnsureFeedPort(&main)
	require.Equal(t, []corev1.ContainerPort{{Name: "http", ContainerPort: 8000}, {Name: "l2-feed", ContainerPort: 4434, Protocol: corev1.ProtocolUDP}}, main.Ports)
	require.Equal(t, []corev1.Volume{
		{Name: "models"},
		{Name: "dynamo-l2-pool", ConfigMap: &corev1.ConfigMapVolumeSource{
			Name: "llama-l2", Optional: new(true)}},
		{Name: "dynamo-l2-platform", ConfigMap: &corev1.ConfigMapVolumeSource{
			Name: "llama-l2-platform", Items: []corev1.KeyToPath{{Key: "ca.crt", Path: "ca.crt"}}, Optional: new(true)}},
		{Name: "dynamo-l2-token", Projected: &corev1.ProjectedVolumeSource{Sources: []corev1.VolumeProjection{{
			ServiceAccountToken: &corev1.ServiceAccountTokenProjection{Audience: "stargate", ExpirationSeconds: new(int64(3600)), Path: "token"}}}}},
		{Name: "dynamo-l2-feed-tls", Secret: &corev1.SecretVolumeSource{SecretName: "llama-l2-feed-tls",
			Items: []corev1.KeyToPath{{Key: "tls.crt", Path: "tls.crt"}, {Key: "tls.key", Path: "tls.key"}}}},
	}, pod.Volumes)

	t.Log("Disabled affinity keeps soft mode, sets no TTL and drops an owner TTL")
	disabled := &FrontendWiring{DGDName: "llama", Namespace: "team-a"}
	plain := &corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Env: []corev1.EnvVar{{Name: "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", Value: "60"}}}}}
	require.NoError(t, disabled.Apply(component, plain, &plain.Containers[0]))
	require.Contains(t, plain.Containers[0].Env, corev1.EnvVar{Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "soft"})
	for _, env := range plain.Containers[0].Env {
		require.NotEqual(t, "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", env.Name)
	}

	t.Log("Without the feed certificate (Feed false) no feed environment, volume, mount or port is rendered: no Pod waits for a missing Secret")
	for _, env := range plain.Containers[0].Env {
		require.NotContains(t, env.Name, "DYN_L2_FEED_")
	}
	for _, volume := range plain.Volumes {
		require.NotEqual(t, "dynamo-l2-feed-tls", volume.Name)
	}
	require.Empty(t, plain.Containers[0].Ports)
}

// D-DEP-10 (SRD MDL-14): authored volumes are never replaced or shadowed.
func TestFrontendWiringRefusesCollisions(t *testing.T) {
	wiring := &FrontendWiring{DGDName: "llama", Namespace: "team-a", Feed: true, SessionAffinityEnabled: true, SessionAffinityTTLSeconds: 900}
	component := &v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "frontend"}
	for _, test := range []struct {
		name    string
		pod     *corev1.PodSpec
		wantErr string
	}{
		{name: "volume name", pod: &corev1.PodSpec{Volumes: []corev1.Volume{{Name: "dynamo-l2-pool"}}, Containers: []corev1.Container{{Name: "main"}}},
			wantErr: `component "frontend": volume "dynamo-l2-pool" is reserved for the L2 pool proxy`},
		{name: "feed port", pod: &corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Ports: []corev1.ContainerPort{{Name: "mine", ContainerPort: 4434, Protocol: corev1.ProtocolUDP}}}}},
			wantErr: `component "frontend": port "mine" (4434) collides with the L2 accounting feed port 4434/UDP`},
		{name: "mount path", pod: &corev1.PodSpec{Containers: []corev1.Container{{Name: "main", VolumeMounts: []corev1.VolumeMount{{Name: "mine", MountPath: "/etc/dynamo/l2/pool/"}}}}},
			wantErr: `component "frontend": volumeMount "mine" at "/etc/dynamo/l2/pool/" collides with the L2 pool proxy mount "/etc/dynamo/l2/pool"`},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Applying the wiring fails without changing the Pod")
			original := test.pod.DeepCopy()
			require.EqualError(t, wiring.Apply(component, test.pod, &test.pod.Containers[0]), test.wantErr)
			require.Equal(t, original, test.pod)
		})
	}
}

// D-DEP-08 (SRD MDL-13), D-DSC-02 (SRD DSC-02), D-SEC-02 (SRD SEC-L2-02): the platform
// ConfigMap carries exactly the configured settings, so an unset setting leaves
// its variable unset in the frontend.
func TestRenderPlatformConfigMap(t *testing.T) {
	dgd := poolGraph(nil)
	for _, test := range []struct {
		name     string
		platform *configv1alpha1.L2Configuration
		want     map[string]string
	}{
		{name: "discovery seed with CA and capacity",
			platform: &configv1alpha1.L2Configuration{DiscoverySeed: "https://seed.l2:443", TLS: configv1alpha1.L2TLSConfiguration{CABundle: "PEM"}, DefaultInputTPSCapacity: new(2500.5),
				Feed: configv1alpha1.L2FeedConfiguration{CABundle: "FEEDPEM"}},
			want: map[string]string{"DYN_L2_DISCOVERY_SEED": "https://seed.l2:443", "ca.crt": "PEM", "DYN_L2_TLS_CA_PATH": "/etc/dynamo/l2/platform/ca.crt", "DYN_L2_INPUT_TPS_CAPACITY": "2500.5", "DYN_L2_FEED_LISTEN": "4434",
				"L2_RELAY_SEED": "https://seed.l2:443", "L2_RELAY_STARGATE_CA": "/etc/dynamo/l2-platform/ca.crt", "feed-ca.crt": "FEEDPEM", "L2_RELAY_FEED_CA": "/etc/dynamo/l2-platform/feed-ca.crt"}},
		{name: "production check and an IPv6 feed bind",
			platform: &configv1alpha1.L2Configuration{DiscoverySeed: "https://seed.l2:443", TLS: configv1alpha1.L2TLSConfiguration{CABundle: "PEM"},
				ProductionConfigCheck: true, Feed: configv1alpha1.L2FeedConfiguration{CABundle: "FEEDPEM", Listen: "[::]:4434"}},
			want: map[string]string{"DYN_L2_DISCOVERY_SEED": "https://seed.l2:443", "ca.crt": "PEM", "DYN_L2_TLS_CA_PATH": "/etc/dynamo/l2/platform/ca.crt",
				"L2_RELAY_SEED": "https://seed.l2:443", "L2_RELAY_STARGATE_CA": "/etc/dynamo/l2-platform/ca.crt", "feed-ca.crt": "FEEDPEM", "L2_RELAY_FEED_CA": "/etc/dynamo/l2-platform/feed-ca.crt",
				"DYN_L2_FEED_LISTEN": "[::]:4434", "DYN_L2_PRODUCTION_CONFIG_CHECK": "true", "L2_RELAY_PRODUCTION_CONFIG_CHECK": "true"}},
		{name: "single replica seed, insecure, server name",
			platform: &configv1alpha1.L2Configuration{Seed: "10.0.0.1:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true, ServerName: "stargate-0"},
				Feed: configv1alpha1.L2FeedConfiguration{Insecure: true}},
			want: map[string]string{"DYN_L2_SEED": "10.0.0.1:4433", "DYN_L2_TLS_INSECURE": "true", "DYN_L2_TLS_SERVER_NAME": "stargate-0",
				"L2_RELAY_STARGATE": "10.0.0.1:4433", "L2_RELAY_STARGATE_INSECURE": "true", "L2_RELAY_STARGATE_SERVER_NAME": "stargate-0", "L2_RELAY_FEED_INSECURE": "true", "DYN_L2_FEED_LISTEN": "4434"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Render the platform ConfigMap with the operator's managed-by label")
			configMap := RenderPlatformConfigMap(dgd, test.platform)
			require.Equal(t, "llama-l2-platform", configMap.Name)
			require.Equal(t, "team-a", configMap.Namespace)
			require.Equal(t, "dynamo-operator", configMap.Labels["app.kubernetes.io/managed-by"])
			require.Equal(t, test.want, configMap.Data)
		})
	}
}

// D-DEP-10 (SRD PSA-08): the pool identity carries the pull secrets of the
// ServiceAccount the frontend would otherwise run as.
func TestRenderServiceAccountPullSecrets(t *testing.T) {
	dgd := poolGraph(nil)
	pullSecrets := []corev1.LocalObjectReference{{Name: "registry"}}

	t.Log("Render the pool ServiceAccount with and without pull secrets")
	serviceAccount := RenderServiceAccount(dgd, pullSecrets)
	require.Equal(t, "llama-l2", serviceAccount.Name)
	require.Equal(t, pullSecrets, serviceAccount.ImagePullSecrets)
	require.Equal(t, "dynamo-operator", serviceAccount.Labels["app.kubernetes.io/managed-by"])
	require.Nil(t, RenderServiceAccount(dgd, nil).ImagePullSecrets)

	t.Log("The input is not aliased")
	serviceAccount.ImagePullSecrets[0].Name = "changed"
	require.Equal(t, "registry", pullSecrets[0].Name)
}

// D-PXY-15 (SRD PXY-07): without the feed environment the feed port is not added.
func TestEnsureFeedPortNeedsTheFeed(t *testing.T) {
	t.Log("A container without DYN_L2_FEED_CERT_PATH keeps its ports")
	container := corev1.Container{Ports: []corev1.ContainerPort{{Name: "http", ContainerPort: 8000}}}
	EnsureFeedPort(&container)
	require.Equal(t, []corev1.ContainerPort{{Name: "http", ContainerPort: 8000}}, container.Ports)
}
