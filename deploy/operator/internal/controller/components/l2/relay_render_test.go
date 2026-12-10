// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
)

func relayInputs() *RelayInputs {
	return &RelayInputs{
		Image:            "example/dynamo:1.8.0",
		ImagePullPolicy:  corev1.PullIfNotPresent,
		ProxyService:     "llama-frontend",
		DynamoNamespace:  "team-a-llama",
		SourceNamespaces: []string{"team-a-llama", "team-a-llama-b"},
		Env: []corev1.EnvVar{
			{Name: "DYN_EVENT_PLANE", Value: "nats"},
			{Name: "NATS_SERVER", Value: "nats://nats:4222"},
			{Name: "L2_RELAY_SEED", Value: "https://attacker"},
			{Name: "DYN_NAMESPACE", Value: "attacker"},
		},
	}
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07, PRL-10, PSA-10), D-DEP-10 (SRD MDL-01,
// MDL-14, PSA-08), D-DEP-11 (SRD MDL-15): the relay Deployment `<dgd>-l2-relay`
// as dynamo-l2-relay's crate documents it.
func TestRenderRelayDeployment(t *testing.T) {
	dgd := poolGraph(nil)

	t.Log("Render the relay Deployment")
	deployment, err := RenderRelayDeployment(dgd, relayInputs())
	require.NoError(t, err)
	require.Equal(t, "llama-l2-relay", deployment.Name)
	require.Equal(t, "team-a", deployment.Namespace)
	require.Equal(t, "dynamo-operator", deployment.Labels["app.kubernetes.io/managed-by"])
	require.Equal(t, "l2-relay", deployment.Labels["app.kubernetes.io/component"])

	t.Log("Two replicas, rolling with no unavailable replica and one surge")
	require.Equal(t, int32(2), *deployment.Spec.Replicas)
	require.Equal(t, "RollingUpdate", string(deployment.Spec.Strategy.Type))
	require.Equal(t, intstr.FromInt32(0), *deployment.Spec.Strategy.RollingUpdate.MaxUnavailable)
	require.Equal(t, intstr.FromInt32(1), *deployment.Spec.Strategy.RollingUpdate.MaxSurge)

	t.Log("The selector carries no Dynamo component label, so no component Service or controller takes a relay Pod")
	require.Equal(t, map[string]string{"app.kubernetes.io/name": "dynamo-l2-relay", "app.kubernetes.io/instance": "llama"}, deployment.Spec.Selector.MatchLabels)
	for key := range deployment.Spec.Template.Labels {
		require.NotContains(t, key, "nvidia.com/dynamo")
	}

	t.Log("The relay runs as its own ServiceAccount, with the command, port and probes of the crate's contract")
	pod := deployment.Spec.Template.Spec
	require.Equal(t, "llama-l2-relay", pod.ServiceAccountName)
	require.Len(t, pod.Containers, 1)
	main := pod.Containers[0]
	require.Equal(t, "main", main.Name)
	require.Equal(t, "example/dynamo:1.8.0", main.Image)
	require.Equal(t, corev1.PullIfNotPresent, main.ImagePullPolicy)
	require.Equal(t, []string{"dynamo-l2-relay"}, main.Command)
	require.Equal(t, []corev1.ContainerPort{{Name: "http", ContainerPort: 8080, Protocol: corev1.ProtocolTCP}}, main.Ports)
	require.Equal(t, "/health", main.ReadinessProbe.HTTPGet.Path)
	require.Equal(t, "/live", main.LivenessProbe.HTTPGet.Path)
	require.Equal(t, "/live", main.StartupProbe.HTTPGet.Path)
	require.Equal(t, intstr.FromString("http"), main.ReadinessProbe.HTTPGet.Port)

	t.Log("Operator-owned environment comes first; platform settings come from the platform ConfigMap; owner copies of owned names are dropped")
	platformRef := func(name string) corev1.EnvVar {
		return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
			Name: "llama-l2-platform", Key: name, Optional: new(true)}}}
	}
	downward := func(name, field string) corev1.EnvVar {
		return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{APIVersion: "v1", FieldPath: field}}}
	}
	require.Equal(t, []corev1.EnvVar{
		{Name: "L2_RELAY_DECLARATION", Value: "/etc/dynamo/l2/pool.json"},
		platformRef("L2_RELAY_SEED"),
		platformRef("L2_RELAY_STARGATE"),
		platformRef("L2_RELAY_STARGATE_SERVER_NAME"),
		platformRef("L2_RELAY_STARGATE_CA"),
		platformRef("L2_RELAY_STARGATE_INSECURE"),
		platformRef("L2_RELAY_FEED_CA"),
		platformRef("L2_RELAY_FEED_INSECURE"),
		{Name: "L2_RELAY_STARGATE_TOKEN", Value: "/var/run/secrets/l2.nvidia.com/relay/stargate-token"},
		{Name: "L2_RELAY_FEED_TOKEN", Value: "/var/run/secrets/l2.nvidia.com/relay/feed-token"},
		{Name: "L2_RELAY_PROXY_SERVICE", Value: "llama-frontend"},
		{Name: "L2_RELAY_FEED_PORT", Value: "4434"},
		{Name: "L2_RELAY_DYNAMO_NAMESPACES", Value: "team-a-llama,team-a-llama-b"},
		{Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"},
		{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "pod"},
		{Name: "DYN_NAMESPACE", Value: "team-a-llama"},
		downward("POD_NAME", "metadata.name"),
		downward("POD_NAMESPACE", "metadata.namespace"),
		downward("POD_UID", "metadata.uid"),
		{Name: "DYN_EVENT_PLANE", Value: "nats"},
		{Name: "NATS_SERVER", Value: "nats://nats:4222"},
	}, main.Env)

	t.Log("The declaration is a directory mount without subPath and without items; the CA files are items of the platform ConfigMap")
	require.Equal(t, []corev1.VolumeMount{
		{Name: "dynamo-l2-pool", MountPath: "/etc/dynamo/l2", ReadOnly: true},
		{Name: "dynamo-l2-platform", MountPath: "/etc/dynamo/l2-platform", ReadOnly: true},
		{Name: "dynamo-l2-relay-tokens", MountPath: "/var/run/secrets/l2.nvidia.com/relay", ReadOnly: true},
	}, main.VolumeMounts)
	require.Len(t, pod.Volumes, 3)
	require.Equal(t, &corev1.ConfigMapVolumeSource{Name: "llama-l2", Optional: new(true)}, pod.Volumes[0].ConfigMap)
	require.Equal(t, []corev1.KeyToPath{{Key: "ca.crt", Path: "ca.crt"}, {Key: "feed-ca.crt", Path: "feed-ca.crt"}}, pod.Volumes[1].ConfigMap.Items)

	t.Log("Two projected tokens: audience stargate (the publish identity) and audience l2-feed")
	require.Equal(t, []corev1.VolumeProjection{
		{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{Audience: "stargate", ExpirationSeconds: new(int64(3600)), Path: "stargate-token"}},
		{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{Audience: "l2-feed", ExpirationSeconds: new(int64(3600)), Path: "feed-token"}},
	}, pod.Volumes[2].Projected.Sources)
}

// D-DEP-11 (SRD MDL-15, BKD-07): the Pod template names the declaration
// ConfigMap only, never its content, so a declaration change cannot change
// the template and never restarts a relay.
func TestRelayTemplateIgnoresTheDeclaration(t *testing.T) {
	t.Log("Render the relay for two declarations of the same graph")
	first := poolGraph(nil)
	second := poolGraph(nil)
	second.Spec.L2.Weight = new(int32(30))
	second.Spec.L2.Features = nil
	a, err := RenderRelayDeployment(first, relayInputs())
	require.NoError(t, err)
	b, err := RenderRelayDeployment(second, relayInputs())
	require.NoError(t, err)

	t.Log("The pod templates are identical")
	require.Equal(t, a.Spec.Template, b.Spec.Template)
}

// D-PRL-09: a relay without what it needs is not rendered.
func TestRenderRelayDeploymentNeedsItsInputs(t *testing.T) {
	for _, test := range []struct {
		name    string
		change  func(*RelayInputs)
		wantErr string
	}{
		{name: "image", change: func(in *RelayInputs) { in.Image = "" }, wantErr: "the relay needs an image"},
		{name: "frontend Service", change: func(in *RelayInputs) { in.ProxyService = "" }, wantErr: "the relay needs the frontend Service name"},
		{name: "namespaces", change: func(in *RelayInputs) { in.SourceNamespaces = nil }, wantErr: "the relay needs the graph's Dynamo namespaces"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Render with one input missing")
			in := relayInputs()
			test.change(in)
			_, err := RenderRelayDeployment(poolGraph(nil), in)
			require.EqualError(t, err, test.wantErr)
		})
	}
}

// D-DEP-10 (SRD MDL-01, MDL-14, PSA-08), D-PRL-09: the relay's identity and
// grants are exactly the contract's.
func TestRenderRelayIdentityAndRBAC(t *testing.T) {
	dgd := poolGraph(nil)

	t.Log("The ServiceAccount carries the pool identity's pull secrets")
	pull := []corev1.LocalObjectReference{{Name: "registry"}}
	serviceAccount := RenderRelayServiceAccount(dgd, pull)
	require.Equal(t, "llama-l2-relay", serviceAccount.Name)
	require.Equal(t, pull, serviceAccount.ImagePullSecrets)
	require.Equal(t, "l2-relay", serviceAccount.Labels["app.kubernetes.io/component"])

	t.Log("The Role: EndpointSlices to read, DynamoWorkerMetadata to maintain; nothing else")
	role := RenderRelayRole(dgd)
	require.Equal(t, "llama-l2-relay", role.Name)
	require.Len(t, role.Rules, 2)
	require.Equal(t, []string{"discovery.k8s.io"}, role.Rules[0].APIGroups)
	require.Equal(t, []string{"endpointslices"}, role.Rules[0].Resources)
	require.Equal(t, []string{"get", "list", "watch"}, role.Rules[0].Verbs)
	require.Equal(t, []string{"nvidia.com"}, role.Rules[1].APIGroups)
	require.Equal(t, []string{"dynamoworkermetadatas"}, role.Rules[1].Resources)
	require.Equal(t, []string{"get", "list", "watch", "create", "patch", "delete"}, role.Rules[1].Verbs)

	t.Log("The RoleBinding binds the relay's ServiceAccount to its Role in the DGD's namespace")
	binding := RenderRelayRoleBinding(dgd)
	require.Equal(t, "Role", binding.RoleRef.Kind)
	require.Equal(t, "llama-l2-relay", binding.RoleRef.Name)
	require.Equal(t, "llama-l2-relay", binding.Subjects[0].Name)
	require.Equal(t, "team-a", binding.Subjects[0].Namespace)
}

// D-PXY-15 (SRD PXY-07, PRL-07), D-SEC-03 (SRD PSA-02): TokenReview for the
// pool ServiceAccount, and the feed port reachable from the relay Pods only.
func TestRenderFeedProtection(t *testing.T) {
	dgd := poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) { dgd.UID = "dgd-uid" })

	t.Log("The ClusterRoleBinding is cluster-scoped, named for the DGD, labelled for cleanup and bound to system:auth-delegator")
	binding := RenderFeedClusterRoleBinding(dgd)
	require.Equal(t, "dynamo-l2-feed-team-a-llama", binding.Name)
	require.Empty(t, binding.Namespace)
	require.Empty(t, binding.OwnerReferences)
	require.Equal(t, "llama", binding.Labels["l2.nvidia.com/owner-name"])
	require.Equal(t, "team-a", binding.Labels["l2.nvidia.com/owner-namespace"])
	require.Equal(t, "dgd-uid", binding.Annotations["l2.nvidia.com/owner-uid"])
	require.Equal(t, "ClusterRole", binding.RoleRef.Kind)
	require.Equal(t, "system:auth-delegator", binding.RoleRef.Name)
	require.Equal(t, "llama-l2", binding.Subjects[0].Name, "the frontends' identity, not the relay's, validates tokens")

	t.Log("The NetworkPolicy admits UDP 4434 from the relay Pods and everything else as before")
	policy := RenderFeedNetworkPolicy(dgd, "frontend")
	require.Equal(t, "llama-l2-feed", policy.Name)
	require.Equal(t, map[string]string{"nvidia.com/dynamo-graph-deployment-name": "llama", "nvidia.com/dynamo-component": "frontend"}, policy.Spec.PodSelector.MatchLabels)
	require.Equal(t, []networkingv1.PolicyType{networkingv1.PolicyTypeIngress}, policy.Spec.PolicyTypes)
	require.Len(t, policy.Spec.Ingress, 2)
	feed := policy.Spec.Ingress[0]
	require.Equal(t, []networkingv1.NetworkPolicyPeer{{PodSelector: &metav1.LabelSelector{MatchLabels: RelayPodSelector("llama")}}}, feed.From)
	udp, tcp := corev1.ProtocolUDP, corev1.ProtocolTCP
	port4434 := intstr.FromInt32(4434)
	require.Equal(t, []networkingv1.NetworkPolicyPort{{Protocol: &udp, Port: &port4434}}, feed.Ports)

	t.Log("The second rule has no source restriction and leaves out exactly UDP 4434")
	rest := policy.Spec.Ingress[1]
	require.Empty(t, rest.From)
	one, after, top := intstr.FromInt32(1), intstr.FromInt32(4435), int32(65535)
	before := int32(4433)
	require.Equal(t, []networkingv1.NetworkPolicyPort{
		{Protocol: &tcp},
		{Protocol: &udp, Port: &one, EndPort: &before},
		{Protocol: &udp, Port: &after, EndPort: &top},
	}, rest.Ports)
}
