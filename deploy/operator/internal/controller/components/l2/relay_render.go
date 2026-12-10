// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"maps"
	"path"
	"strconv"
	"strings"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
)

// This file renders the pool's separate relay (SDD 3.6, D-PRL-09; SDD 5,
// D-DEP-10) and the frontend's side of the accounting feed (D-PXY-15). The
// binary, its variables, ports, mounts and RBAC are specified by the relay
// crate (`lib/global/l2-relay/src/lib.rs`, "Deployment: what the Dynamo
// operator renders"); every name below is that contract's. Like
// resources_render.go, the functions are pure: they take resolved inputs and
// return objects, and never read the cluster.

const (
	// RelayCommand is the relay binary every relay container runs. It must be
	// built into the relay image (`cargo build --release -p dynamo-l2-relay`).
	RelayCommand = "dynamo-l2-relay"
	// RelayReplicas is the number of relay replicas: active-active, no leader
	// election, so a rollout or a node loss leaves one replica serving.
	RelayReplicas int32 = 2
	// RelayHTTPPort is the relay's only listener: `/health` (readiness, sticky
	// once the relay read a declaration and is a member of a Stargate
	// replica), `/live` and `/metrics` (`l2_relay_*`).
	RelayHTTPPort = 8080
	// FeedPort is the port (UDP, QUIC) on which each frontend serves its
	// accounting feed to the relay (D-PXY-15). The relay dials it on every
	// frontend Pod of the frontend Service's EndpointSlices.
	FeedPort = 4434

	// RelayNameLabelValue is the `app.kubernetes.io/name` of every relay Pod.
	RelayNameLabelValue = "dynamo-l2-relay"
	// RelayComponentLabelValue is the `app.kubernetes.io/component` value of
	// the relay's objects; the DGD controller watches them with the pool's.
	RelayComponentLabelValue = "l2-relay"

	// FeedCAFileKey is the platform ConfigMap key (and file name) of the feed CA
	// bundle; CAFileKey is Stargate's.
	FeedCAFileKey = "feed-ca.crt"

	relayPortName            = "http"
	relayDeclarationVolume   = "dynamo-l2-pool"
	relayDeclarationMount    = "/etc/dynamo/l2"
	relayPlatformVolume      = "dynamo-l2-platform"
	relayPlatformMount       = "/etc/dynamo/l2-platform"
	relayTokenVolume         = "dynamo-l2-relay-tokens"
	relayTokenMount          = "/var/run/secrets/l2.nvidia.com/relay"
	relayStargateTokenFile   = "stargate-token"
	relayFeedTokenFile       = "feed-token"
	feedCertVolume           = "dynamo-l2-feed-tls"
	feedCertMount            = "/etc/dynamo/l2-feed"
	feedCertFile             = "tls.crt"
	feedKeyFile              = "tls.key"
	feedPortName             = "l2-feed"
	relayTerminationGraceSec = int64(30)

	// FeedTokenAudience is the audience of the relay's feed token, which the
	// frontend validates with the TokenReview API (D-PXY-15, D-SEC-03).
	FeedTokenAudience = "l2-feed"

	// authDelegatorClusterRole is the ClusterRole that grants TokenReview and
	// SubjectAccessReview.
	authDelegatorClusterRole = "system:auth-delegator"

	// Labels on objects that cannot carry an owner reference (the feed's
	// ClusterRoleBinding): which DGD they belong to.
	LabelOwnerName      = "l2.nvidia.com/owner-name"
	LabelOwnerNamespace = "l2.nvidia.com/owner-namespace"
	// AnnotationOwnerUID is the UID of that DGD, so a binding left by an
	// earlier DGD of the same name is replaced, never adopted silently.
	AnnotationOwnerUID = "l2.nvidia.com/owner-uid"
)

// Relay environment variables (lib/global/l2-relay/src/config.rs). The platform
// settings are read through `configMapKeyRef` entries on the platform
// ConfigMap, keyed by these names, so the relay's Pod template depends on the
// DGD alone, as the frontend's does.
const (
	EnvRelayDeclaration     = "L2_RELAY_DECLARATION"
	EnvRelaySeed            = "L2_RELAY_SEED"
	EnvRelayStargate        = "L2_RELAY_STARGATE"
	EnvRelayStargateName    = "L2_RELAY_STARGATE_SERVER_NAME"
	EnvRelayStargateCA      = "L2_RELAY_STARGATE_CA"
	EnvRelayStargateInsec   = "L2_RELAY_STARGATE_INSECURE"
	EnvRelayStargateToken   = "L2_RELAY_STARGATE_TOKEN"
	EnvRelayFeedToken       = "L2_RELAY_FEED_TOKEN"
	EnvRelayFeedCA          = "L2_RELAY_FEED_CA"
	EnvRelayFeedInsecure    = "L2_RELAY_FEED_INSECURE"
	EnvRelayProductionCheck = "L2_RELAY_PRODUCTION_CONFIG_CHECK"
	EnvRelayProxyService    = "L2_RELAY_PROXY_SERVICE"
	EnvRelayFeedPort        = "L2_RELAY_FEED_PORT"
	EnvRelayDynamoNamesp    = "L2_RELAY_DYNAMO_NAMESPACES"
	EnvDynamoNamespace      = "DYN_NAMESPACE"
	EnvDiscoveryBackend     = "DYN_DISCOVERY_BACKEND"
	EnvKubeDiscoveryMode    = "DYN_KUBE_DISCOVERY_MODE"
	envPodName              = "POD_NAME"
	envPodNamespace         = "POD_NAMESPACE"
	envPodUID               = "POD_UID"
	relayEnvOwnedPrefix     = "L2_RELAY_"
	relayDiscoveryBackend   = "kubernetes"
	relayKubeDiscoveryMode  = "pod"
)

// Frontend feed environment (lib/frontend/llm/src/l2/config.rs).
const (
	EnvFeedListen       = "DYN_L2_FEED_LISTEN"
	EnvFeedCertPath     = "DYN_L2_FEED_CERT_PATH"
	EnvFeedKeyPath      = "DYN_L2_FEED_KEY_PATH"
	EnvFeedRelayAccount = "DYN_L2_FEED_RELAY_ACCOUNT"
)

// RelayName is the relay Deployment, ServiceAccount, Role and RoleBinding of a
// DGD: `<dgd>-l2-relay`. The ServiceAccount is the identity the issuer
// registry maps to the pool (`publishes_for: <dgd>-l2`) with the publish right
// only.
func RelayName(dgdName string) string {
	return dgdName + "-l2-relay"
}

// FeedCertificateSecretName is the Secret `<dgd>-l2-feed-tls` that holds the
// frontend's accounting-feed certificate (`tls.crt`, `tls.key`), a prerequisite
// the platform or cert-manager provides. The operator never creates it.
func FeedCertificateSecretName(dgdName string) string {
	return dgdName + FeedCertificateSecretSuffix
}

// FeedCertificateSecretSuffix ends the name of every feed certificate Secret.
const FeedCertificateSecretSuffix = "-l2-feed-tls"

// FeedNetworkPolicyName is the NetworkPolicy `<dgd>-l2-feed` that limits the
// feed port to the relay Pods.
func FeedNetworkPolicyName(dgdName string) string {
	return dgdName + "-l2-feed"
}

// FeedClusterRoleBindingName is the ClusterRoleBinding that grants the pool
// ServiceAccount TokenReview: `dynamo-l2-feed-<hash>`, the hash being of
// `<namespace>/<dgd>` (a join of the two names is ambiguous across
// namespaces). It is cluster-scoped, so it carries no owner reference; the L2 finalizer flow
// deletes it (D-DEP-13).
func FeedClusterRoleBindingName(namespace, dgdName string) string {
	sum := sha256.Sum256([]byte(namespace + "/" + dgdName))
	return "dynamo-l2-feed-" + hex.EncodeToString(sum[:8])
}

// RelayAccount is the relay's identity as the frontend's feed checks it:
// `<namespace>/<dgd>-l2-relay` (DYN_L2_FEED_RELAY_ACCOUNT).
func RelayAccount(namespace, dgdName string) string {
	return namespace + "/" + RelayName(dgdName)
}

// RelayPodSelector is the label selector of a DGD's relay Pods: the
// Deployment's selector, the NetworkPolicy's source and what the Observer
// lists. It deliberately omits the Dynamo component labels, so no component
// Service, selector or controller takes a relay Pod for a graph component.
func RelayPodSelector(dgdName string) map[string]string {
	return map[string]string{
		"app.kubernetes.io/name":     RelayNameLabelValue,
		"app.kubernetes.io/instance": dgdName,
	}
}

// relayMeta returns the metadata of a relay object named name: the pool's
// labels with the relay component. The owner reference is added by the writer.
func relayMeta(dgd *v1beta1.DynamoGraphDeployment, name string) metav1.ObjectMeta {
	meta := objectMeta(dgd, name)
	meta.Labels["app.kubernetes.io/component"] = RelayComponentLabelValue
	return meta
}

// RelayInputs are the resolved, cluster-dependent inputs of the relay's
// rendering (the controller resolves them, so the renderers read nothing).
type RelayInputs struct {
	// Image is the relay image; never empty.
	Image string
	// ImagePullPolicy is the relay container's pull policy; empty leaves the
	// default.
	ImagePullPolicy corev1.PullPolicy
	// ProxyService is the frontend Service whose EndpointSlices are the
	// relay's proxy roster, and whose DNS name (`<service>.<namespace>.svc`)
	// the feed certificate carries.
	ProxyService string
	// DynamoNamespace is the DGD's base Dynamo namespace (DYN_NAMESPACE).
	DynamoNamespace string
	// SourceNamespaces are the graph's component namespaces, sorted, computed
	// like Pool Relay's `sourceNamespaces`; never empty.
	SourceNamespaces []string
	// Env is the graph's event-plane environment, copied from its workers
	// (DYN_EVENT_PLANE and friends, NATS_SERVER), so the relay reads the
	// workers' `kv_metrics` the way the workers publish them. Operator-owned
	// names are dropped.
	Env []corev1.EnvVar
}

// D-DEP-10 (SRD MDL-01, MDL-14, PSA-08): the relay's identity, its own, with
// only the publish right at Stargate.
//
// RenderRelayServiceAccount renders the relay ServiceAccount `<dgd>-l2-relay`
// with the pull secrets of the pool ServiceAccount, so a private relay image
// still pulls. dgd must not be nil; imagePullSecrets is not mutated.
func RenderRelayServiceAccount(dgd *v1beta1.DynamoGraphDeployment, imagePullSecrets []corev1.LocalObjectReference) *corev1.ServiceAccount {
	serviceAccount := &corev1.ServiceAccount{ObjectMeta: relayMeta(dgd, RelayName(dgd.Name))}
	if len(imagePullSecrets) > 0 {
		serviceAccount.ImagePullSecrets = append([]corev1.LocalObjectReference(nil), imagePullSecrets...)
	}
	return serviceAccount
}

// D-DEP-10 (SRD MDL-14), D-PRL-09 (SRD PRL-01): exactly the reads the relay
// makes in the graph's namespace: the frontend Service's roster, and the
// runtime's Kubernetes discovery.
//
// RenderRelayRole renders the Role `<dgd>-l2-relay`: get, list and watch on
// EndpointSlices; get, list, watch, create, patch and delete on
// DynamoWorkerMetadata. dgd must not be nil.
func RenderRelayRole(dgd *v1beta1.DynamoGraphDeployment) *rbacv1.Role {
	return &rbacv1.Role{
		ObjectMeta: relayMeta(dgd, RelayName(dgd.Name)),
		Rules: []rbacv1.PolicyRule{
			{APIGroups: []string{"discovery.k8s.io"}, Resources: []string{"endpointslices"}, Verbs: []string{"get", "list", "watch"}},
			{APIGroups: []string{"nvidia.com"}, Resources: []string{"dynamoworkermetadatas"}, Verbs: []string{"get", "list", "watch", "create", "patch", "delete"}},
		},
	}
}

// RenderRelayRoleBinding renders the RoleBinding of the relay ServiceAccount
// to its Role. dgd must not be nil.
func RenderRelayRoleBinding(dgd *v1beta1.DynamoGraphDeployment) *rbacv1.RoleBinding {
	return &rbacv1.RoleBinding{
		ObjectMeta: relayMeta(dgd, RelayName(dgd.Name)),
		Subjects: []rbacv1.Subject{{
			Kind:      rbacv1.ServiceAccountKind,
			Name:      RelayName(dgd.Name),
			Namespace: dgd.Namespace,
		}},
		RoleRef: rbacv1.RoleRef{APIGroup: rbacv1.GroupName, Kind: "Role", Name: RelayName(dgd.Name)},
	}
}

// platformRef is an optional configMapKeyRef to the platform ConfigMap of dgd,
// keyed by the variable's name; an absent key leaves the variable unset.
func platformRef(dgdName, name string) corev1.EnvVar {
	return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
		Name:     PlatformConfigMapName(dgdName),
		Key:      name,
		Optional: new(true),
	}}}
}

func downwardRef(name, fieldPath string) corev1.EnvVar {
	return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{APIVersion: "v1", FieldPath: fieldPath}}}
}

// relayEnvironment is the relay's operator-owned environment, in order,
// followed by the graph's event-plane environment.
func relayEnvironment(dgd *v1beta1.DynamoGraphDeployment, in *RelayInputs) []corev1.EnvVar {
	env := []corev1.EnvVar{
		{Name: EnvRelayDeclaration, Value: path.Join(relayDeclarationMount, DeclarationFileKey)},
		// Platform settings: what Stargate is, how to trust it, how to trust the feed.
		platformRef(dgd.Name, EnvRelaySeed),
		platformRef(dgd.Name, EnvRelayStargate),
		platformRef(dgd.Name, EnvRelayStargateName),
		platformRef(dgd.Name, EnvRelayStargateCA),
		platformRef(dgd.Name, EnvRelayStargateInsec),
		platformRef(dgd.Name, EnvRelayFeedCA),
		platformRef(dgd.Name, EnvRelayFeedInsecure),
		platformRef(dgd.Name, EnvRelayProductionCheck),
		{Name: EnvRelayStargateToken, Value: path.Join(relayTokenMount, relayStargateTokenFile)},
		{Name: EnvRelayFeedToken, Value: path.Join(relayTokenMount, relayFeedTokenFile)},
		{Name: EnvRelayProxyService, Value: in.ProxyService},
		{Name: EnvRelayFeedPort, Value: strconv.Itoa(FeedPort)},
		{Name: EnvRelayDynamoNamesp, Value: strings.Join(in.SourceNamespaces, ",")},
		{Name: EnvDiscoveryBackend, Value: relayDiscoveryBackend},
		{Name: EnvKubeDiscoveryMode, Value: relayKubeDiscoveryMode},
		{Name: EnvDynamoNamespace, Value: in.DynamoNamespace},
		downwardRef(envPodName, "metadata.name"),
		downwardRef(envPodNamespace, "metadata.namespace"),
		downwardRef(envPodUID, "metadata.uid"),
	}
	owned := make(map[string]bool, len(env))
	for _, binding := range env {
		owned[binding.Name] = true
	}
	for _, binding := range in.Env {
		if !owned[binding.Name] && !strings.HasPrefix(binding.Name, relayEnvOwnedPrefix) {
			env = append(env, binding)
		}
	}
	return env
}

// D-PRL-09 (SRD PRL-01, PRL-03, PRL-07, PRL-10, PSA-10), D-DEP-10 (SRD MDL-01,
// MDL-14, PSA-08), D-DEP-11 (SRD MDL-15): one relay Deployment per pool, two
// replicas, active-active.
//
// RenderRelayDeployment renders the Deployment `<dgd>-l2-relay`: RelayReplicas
// replicas, RollingUpdate with maxUnavailable 0 and maxSurge 1, the command
// RelayCommand, the environment above, port RelayHTTPPort and probes on it
// (readiness `/health`, liveness `/live`), the declaration ConfigMap as a
// directory without subPath (the Pod template names the ConfigMap only, so a
// declaration change never restarts a relay), the platform ConfigMap's CA files,
// and two projected ServiceAccount tokens: audience `stargate` and audience
// `l2-feed`. The relay runs as its own ServiceAccount and keeps the default
// API token, which its Kubernetes discovery and roster use. dgd and in must not
// be nil; in.Image, in.ProxyService and in.SourceNamespaces must be set.
func RenderRelayDeployment(dgd *v1beta1.DynamoGraphDeployment, in *RelayInputs) (*appsv1.Deployment, error) {
	switch {
	case in.Image == "":
		return nil, fmt.Errorf("the relay needs an image")
	case in.ProxyService == "":
		return nil, fmt.Errorf("the relay needs the frontend Service name")
	case len(in.SourceNamespaces) == 0:
		return nil, fmt.Errorf("the relay needs the graph's Dynamo namespaces")
	}
	selector := RelayPodSelector(dgd.Name)
	podLabels := map[string]string{"app.kubernetes.io/managed-by": ManagedByLabelValue, "app.kubernetes.io/component": RelayComponentLabelValue}
	maps.Copy(podLabels, selector)
	httpProbe := func(probePath string) corev1.ProbeHandler {
		return corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: probePath, Port: intstr.FromString(relayPortName)}}
	}
	container := corev1.Container{
		Name:            commonconsts.MainContainerName,
		Image:           in.Image,
		ImagePullPolicy: in.ImagePullPolicy,
		Command:         []string{RelayCommand},
		Env:             relayEnvironment(dgd, in),
		Ports:           []corev1.ContainerPort{{Name: relayPortName, ContainerPort: RelayHTTPPort, Protocol: corev1.ProtocolTCP}},
		// The startup probe holds liveness off while the relay reads its
		// declaration and discovery; readiness (`/health`) is separate: it
		// turns true once a Stargate replica counted the relay a member.
		StartupProbe:   &corev1.Probe{ProbeHandler: httpProbe("/live"), PeriodSeconds: 2, TimeoutSeconds: 2, FailureThreshold: 60},
		LivenessProbe:  &corev1.Probe{ProbeHandler: httpProbe("/live"), PeriodSeconds: 10, TimeoutSeconds: 2, FailureThreshold: 3},
		ReadinessProbe: &corev1.Probe{ProbeHandler: httpProbe("/health"), PeriodSeconds: 5, TimeoutSeconds: 2, FailureThreshold: 3},
		Resources: corev1.ResourceRequirements{
			Requests: corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("250m"), corev1.ResourceMemory: resource.MustParse("256Mi")},
			Limits:   corev1.ResourceList{corev1.ResourceMemory: resource.MustParse("1Gi")},
		},
		SecurityContext: &corev1.SecurityContext{
			AllowPrivilegeEscalation: new(false),
			Capabilities:             &corev1.Capabilities{Drop: []corev1.Capability{"ALL"}},
		},
		VolumeMounts: []corev1.VolumeMount{
			{Name: relayDeclarationVolume, MountPath: relayDeclarationMount, ReadOnly: true},
			{Name: relayPlatformVolume, MountPath: relayPlatformMount, ReadOnly: true},
			{Name: relayTokenVolume, MountPath: relayTokenMount, ReadOnly: true},
		},
	}
	podSpec := corev1.PodSpec{
		ServiceAccountName:            RelayName(dgd.Name),
		TerminationGracePeriodSeconds: new(relayTerminationGraceSec),
		Containers:                    []corev1.Container{container},
		// Spread the replicas over nodes when the cluster can; never block a small one.
		Affinity: &corev1.Affinity{PodAntiAffinity: &corev1.PodAntiAffinity{
			PreferredDuringSchedulingIgnoredDuringExecution: []corev1.WeightedPodAffinityTerm{{
				Weight: 100,
				PodAffinityTerm: corev1.PodAffinityTerm{
					LabelSelector: &metav1.LabelSelector{MatchLabels: selector},
					TopologyKey:   "kubernetes.io/hostname",
				},
			}},
		}},
		Volumes: []corev1.Volume{
			// D-DEP-11 (SRD MDL-15): a directory mount without subPath, and not an
			// `items` list, so the kubelet refreshes it and a removed key never keeps a Pod from starting.
			{Name: relayDeclarationVolume, ConfigMap: &corev1.ConfigMapVolumeSource{
				Name:     DeclarationConfigMapName(dgd.Name),
				Optional: new(true),
			}},
			{Name: relayPlatformVolume, ConfigMap: &corev1.ConfigMapVolumeSource{
				Name:     PlatformConfigMapName(dgd.Name),
				Items:    []corev1.KeyToPath{{Key: CAFileKey, Path: CAFileKey}, {Key: FeedCAFileKey, Path: FeedCAFileKey}},
				Optional: new(true),
			}},
			// D-SEC-03 (SRD PSA-02, PSA-06): short-lived projected tokens: the publish
			// identity for Stargate and, separately, the identity the frontends' feed checks.
			{Name: relayTokenVolume, Projected: &corev1.ProjectedVolumeSource{Sources: []corev1.VolumeProjection{
				{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{Audience: TokenAudience, ExpirationSeconds: new(TokenExpirationSeconds), Path: relayStargateTokenFile}},
				{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{Audience: FeedTokenAudience, ExpirationSeconds: new(TokenExpirationSeconds), Path: relayFeedTokenFile}},
			}}},
		},
	}
	return &appsv1.Deployment{
		ObjectMeta: relayMeta(dgd, RelayName(dgd.Name)),
		Spec: appsv1.DeploymentSpec{
			Replicas: new(RelayReplicas),
			Selector: &metav1.LabelSelector{MatchLabels: selector},
			Strategy: appsv1.DeploymentStrategy{
				Type: appsv1.RollingUpdateDeploymentStrategyType,
				RollingUpdate: &appsv1.RollingUpdateDeployment{
					MaxUnavailable: new(intstr.FromInt32(0)),
					MaxSurge:       new(intstr.FromInt32(1)),
				},
			},
			Template: corev1.PodTemplateSpec{ObjectMeta: metav1.ObjectMeta{Labels: podLabels}, Spec: podSpec},
		},
	}, nil
}

// D-PXY-15 (SRD PXY-07, PRL-07, PRL-10), D-SEC-03 (SRD PSA-02): the frontend
// validates the relay's feed token with the TokenReview API, which needs this
// grant.
//
// RenderFeedClusterRoleBinding renders the ClusterRoleBinding of the pool
// ServiceAccount `<dgd>-l2` to `system:auth-delegator`. It is cluster-scoped,
// so it has no owner reference: it carries the DGD's name and namespace as
// labels and its UID as an annotation, and the L2 finalizer flow deletes it.
// dgd must not be nil.
func RenderFeedClusterRoleBinding(dgd *v1beta1.DynamoGraphDeployment) *rbacv1.ClusterRoleBinding {
	return &rbacv1.ClusterRoleBinding{
		Name: FeedClusterRoleBindingName(dgd.Namespace, dgd.Name),
		Labels: map[string]string{
			"app.kubernetes.io/managed-by": ManagedByLabelValue,
			"app.kubernetes.io/component":  ComponentLabelValue,
			LabelOwnerName:                 dgd.Name,
			LabelOwnerNamespace:            dgd.Namespace,
		},
		Annotations: map[string]string{AnnotationOwnerUID: string(dgd.UID)},
		Subjects: []rbacv1.Subject{{
			Kind:      rbacv1.ServiceAccountKind,
			Name:      ServiceAccountName(dgd.Name),
			Namespace: dgd.Namespace,
		}},
		RoleRef: rbacv1.RoleRef{APIGroup: rbacv1.GroupName, Kind: "ClusterRole", Name: authDelegatorClusterRole},
	}
}

// D-PXY-15 (SRD PXY-07, PRL-07), D-SEC-03 (SRD PSA-02): defence in depth for
// the feed, which is protected first by TLS, the relay's token validated with
// TokenReview and the relay-account check.
//
// RenderFeedNetworkPolicy renders the NetworkPolicy `<dgd>-l2-feed` on the
// frontend Pods of frontendComponent: UDP 4434 from the relay Pods only. A
// policy that selects Pods isolates them for ingress, and an allow-only API
// cannot say "deny just this port", so the operator renders the policy only
// when the platform asks for it (l2.feed.networkPolicy) and never adds an allow
// for the frontends' other ingress: the platform must already allow it (HTTP,
// metrics), as in any namespace it isolates. dgd must not be nil.
func RenderFeedNetworkPolicy(dgd *v1beta1.DynamoGraphDeployment, frontendComponent string) *networkingv1.NetworkPolicy {
	udp := corev1.ProtocolUDP
	return &networkingv1.NetworkPolicy{
		ObjectMeta: relayMeta(dgd, FeedNetworkPolicyName(dgd.Name)),
		Spec: networkingv1.NetworkPolicySpec{
			PodSelector: metav1.LabelSelector{MatchLabels: map[string]string{
				commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
				commonconsts.KubeLabelDynamoComponent:           frontendComponent,
			}},
			PolicyTypes: []networkingv1.PolicyType{networkingv1.PolicyTypeIngress},
			Ingress: []networkingv1.NetworkPolicyIngressRule{{
				From:  []networkingv1.NetworkPolicyPeer{{PodSelector: &metav1.LabelSelector{MatchLabels: RelayPodSelector(dgd.Name)}}},
				Ports: []networkingv1.NetworkPolicyPort{{Protocol: &udp, Port: new(intstr.FromInt32(FeedPort))}},
			}},
		},
	}
}
