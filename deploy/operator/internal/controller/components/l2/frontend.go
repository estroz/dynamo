// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"fmt"
	"path"
	"strconv"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

// Finalizer is held on a DGD while its frontend carries L2 wiring. It is the
// durable marker of D-DEP-13: the operator adds it once the pool is declared
// and releases it only after the pool is withdrawn (or the bound expires), and
// every workload provider renders the wiring exactly while it is present.
const Finalizer = "l2.nvidia.com/pool"

// Environment variables the frontend reads (lib/frontend/llm/src/l2/config.rs,
// components/src/dynamo/frontend/frontend_args.py). DYN_L2_DISCOVERY_SEED is
// the environment's replica list; DYN_L2_SEED is a single replica, for tests
// and single-replica setups. Exactly one is set.
const (
	EnvDiscoverySeed    = "DYN_L2_DISCOVERY_SEED"
	EnvSeed             = "DYN_L2_SEED"
	EnvPoolConfig       = "DYN_L2_POOL_CONFIG"
	EnvTokenFile        = "DYN_L2_TOKEN_FILE"
	EnvReplicaID        = "DYN_L2_REPLICA_ID"
	EnvTLSCAPath        = "DYN_L2_TLS_CA_PATH"
	EnvTLSServerName    = "DYN_L2_TLS_SERVER_NAME"
	EnvTLSInsecure      = "DYN_L2_TLS_INSECURE"
	EnvInputTPSCapacity = "DYN_L2_INPUT_TPS_CAPACITY"
	// EnvProductionConfigCheck makes the frontend refuse development-only settings.
	EnvProductionConfigCheck = "DYN_L2_PRODUCTION_CONFIG_CHECK"

	// EnvEnableAnthropicAPI turns on the frontend's Anthropic Messages endpoint
	// (`/v1/messages`); FlagEnableAnthropicAPI is its flag (negatable with
	// FlagDisableAnthropicAPI). The operator sets it on every L2 frontend so the
	// pool serves both request formats (D-PXY-14, SRD PXY-16); admission refuses
	// owner copies, which would otherwise answer `/v1/messages` with a 404.
	EnvEnableAnthropicAPI   = "DYN_ENABLE_ANTHROPIC_API"
	FlagEnableAnthropicAPI  = "--enable-anthropic-api"
	FlagDisableAnthropicAPI = "--no-enable-anthropic-api"

	// EnvPrefix is the prefix of every operator-owned L2 variable; admission
	// refuses owner variables with it on an L2 frontend.
	EnvPrefix = "DYN_L2_"
	// ArgPrefix is the prefix of every frontend L2 flag; admission refuses
	// owner arguments with it on an L2 frontend.
	ArgPrefix = "--l2-"

	// The session affinity settings of the frontend's router
	// (components/src/dynamo/common/configuration/groups/router_args.py) that
	// the operator owns on an L2 frontend, as variables and as flags; admission
	// refuses owner copies on the frontend. The table size
	// (`--router-session-affinity-max-entries`) stays the owner's: an L2 pool
	// may need a larger table.
	EnvSessionAffinityMode  = "DYN_ROUTER_SESSION_AFFINITY_MODE"
	EnvSessionAffinityTTL   = "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS"
	FlagSessionAffinityMode = "--router-session-affinity-mode"
	FlagSessionAffinityTTL  = "--router-session-affinity-ttl-secs"
	sessionAffinitySoft     = "soft"
	// DefaultSessionAffinityTTLSeconds is the session affinity idle TTL when
	// spec.l2 sets none (D-PXY-08, Proposed 900 s).
	DefaultSessionAffinityTTLSeconds int32 = 900
)

// Volumes and paths of the wiring.
const (
	declarationVolumeName = "dynamo-l2-pool"
	declarationMountPath  = "/etc/dynamo/l2/pool"
	platformVolumeName    = "dynamo-l2-platform"
	platformMountPath     = "/etc/dynamo/l2/platform"
	tokenVolumeName       = "dynamo-l2-token"
	tokenMountPath        = "/var/run/secrets/l2.nvidia.com/serviceaccount"
	tokenFileName         = "token"

	// TokenAudience is the audience of the pool token Stargate verifies (D-SEC-03).
	TokenAudience = "stargate"
	// TokenExpirationSeconds is the pool token's lifetime; the kubelet
	// refreshes it at 80 percent and the frontend re-reads it per handshake.
	TokenExpirationSeconds int64 = 3600

	// CAFileKey is the platform ConfigMap key and file name of the CA bundle.
	CAFileKey = "ca.crt"
)

// ServiceAccountName is the pool identity `<dgd>-l2` (D-SEC-05): one per DGD,
// stable across Pod restarts.
func ServiceAccountName(dgdName string) string {
	return dgdName + "-l2"
}

// DeclarationConfigMapName is the declaration ConfigMap `<dgd>-l2`.
func DeclarationConfigMapName(dgdName string) string {
	return dgdName + "-l2"
}

// PlatformConfigMapName is the platform settings ConfigMap `<dgd>-l2-platform`.
func PlatformConfigMapName(dgdName string) string {
	return dgdName + "-l2-platform"
}

// FrontendWiring is the L2 wiring of a DGD's frontend: the pool proxy role
// (D-DEP-10). It depends only on the DGD, so every workload provider renders it
// from the DGD alone, as Retune.
type FrontendWiring struct {
	// DGDName names the operator-owned objects the wiring references.
	DGDName string
	// Namespace is the DGD's namespace, which names the relay's identity
	// (`<namespace>/<dgd>-l2-relay`) in the feed's environment.
	Namespace string
	// Feed turns on the accounting feed: its environment, certificate Secret and
	// port. It follows status.l2.feedCertificate, so a frontend never waits for a
	// Secret that does not exist: without the feed it starts degraded and the
	// relay publishes no pool totals.
	Feed bool
	// SessionAffinityEnabled turns Dynamo session affinity on, in soft mode.
	SessionAffinityEnabled bool
	// SessionAffinityTTLSeconds is the affinity idle TTL.
	SessionAffinityTTLSeconds int32
}

// D-DEP-10 (SRD MDL-01, MDL-14, PSA-08), D-DEP-13 (SRD MDL-17): the frontend is
// wired while the L2 finalizer is held, not merely while spec.l2 is set, so a
// pool whose spec.l2 was removed keeps its proxy until it has withdrawn.
//
// ResolveFrontendWiring returns the frontend wiring of dgd, or nil when its
// frontend carries none: dgd does not hold the L2 finalizer. While spec.l2 is
// absent (the pool is withdrawing) session affinity takes its defaults. dgd
// must not be nil; it is not mutated.
func ResolveFrontendWiring(dgd *v1beta1.DynamoGraphDeployment) *FrontendWiring {
	if !controllerutil.ContainsFinalizer(dgd, Finalizer) {
		return nil
	}
	wiring := &FrontendWiring{
		DGDName:                   dgd.Name,
		Namespace:                 dgd.Namespace,
		Feed:                      dgd.Status.L2 != nil && dgd.Status.L2.FeedCertificate,
		SessionAffinityEnabled:    true,
		SessionAffinityTTLSeconds: DefaultSessionAffinityTTLSeconds,
	}
	if dgd.Spec.L2 != nil && dgd.Spec.L2.SessionAffinity != nil {
		affinity := dgd.Spec.L2.SessionAffinity
		wiring.SessionAffinityEnabled = ptr.Deref(affinity.Enabled, true)
		wiring.SessionAffinityTTLSeconds = ptr.Deref(affinity.TTLSeconds, DefaultSessionAffinityTTLSeconds)
	}
	return wiring
}

// Apply wires an existing frontend Pod and its main container as the pool's
// proxy: the pool ServiceAccount, the token, declaration and platform volumes,
// and the operator-owned environment placed first. Owner entries with an
// operator-owned name are dropped (admission refuses them; this covers stored
// objects). component names the frontend in errors. It does not create
// templates or containers. All pointers must be non-nil; only pod and main are
// modified, and main must belong to pod.
func (w *FrontendWiring) Apply(component *v1beta1.DynamoComponentDeploymentSharedSpec, pod *corev1.PodSpec, main *corev1.Container) error {
	// D-DEP-11 (SRD MDL-15): directories without subPath, so the kubelet refreshes them.
	volumes := []corev1.Volume{
		{Name: declarationVolumeName, ConfigMap: &corev1.ConfigMapVolumeSource{
			Name:     DeclarationConfigMapName(w.DGDName),
			Optional: new(true),
		}},
		{Name: platformVolumeName, ConfigMap: &corev1.ConfigMapVolumeSource{
			Name:     PlatformConfigMapName(w.DGDName),
			Items:    []corev1.KeyToPath{{Key: CAFileKey, Path: CAFileKey}},
			Optional: new(true),
		}},
		// D-SEC-03 (SRD PSA-02, PSA-06): a short-lived projected token for Stargate only.
		{Name: tokenVolumeName, Projected: &corev1.ProjectedVolumeSource{
			Sources: []corev1.VolumeProjection{{ServiceAccountToken: &corev1.ServiceAccountTokenProjection{
				Audience:          TokenAudience,
				ExpirationSeconds: new(TokenExpirationSeconds),
				Path:              tokenFileName,
			}}},
		}},
	}
	// D-PXY-15 (SRD PXY-07): the feed's certificate, a Secret the platform or
	// cert-manager provides. It is not optional, so it is mounted only while it
	// exists (status.l2.feedCertificate): a Pod never waits for a missing Secret.
	if w.Feed {
		volumes = append(volumes, corev1.Volume{Name: feedCertVolume, Secret: &corev1.SecretVolumeSource{
			SecretName: FeedCertificateSecretName(w.DGDName),
			Items:      []corev1.KeyToPath{{Key: feedCertFile, Path: feedCertFile}, {Key: feedKeyFile, Path: feedKeyFile}},
		}})
	}
	mounts := []corev1.VolumeMount{
		{Name: declarationVolumeName, MountPath: declarationMountPath, ReadOnly: true},
		{Name: platformVolumeName, MountPath: platformMountPath, ReadOnly: true},
		{Name: tokenVolumeName, MountPath: tokenMountPath, ReadOnly: true},
	}
	if w.Feed {
		mounts = append(mounts, corev1.VolumeMount{Name: feedCertVolume, MountPath: feedCertMount, ReadOnly: true})
	}

	// Never replace or relocate an authored volume that collides with the wiring.
	for _, volume := range volumes {
		for _, existing := range pod.Volumes {
			if existing.Name == volume.Name {
				return fmt.Errorf("component %q: volume %q is reserved for the L2 pool proxy", component.ComponentName, volume.Name)
			}
		}
	}
	for _, mount := range mounts {
		for _, existing := range main.VolumeMounts {
			if existing.Name == mount.Name || path.Clean(existing.MountPath) == mount.MountPath {
				return fmt.Errorf("component %q: volumeMount %q at %q collides with the L2 pool proxy mount %q", component.ComponentName, existing.Name, existing.MountPath, mount.MountPath)
			}
		}
	}
	for _, existing := range main.Ports {
		if w.Feed && (existing.Name == feedPortName || (existing.ContainerPort == FeedPort && existing.Protocol != corev1.ProtocolTCP && existing.Protocol != "")) {
			return fmt.Errorf("component %q: port %q (%d) collides with the L2 accounting feed port %d/UDP", component.ComponentName, existing.Name, existing.ContainerPort, FeedPort)
		}
	}
	pod.Volumes = append(pod.Volumes, volumes...)
	main.VolumeMounts = append(main.VolumeMounts, mounts...)

	// D-PXY-15 (SRD PXY-07): the feed port is not added here: a non-nil authored
	// port list replaces the frontend's default ports (`http`), so the port is
	// added after the defaults are settled (EnsureFeedPort).

	// D-SEC-05 (SRD PSA-08): the frontend runs as the pool identity.
	pod.ServiceAccountName = ServiceAccountName(w.DGDName)

	// D-DEP-10 (SRD MDL-14): operator-owned environment first; owner duplicates are dropped.
	bindings := w.environment()
	owned := make(map[string]bool, len(bindings)+1)
	for _, binding := range bindings {
		owned[binding.Name] = true
	}
	// D-SG-32 (SRD PXY-14): the affinity TTL is owned even when affinity is off,
	// so an owner TTL cannot turn it back on.
	owned[EnvSessionAffinityTTL] = true
	for _, binding := range main.Env {
		if !owned[binding.Name] {
			bindings = append(bindings, binding)
		}
	}
	main.Env = bindings
	return nil
}

// environment is the operator-owned frontend environment, in order.
func (w *FrontendWiring) environment() []corev1.EnvVar {
	// Platform settings come from the platform ConfigMap; an absent key leaves the variable unset.
	platform := func(name string) corev1.EnvVar {
		return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{
			Name:     PlatformConfigMapName(w.DGDName),
			Key:      name,
			Optional: new(true),
		}}}
	}
	env := []corev1.EnvVar{
		{Name: EnvPoolConfig, Value: path.Join(declarationMountPath, DeclarationFileKey)},
		{Name: EnvTokenFile, Value: path.Join(tokenMountPath, tokenFileName)},
		// D-DEP-10 (SRD PSA-08): the replica ID is the Pod UID, unique per frontend
		// process. Design note: it is bound directly from the downward API (the
		// value POD_UID carries) so an owner POD_UID override cannot give two
		// replicas one ID.
		{Name: EnvReplicaID, ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.uid"}}},
		platform(EnvDiscoverySeed),
		platform(EnvSeed),
		platform(EnvTLSCAPath),
		platform(EnvTLSServerName),
		platform(EnvTLSInsecure),
		platform(EnvInputTPSCapacity),
		// D-SEC-02 (SRD SEC-L2-02): refuse development-only settings, where the platform says so.
		platform(EnvProductionConfigCheck),
		// D-PXY-14 (SRD PXY-16), D-DEP-10 (SRD MDL-14): the pool serves the
		// Anthropic Messages format as well as OpenAI's.
		{Name: EnvEnableAnthropicAPI, Value: "true"},
	}

	// D-PXY-15 (SRD PXY-07, PRL-07), D-SEC-03 (SRD PSA-02): the accounting feed
	// the relay dials; only the relay's account may read it. The bind comes from
	// the platform (IPv4 or IPv6); the feed needs all four settings, or none.
	if w.Feed {
		env = append(env,
			platform(EnvFeedListen),
			corev1.EnvVar{Name: EnvFeedCertPath, Value: path.Join(feedCertMount, feedCertFile)},
			corev1.EnvVar{Name: EnvFeedKeyPath, Value: path.Join(feedCertMount, feedKeyFile)},
			corev1.EnvVar{Name: EnvFeedRelayAccount, Value: RelayAccount(w.Namespace, w.DGDName)},
		)
	}

	// D-SG-32 (SRD SEL-05, SEL-06, PXY-14, UC-1): always soft, never hard
	// pinning, which would override the pool's load-based admission; the TTL
	// turns affinity on (the router leaves it off without one).
	env = append(env, corev1.EnvVar{Name: EnvSessionAffinityMode, Value: sessionAffinitySoft})
	if w.SessionAffinityEnabled {
		env = append(env, corev1.EnvVar{Name: EnvSessionAffinityTTL, Value: strconv.Itoa(int(w.SessionAffinityTTLSeconds))})
	}
	return env
}

// D-PXY-15 (SRD PXY-07): the feed port, UDP, is not on the Service: the relay
// dials the Pods the Service's EndpointSlices list.
//
// EnsureFeedPort adds the feed's container port `l2-feed` (4434/UDP) to the
// frontend's main container once its default and authored ports are settled,
// when the container carries the operator-owned feed environment
// (DYN_L2_FEED_CERT_PATH, set by FrontendWiring.Apply only while the feed is
// on). It adds to the ports and never replaces them, so the default `http`
// port survives; a container that already has the port is left alone.
// container must not be nil.
func EnsureFeedPort(container *corev1.Container) {
	feedOn := false
	for _, binding := range container.Env {
		feedOn = feedOn || binding.Name == EnvFeedCertPath
	}
	if !feedOn {
		return
	}
	for _, existing := range container.Ports {
		if existing.Name == feedPortName {
			return
		}
	}
	container.Ports = append(container.Ports, corev1.ContainerPort{Name: feedPortName, ContainerPort: FeedPort, Protocol: corev1.ProtocolUDP})
}
