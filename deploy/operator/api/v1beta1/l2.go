// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package v1beta1

import metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

// L2 pool declaration on a DynamoGraphDeployment (SDD 5, D-DEP-08, D-DEP-10,
// D-DEP-12; SRD MDL-12, MDL-13, MDL-16). The owner writes only the tuning
// below; the operator supplies identity, token, discovery seed, CA, routing
// key, supported features, desired state, generation and component versions.
//
// Conversion: v1alpha1 embeds these types unchanged (as it does RetuneSpec),
// so spec.l2 converts natively in both directions with no preservation payload.

// D-DEP-08 (SRD MDL-12, MDL-13, UC-2, UC-4): the owner-tunable fields only:
// models, features, weight and sessionAffinity. Nothing here names identity,
// credentials, the routing key, discovery, TLS or versions.

// L2Feature names an L2 optimization feature a pool may declare. The names are
// pool-link's wire names (`dynamo_pool_link::names::Feature`).
// +kubebuilder:validation:Enum=kv_aware_selection;token_input;mid_stream_migration;stateful_responses;rendered_requests
type L2Feature string

const (
	// L2FeatureKVAwareSelection is KV-aware pool selection from the conversation key.
	L2FeatureKVAwareSelection L2Feature = "kv_aware_selection"
	// L2FeatureTokenInput lets the pool accept token IDs instead of text.
	L2FeatureTokenInput L2Feature = "token_input"
	// L2FeatureMidStreamMigration lets a broken stream continue on another pool.
	L2FeatureMidStreamMigration L2Feature = "mid_stream_migration"
	// L2FeatureStatefulResponses means the pool keeps Responses API state.
	L2FeatureStatefulResponses L2Feature = "stateful_responses"
	// L2FeatureRenderedRequests means requests are rendered once upstream.
	L2FeatureRenderedRequests L2Feature = "rendered_requests"
)

// L2Spec opts a DynamoGraphDeployment in to L2 as one pool: the operator
// compiles it into the graph's single frontend, which then joins L2 as the
// pool's proxy, and renders the pool's separate relay (a Deployment
// `<dgd>-l2-relay`), which announces the pool to L2 and publishes its state
// (SDD 5, D-DEP-10, D-PRL-09). Every field is optional; an empty object
// declares the pool with the graph's served model and no optional features.
// A graph that uses `globalDynamoNamespace` or discovery other than
// Kubernetes pod mode is refused (L2Accepted False).
type L2Spec struct {
	// models lists the model names the pool announces to L2. Omission announces
	// the graph's served model: the distinct `--served-model-name`,
	// `--model-name`, `--model` or `--model-path` values of its worker
	// components, else their `modelRef.name`. Changing this list reaches the
	// running frontends through the declaration file without a restart.
	// +optional
	// +listType=set
	// +kubebuilder:validation:MaxItems=64
	// +kubebuilder:validation:items:MinLength=1
	// +kubebuilder:validation:items:MaxLength=256
	Models []string `json:"models,omitempty"`

	// features lists the optimization features the owner turns on. The pool
	// declares only those that are also supported by the Dynamo frontend and
	// allowed by the platform; any other requested feature is dropped and named
	// in the L2Accepted condition. Changing this list does not restart the
	// frontends.
	// +optional
	// +listType=set
	// +kubebuilder:validation:MaxItems=16
	Features []L2Feature `json:"features,omitempty"`

	// weight is the pool's ramp weight in percent, 0 to 100, used by L2 to
	// shift traffic gradually to a new pool. Omission lets L2 use 100. Changing
	// it does not restart the frontends.
	// +optional
	// +kubebuilder:validation:Minimum=0
	// +kubebuilder:validation:Maximum=100
	Weight *int32 `json:"weight,omitempty"`

	// sessionAffinity tunes how the frontend keeps a session on one worker.
	// L2 frontends always use Dynamo's soft session affinity, never hard
	// pinning, so load can still move a session. Omission enables it with a
	// 900 second idle TTL. Changing it rolls the frontend Pods only.
	// +optional
	SessionAffinity *L2SessionAffinitySpec `json:"sessionAffinity,omitempty"`
}

// L2SessionAffinitySpec tunes replica cache affinity for L2 requests: the
// frontend sets the session key from L2 as `x-dynamo-session-id` and its router
// prefers the worker that served the session while it has headroom.
type L2SessionAffinitySpec struct {
	// enabled turns session affinity on or off for the frontend. Defaults to true.
	// +optional
	Enabled *bool `json:"enabled,omitempty"`

	// ttlSeconds is the idle time after which a session's worker binding
	// expires. Defaults to 900.
	// +optional
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=86400
	TTLSeconds *int32 `json:"ttlSeconds,omitempty"`
}

// D-DEP-03 (SRD MDL-01, SVC-06), D-PRL-02 (SRD PRL-02, DSC-07): the operator
// keeps the pool's declaration generation in the owner's status and never
// lowers it, so a pool declared again after an in-place withdrawal rises above
// Stargate's tombstone of the withdrawn generation.

// L2Status records an L2 pool's declaration generation and in-place
// withdrawal. It stays after spec.l2 is removed, so a later re-declaration
// still rises above the last generation.
type L2Status struct {
	// poolId is the pool's identity at Stargate, <clusterID>/<namespace>/<dgd>-l2
	// (without the cluster when the operator has none configured), derived from
	// the frontend's ServiceAccount token. Kept while the pool is withdrawn.
	// +optional
	PoolID string `json:"poolId,omitempty"`

	// routingKey is the routing key the current declaration carries, from the
	// namespace label l2.nvidia.com/routing-key. Empty while the pool is
	// withdrawn.
	// +optional
	RoutingKey string `json:"routingKey,omitempty"`

	// generation is the withdrawal-fence generation of the pool's current or
	// last declaration, in Unix milliseconds. The first declaration takes the
	// current time (never below the DGD's creation time); a declaration after
	// the operator withdrew the pool while the DGD stayed rises to the current
	// time, at least one above the last. It is never lowered: its floor is the
	// higher of this field and the generation in the declaration ConfigMap's
	// pool.json, where a value more than an hour ahead of the clock or above
	// the int64 range is ignored. When both are lost, the next declaration is
	// a first declaration again.
	// +optional
	Generation int64 `json:"generation,omitempty"`

	// withdrawnAt is when the operator started removing the pool's
	// declaration while the DGD stayed (spec.l2 removed, or the declaration
	// refused). It starts the withdrawal bound, and stands while the removal
	// keeps failing; a value from before declaredAt belongs to an earlier
	// withdrawal and is restarted. Absent while the pool is declared.
	// +optional
	WithdrawnAt *metav1.Time `json:"withdrawnAt,omitempty"`

	// feedCertificate is true while the Secret `<dgd>-l2-feed-tls` (the frontend's
	// accounting-feed certificate, a prerequisite the platform provides) existed
	// at the operator's last read. The frontend is rendered with its feed
	// settings only while it is true, so a Pod never waits for a Secret that is
	// missing: without it the frontend starts without a feed (degraded; the
	// relay then publishes no pool totals) and rolls again once the Secret exists.
	// +optional
	FeedCertificate bool `json:"feedCertificate,omitempty"`

	// declaredAt is when the pool's current generation was declared: its first
	// declaration, or its declaration again after a withdrawal. A tuning change
	// (models, features, weight) does not move it. The DeclarationNotApplied
	// grace counts from it.
	// +optional
	DeclaredAt *metav1.Time `json:"declaredAt,omitempty"`
}

// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): the three conditions on the owner's
// resource and their reasons.

// DGD status condition types reported for spec.l2. They are present only while
// spec.l2 is set or the pool is being withdrawn.
const (
	// DGDConditionL2Accepted is True when spec.l2 is valid and its declaration
	// is rendered for the frontend and the pool relay.
	DGDConditionL2Accepted = "L2Accepted"
	// DGDConditionL2Routable is True when at least one relay replica is a
	// member of at least one Stargate replica (read from the relay's
	// `l2_relay_*` metrics).
	DGDConditionL2Routable = "L2Routable"
	// DGDConditionL2Coverage is True when some relay replica is a member of
	// every Stargate replica it knows of.
	DGDConditionL2Coverage = "L2Coverage"
)

// Reasons of the L2 status conditions.
const (
	// DGDL2ReasonAccepted: the declaration is valid and rendered, and announces every requested feature.
	DGDL2ReasonAccepted = "Accepted"
	// DGDL2ReasonFeaturesDropped (L2Accepted, True): the declaration is rendered, but a requested feature
	// is not supported by the Dynamo frontend, not allowed by the platform or not a known feature; the
	// message names each one (the Pylon Operator's reason).
	DGDL2ReasonFeaturesDropped = "FeaturesDropped"
	// DGDL2ReasonNotConfigured: the operator has no L2 discovery seed configured.
	DGDL2ReasonNotConfigured = "NotConfigured"
	// DGDL2ReasonNoRoutingKey: the namespace has no `l2.nvidia.com/routing-key` label.
	DGDL2ReasonNoRoutingKey = "NoRoutingKey"
	// DGDL2ReasonNoModels: spec.l2.models is empty and no served model is found.
	DGDL2ReasonNoModels = "NoModels"
	// DGDL2ReasonInvalid: the declaration breaks a rule (for example the frontend count).
	DGDL2ReasonInvalid = "InvalidDeclaration"
	// DGDL2ReasonWithdrawing: the declaration was removed; waiting for the relay replicas to withdraw.
	DGDL2ReasonWithdrawing = "Withdrawing"
	// DGDL2ReasonObjectConflict: an object the pool needs exists and is not controlled by this DGD.
	DGDL2ReasonObjectConflict = "ObjectConflict"
	// DGDL2ReasonProxyNotRunning: running relay replicas expose no `l2_relay_*` metrics (the relay is starting,
	// or the image lacks `dynamo-l2-relay`). This operator's equivalent of the Pylon Operator's
	// WaitingForUpstream: the relay has not started, which is never reported as a connectivity failure.
	DGDL2ReasonProxyNotRunning = "ProxyNotRunning"
	// DGDL2ReasonNotRoutable: L2Coverage cannot hold while L2Routable is False.
	DGDL2ReasonNotRoutable = "NotRoutable"
	// DGDL2ReasonNotAccepted (L2Routable, False): L2Accepted is False and the pool is withdrawn, or
	// is withdrawing with no relay replica known to be a member.
	DGDL2ReasonNotAccepted = "NotAccepted"
	// DGDL2ReasonMember: at least one relay replica is a member of a Stargate replica.
	DGDL2ReasonMember = "Member"
	// DGDL2ReasonNotMember: relay replicas report no Stargate membership.
	DGDL2ReasonNotMember = "NotMember"
	// DGDL2ReasonDeclarationNotApplied (L2Routable, False): relay replicas have not applied the
	// current declaration within three minutes of its writing (status.l2.declaredAt), and no replica is
	// a member.
	DGDL2ReasonDeclarationNotApplied = "DeclarationNotApplied"
	// DGDL2ReasonPoolWithdrawnByStargate: a relay replica withdrew the pool because Stargate
	// refused its declared generation as withdrawn; a higher generation is needed to rejoin.
	DGDL2ReasonPoolWithdrawnByStargate = "PoolWithdrawnByStargate"
	// DGDL2ReasonNoReplicas: no running relay replica could be observed.
	DGDL2ReasonNoReplicas = "NoReplicas"
	// DGDL2ReasonMetricsUnavailable: a running relay replica's metrics could not be read for
	// several intervals, so the condition is Unknown.
	DGDL2ReasonMetricsUnavailable = "MetricsUnavailable"
	// DGDL2ReasonAllStargates: one relay replica is a member of every Stargate replica it knows
	// (the Pylon Operator's reason for the same state).
	DGDL2ReasonAllStargates = "AllStargates"
	// DGDL2ReasonPending (L2Routable and L2Coverage, Unknown): the pool was declared again and no read
	// shows a relay replica a member yet (at most one minute, as in the Pylon Operator), or relay
	// replicas have not applied the current declaration yet, within three minutes of its writing (the
	// kubelet refreshes a mounted ConfigMap within about a minute), so their membership says nothing
	// about it.
	DGDL2ReasonPending = "Pending"
	// DGDL2ReasonPartial: no relay replica is a member of every Stargate replica.
	DGDL2ReasonPartial = "Partial"
	// DGDL2ReasonUnsupportedDiscovery (L2Accepted, False): the graph does not use Kubernetes pod-mode
	// discovery, which the pool relay requires (D-PRL-09); no pool and no relay are rendered.
	DGDL2ReasonUnsupportedDiscovery = "UnsupportedDiscovery"
	// DGDL2ReasonUnsupportedSourceScope (L2Accepted, False): a component uses `globalDynamoNamespace`,
	// which the pool relay cannot isolate to one graph (D-PRL-09); no pool and no relay are rendered.
	DGDL2ReasonUnsupportedSourceScope = "UnsupportedSourceScope"
	// DGDL2ReasonNoWorkers (L2Accepted, False): the graph has no worker component, so the relay would
	// have no Dynamo namespace to watch.
	DGDL2ReasonNoWorkers = "NoWorkers"
	// DGDL2ReasonFeedCertificateMissing (L2Accepted, False): the Secret `<dgd>-l2-feed-tls` that carries the
	// frontend's accounting-feed certificate does not exist (D-PXY-15). It is a prerequisite the platform
	// (or cert-manager) provides; the pool is declared once it exists. For a pool that is already declared
	// the condition stays True and its message names the missing Secret.
	DGDL2ReasonFeedCertificateMissing = "FeedCertificateMissing"
)
