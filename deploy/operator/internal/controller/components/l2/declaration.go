// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
)

const (
	// BackendKind is pool-link's backend kind of every pool this operator
	// declares: the pool proxy is the Dynamo frontend.
	BackendKind = "dynamo"

	// RoutingKeyLabel is the namespace label the platform sets to the routing
	// key of the namespace's pools. Owners cannot change namespace labels, and
	// Stargate's issuer registry binds the same namespace to the same key.
	RoutingKeyLabel = "l2.nvidia.com/routing-key"

	// DeclarationFileKey is the only key of the declaration ConfigMap and the
	// file name the frontend reads.
	DeclarationFileKey = "pool.json"

	// desiredStateActive is pool-link's `desired_state` of a serving pool.
	desiredStateActive = "active"
)

// PoolDeclaration is the pool declaration file in pool-link's format
// (`lib/global/pool-link/src/control/declaration.rs`, `DeclarationFile`).
// Compatibility kept: field names, value types and rules are pool-link's, and
// unknown fields are refused there, so nothing else may be added here.
type PoolDeclaration struct {
	// BackendKind is always BackendKind.
	BackendKind string `json:"backend_kind"`
	// Features are the declared optimization features, in pool-link's
	// `Feature::ALL` order, each once.
	Features []string `json:"features,omitempty"`
	// RoutingKey is the namespace's routing key; never empty.
	RoutingKey string `json:"routing_key"`
	// Models are the announced models: at least one, names unique and not blank.
	Models []DeclaredModel `json:"models"`
	// DesiredState is always `active` in this slice (see desiredState).
	DesiredState string `json:"desired_state"`
	// Weight is the ramp weight in percent, 0 to 100; absent lets Stargate use 100.
	Weight *int32 `json:"weight,omitempty"`
	// Generation is the withdrawal-fence generation in Unix milliseconds: the
	// current time at the first declaration (never below the DGD's creation
	// time), raised on a re-declaration after an in-place withdrawal, at most
	// MaxInt64 (NextGeneration).
	Generation uint64 `json:"generation"`
}

// DeclaredModel is one model entry of a declaration. The operator declares no
// model metadata.
type DeclaredModel struct {
	// Name is the model name the pool serves.
	Name string `json:"name"`
}

// DroppedFeature is a feature the owner requested that the pool does not
// declare, with why.
type DroppedFeature struct {
	// Feature is the requested feature.
	Feature v1beta1.L2Feature
	// Reason is `not supported by the dynamo backend` or `not allowed by the platform`.
	Reason string
}

// Resolution is the outcome of resolving a DGD's spec.l2 against the cluster.
// Exactly one of Declaration and a refusal Reason is meaningful: Declaration is
// non-nil when the pool is accepted.
type Resolution struct {
	// Declaration is the declaration to render; nil when the pool is refused.
	Declaration *PoolDeclaration
	// Reason is the L2Accepted reason (v1beta1.DGDL2Reason*).
	Reason string
	// Message explains the reason for the owner.
	Message string
	// Dropped lists the requested features that are not declared.
	Dropped []DroppedFeature
}

// The platform drain is out of scope for this slice: no drain source exists
// yet. When it is designed, it plugs in here and returns `draining` with a
// deadline for the pools it selects.
//
// desiredState returns the declaration's desired state: always `active`.
func desiredState() string {
	return desiredStateActive
}

// D-DEP-03 (SRD MDL-01, SVC-06), D-PRL-02 (SRD PRL-02, DSC-07): no
// generation is below the DGD's creation time, which keeps rising across a
// delete and recreate of the same name, where metadata.generation restarts at
// 1.
//
// Design note: the API server stores creationTimestamp with second resolution,
// so this lower bound is a multiple of 1000. A recreated DGD is created at
// least one second after the original (the original waits for its pool's
// withdrawal before it is deleted), so it still rises.
//
// CreationGeneration returns dgd's creation time in Unix milliseconds, the
// lower bound of its first declaration's generation, or false when dgd has no
// creation time yet. dgd must not be nil.
func CreationGeneration(dgd *v1beta1.DynamoGraphDeployment) (uint64, bool) {
	millis := dgd.CreationTimestamp.UnixMilli()
	if dgd.CreationTimestamp.IsZero() || millis <= 0 {
		return 0, false
	}
	return uint64(millis), true
}

// CurrentDeclaration is what the DGD's own declaration ConfigMap holds now. A
// ConfigMap the DGD does not control counts as absent.
type CurrentDeclaration struct {
	// Exists is true when the DGD's declaration ConfigMap exists.
	Exists bool
	// Declared is true when it holds `pool.json`. An existing ConfigMap
	// without the key is a pool withdrawn in place, or being removed.
	Declared bool
	// Generation is the generation of that `pool.json`; nil when there is
	// none.
	Generation *uint64
}

// MaxGenerationLead is how far a generation read back from the declaration
// ConfigMap may be ahead of the operator's clock and still count as a floor.
// The operator writes at most the current time, or one millisecond above the
// last generation; the ConfigMap is writable in the tenant's namespace, so a
// value further ahead is not the operator's and is ignored. The Pylon
// Operator uses the same lead.
const MaxGenerationLead = time.Hour

// maxGeneration is the largest generation the operator writes: status.l2 is
// an int64, so a generation above it could not be kept.
const maxGeneration = uint64(math.MaxInt64)

// TrustedGeneration returns the generation of the current `pool.json` when it
// can be the operator's own: at most MaxGenerationLead ahead of now and at
// most MaxInt64. ignored reports a generation present but refused (a tenant
// write); the caller reports it. c must not be nil.
func (c *CurrentDeclaration) TrustedGeneration(now time.Time) (generation *uint64, ignored bool) {
	if c.Generation == nil {
		return nil, false
	}
	limit := min(uint64(max(now.Add(MaxGenerationLead).UnixMilli(), 0)), maxGeneration)
	if *c.Generation > limit {
		return nil, true
	}
	return c.Generation, false
}

// D-DEP-03 (SRD MDL-01, SVC-06), D-PRL-02 (SRD PRL-02, DSC-07): the
// generation of the withdrawal fence, as the SDD states it for both
// operators.
//
//   - A pool's first declaration is stamped with the current time in Unix
//     milliseconds, never below the DGD's creation time. When status.l2 and
//     the declaration ConfigMap are both lost, the next declaration is a
//     first declaration again: the current time is above any tombstone of
//     the old pool, so a replica refused with "pool withdrawn" rejoins
//     without a restart.
//   - A declaration after an in-place withdrawal (spec.l2 removed and
//     restored, the routing-key label removed and restored, a refusal
//     cleared, L2 turned back on) rises to max(floor+1, now ms), so the
//     replicas pass the tombstone of the withdrawn generation at once.
//   - Otherwise the generation is the floor: the higher of
//     status.l2.generation and the declared `pool.json`'s generation. It is
//     never lowered. A ConfigMap value more than MaxGenerationLead ahead of
//     the clock or above MaxInt64 is ignored (TrustedGeneration), and the
//     arithmetic saturates at MaxInt64, so no generation wraps around or
//     exceeds what status.l2 can hold.
//
// NextGeneration returns the generation of the declaration about to be
// rendered for dgd, at most MaxInt64, and whether a ConfigMap generation was
// ignored. previous is status.l2 (nil when absent); current is what dgd's own
// declaration ConfigMap holds now; now is the clock. The pool was withdrawn
// in place when the ConfigMap holds no `pool.json` and either exists or
// status.l2.withdrawnAt is set. dgd and current must not be nil; nothing
// is mutated.
func NextGeneration(dgd *v1beta1.DynamoGraphDeployment, previous *v1beta1.L2Status, current *CurrentDeclaration, now time.Time) (generation uint64, ignored bool) {
	nowMillis := uint64(max(now.UnixMilli(), 1))

	// The floor: the recorded and the trusted declared generation.
	var floor uint64
	if previous != nil && previous.Generation > 0 {
		floor = uint64(previous.Generation)
	}
	declared, ignored := current.TrustedGeneration(now)
	if declared != nil {
		floor = max(floor, *declared)
	}

	// Nothing kept: a first declaration takes now, never below the creation time.
	if floor == 0 {
		created, _ := CreationGeneration(dgd)
		return min(max(nowMillis, created), maxGeneration), ignored
	}

	// A declaration after an in-place withdrawal rises above the floor, to now.
	withdrawn := !current.Declared && (current.Exists || (previous != nil && previous.WithdrawnAt != nil))
	if withdrawn {
		above := floor
		if floor < maxGeneration {
			above = floor + 1
		}
		return min(max(above, nowMillis), maxGeneration), ignored
	}
	return min(floor, maxGeneration), ignored
}

// DeclaredGeneration returns the generation of a rendered `pool.json`, or
// nil when file is not one the operator rendered with a generation.
func DeclaredGeneration(file string) *uint64 {
	var declaration PoolDeclaration
	if err := json.Unmarshal([]byte(file), &declaration); err != nil || declaration.Generation == 0 {
		return nil
	}
	return &declaration.Generation
}

// PoolID returns the pool ID Stargate derives from the frontend's identity:
// `<cluster>/<namespace>/<dgd>-l2` (D-SEC-05), without the cluster when none
// is configured. dgd and platform must not be nil.
func PoolID(dgd *v1beta1.DynamoGraphDeployment, platform *configv1alpha1.L2Configuration) string {
	id := dgd.Namespace + "/" + ServiceAccountName(dgd.Name)
	if platform.ClusterID != "" {
		id = platform.ClusterID + "/" + id
	}
	return id
}

// ResolveDeclaration resolves the declaration of dgd's spec.l2 without reading
// the cluster: namespaceLabels are the labels of dgd's namespace (nil when it
// has none), servedModels the graph's served model names in order (the default
// models), platform the operator's L2 settings and generation the
// withdrawal-fence generation to stamp (NextGeneration; 0 when dgd has none).
// It reports why the pool is refused instead of returning an error: every
// refusal is an L2Accepted condition, not a reconcile failure. dgd,
// dgd.Spec.L2 and platform must not be nil; nothing is mutated.
func ResolveDeclaration(
	dgd *v1beta1.DynamoGraphDeployment,
	namespaceLabels map[string]string,
	servedModels []string,
	platform *configv1alpha1.L2Configuration,
	generation uint64,
) Resolution {
	spec := dgd.Spec.L2

	// L2 must be available on this cluster before anything is declared.
	if !platform.Enabled() {
		return Resolution{Reason: v1beta1.DGDL2ReasonNotConfigured, Message: "L2 is not configured on this cluster: the operator has no l2.discoverySeed or l2.seed"}
	}

	// D-DEP-08 (SRD MDL-11): one DGD is one pool, proxied by its one frontend.
	frontends := 0
	for i := range dgd.Spec.Components {
		if dgd.Spec.Components[i].ComponentType == v1beta1.ComponentTypeFrontend {
			frontends++
		}
	}
	if frontends != 1 {
		return Resolution{Reason: v1beta1.DGDL2ReasonInvalid, Message: fmt.Sprintf("spec.l2 requires exactly one frontend component, found %d", frontends)}
	}

	// D-DEP-08 (SRD MDL-12), D-SEC-05 (SRD PSA-08, PSA-09): the routing key is the platform's, from the namespace.
	routingKey := strings.TrimSpace(namespaceLabels[RoutingKeyLabel])
	if routingKey == "" {
		return Resolution{Reason: v1beta1.DGDL2ReasonNoRoutingKey, Message: fmt.Sprintf("namespace %q has no %s label; no pool is declared", dgd.Namespace, RoutingKeyLabel)}
	}

	// D-DEP-08 (SRD MDL-11): the owner's models, else the graph's served models.
	names := spec.Models
	if len(names) == 0 {
		names = servedModels
	}
	if len(names) == 0 {
		return Resolution{Reason: v1beta1.DGDL2ReasonNoModels, Message: "spec.l2.models is empty and no worker names a served model (--served-model-name, --model-name, --model, --model-path or modelRef.name)"}
	}
	models := make([]DeclaredModel, 0, len(names))
	for _, name := range names {
		if strings.TrimSpace(name) == "" {
			return Resolution{Reason: v1beta1.DGDL2ReasonInvalid, Message: "model names must not be blank"}
		}
		if slices.Contains(models, DeclaredModel{Name: name}) {
			continue
		}
		models = append(models, DeclaredModel{Name: name})
	}

	// D-PRL-02 (SRD PRL-02): every declaration carries the withdrawal-fence generation.
	if generation == 0 {
		return Resolution{Reason: v1beta1.DGDL2ReasonInvalid, Message: "the DynamoGraphDeployment has no creation time to stamp as the declaration generation"}
	}

	// D-DEP-16 (SRD BKD-05, BKD-07): supported x allowed x requested.
	features, dropped := resolveFeatures(spec.Features, platform.AllowedFeatures)
	declaration := &PoolDeclaration{
		BackendKind:  BackendKind,
		Features:     features,
		RoutingKey:   routingKey,
		Models:       models,
		DesiredState: desiredState(),
		Weight:       spec.Weight,
		Generation:   generation,
	}
	reason := v1beta1.DGDL2ReasonAccepted
	if len(dropped) > 0 {
		reason = v1beta1.DGDL2ReasonFeaturesDropped
	}
	return Resolution{
		Declaration: declaration,
		Reason:      reason,
		Message:     acceptedMessage(PoolID(dgd, platform), declaration, dropped),
		Dropped:     dropped,
	}
}

// acceptedMessage describes an accepted declaration, naming every dropped
// feature (D-DEP-16). declaration must not be nil.
func acceptedMessage(poolID string, declaration *PoolDeclaration, dropped []DroppedFeature) string {
	modelNames := make([]string, 0, len(declaration.Models))
	for _, model := range declaration.Models {
		modelNames = append(modelNames, model.Name)
	}
	message := fmt.Sprintf("pool %s declared with routing key %q, models [%s], features [%s]",
		poolID, declaration.RoutingKey, strings.Join(modelNames, ", "), strings.Join(declaration.Features, ", "))
	if len(dropped) > 0 {
		parts := make([]string, 0, len(dropped))
		for _, feature := range dropped {
			parts = append(parts, fmt.Sprintf("%s (%s)", feature.Feature, feature.Reason))
		}
		message += "; dropped requested features: " + strings.Join(parts, ", ")
	}
	return message
}

// RenderDeclarationFile encodes declaration as the `pool.json` file content.
// The encoding is deterministic: the same declaration always yields the same
// bytes, so an unchanged declaration never rewrites the ConfigMap. declaration
// must not be nil.
func RenderDeclarationFile(declaration *PoolDeclaration) (string, error) {
	encoded, err := json.Marshal(declaration)
	if err != nil {
		return "", fmt.Errorf("encode L2 pool declaration: %w", err)
	}
	return string(encoded), nil
}
