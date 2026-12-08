// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"math"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// poolGraph is the test DSL for a graph with one frontend and one worker that
// declares spec.l2; change edits it before use.
func poolGraph(change func(*v1beta1.DynamoGraphDeployment)) *v1beta1.DynamoGraphDeployment {
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:              "llama",
		Namespace:         "team-a",
		CreationTimestamp: metav1.NewTime(time.Date(2026, 12, 1, 10, 0, 0, 0, time.UTC)),
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{
				{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend},
				{ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker},
			},
			L2: &v1beta1.L2Spec{},
		},
	}
	if change != nil {
		change(dgd)
	}
	return dgd
}

// D-DEP-03 (SRD MDL-01), D-DEP-08 (SRD MDL-12, MDL-13), D-DEP-16 (SRD BKD-05,
// BKD-07), D-PRL-02 (SRD PRL-02, DSC-07): resolution of spec.l2 into the
// declaration or a refusal.
func TestResolveDeclaration(t *testing.T) {
	const creationMillis uint64 = 1796119200000
	labels := map[string]string{RoutingKeyLabel: "function-42"}
	served := []string{"Qwen/Qwen3-0.6B"}
	platform := &configv1alpha1.L2Configuration{Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}, ClusterID: "k3d-a",
		AllowedFeatures: []string{string(v1beta1.L2FeatureKVAwareSelection), string(v1beta1.L2FeatureStatefulResponses)}}
	for _, test := range []struct {
		name        string
		dgd         *v1beta1.DynamoGraphDeployment
		labels      map[string]string
		served      []string
		platform    *configv1alpha1.L2Configuration
		want        *PoolDeclaration
		wantReason  string
		wantMessage string
		wantDropped []DroppedFeature
	}{
		{
			name: "defaults declare the served model with the namespace key and the creation-time generation",
			dgd:  poolGraph(nil), labels: labels, served: served, platform: platform,
			want:        &PoolDeclaration{BackendKind: "dynamo", RoutingKey: "function-42", Models: []DeclaredModel{{Name: "Qwen/Qwen3-0.6B"}}, Generation: creationMillis},
			wantReason:  v1beta1.DGDL2ReasonAccepted,
			wantMessage: `pool k3d-a/team-a/llama-l2 declared with routing key "function-42", models [Qwen/Qwen3-0.6B], features []`,
		},
		{
			name: "owner models, weight and features: supported x allowed x requested",
			dgd: poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.L2 = &v1beta1.L2Spec{Models: []string{"b", "a"}, Weight: new(int32(40)), Features: []v1beta1.L2Feature{
					v1beta1.L2FeatureStatefulResponses, v1beta1.L2FeatureTokenInput, v1beta1.L2FeatureKVAwareSelection,
				}}
			}),
			labels: labels, served: served, platform: platform,
			want: &PoolDeclaration{BackendKind: "dynamo", Features: []string{"kv_aware_selection"}, RoutingKey: "function-42",
				Models: []DeclaredModel{{Name: "b"}, {Name: "a"}}, Weight: new(int32(40)), Generation: creationMillis},
			wantReason: v1beta1.DGDL2ReasonFeaturesDropped,
			wantMessage: `pool k3d-a/team-a/llama-l2 declared with routing key "function-42", models [b, a], features [kv_aware_selection]; ` +
				`dropped requested features: token_input (not allowed by the platform), stateful_responses (not supported by the dynamo backend)`,
			wantDropped: []DroppedFeature{
				{Feature: v1beta1.L2FeatureTokenInput, Reason: droppedNotAllowed},
				{Feature: v1beta1.L2FeatureStatefulResponses, Reason: droppedNotSupported},
			},
		},
		{
			name: "served models are deduplicated and a pool ID without cluster omits it",
			dgd:  poolGraph(nil), labels: labels, served: []string{"m", "m"}, platform: &configv1alpha1.L2Configuration{DiscoverySeed: "https://seed"},
			want:        &PoolDeclaration{BackendKind: "dynamo", RoutingKey: "function-42", Models: []DeclaredModel{{Name: "m"}}, Generation: creationMillis},
			wantReason:  v1beta1.DGDL2ReasonAccepted,
			wantMessage: `pool team-a/llama-l2 declared with routing key "function-42", models [m], features []`,
		},
		{
			name: "no seed configured", dgd: poolGraph(nil), labels: labels, served: served, platform: &configv1alpha1.L2Configuration{},
			wantReason: v1beta1.DGDL2ReasonNotConfigured, wantMessage: "L2 is not configured on this cluster: the operator has no l2.discoverySeed or l2.seed",
		},
		{
			name: "missing routing key label renders no pool", dgd: poolGraph(nil), served: served, platform: platform,
			wantReason: v1beta1.DGDL2ReasonNoRoutingKey, wantMessage: `namespace "team-a" has no l2.nvidia.com/routing-key label; no pool is declared`,
		},
		{
			name: "blank routing key label renders no pool", dgd: poolGraph(nil), labels: map[string]string{RoutingKeyLabel: " "}, served: served, platform: platform,
			wantReason: v1beta1.DGDL2ReasonNoRoutingKey, wantMessage: `namespace "team-a" has no l2.nvidia.com/routing-key label; no pool is declared`,
		},
		{
			name: "two frontends", labels: labels, served: served, platform: platform,
			dgd: poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components = append(dgd.Spec.Components, v1beta1.DynamoComponentDeploymentSharedSpec{ComponentName: "frontend-b", ComponentType: v1beta1.ComponentTypeFrontend})
			}),
			wantReason: v1beta1.DGDL2ReasonInvalid, wantMessage: "spec.l2 requires exactly one frontend component, found 2",
		},
		{
			name: "no models anywhere", dgd: poolGraph(nil), labels: labels, platform: platform,
			wantReason:  v1beta1.DGDL2ReasonNoModels,
			wantMessage: "spec.l2.models is empty and no worker names a served model (--served-model-name, --model-name, --model, --model-path or modelRef.name)",
		},
		{
			name: "blank model name", labels: labels, served: served, platform: platform,
			dgd:        poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Spec.L2.Models = []string{" "} }),
			wantReason: v1beta1.DGDL2ReasonInvalid, wantMessage: "model names must not be blank",
		},
		{
			name: "no creation time to stamp", labels: labels, served: served, platform: platform,
			dgd:        poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) { dgd.CreationTimestamp = metav1.Time{} }),
			wantReason: v1beta1.DGDL2ReasonInvalid, wantMessage: "the DynamoGraphDeployment has no creation time to stamp as the declaration generation",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Resolve the declaration without touching the input DGD")
			original := test.dgd.DeepCopy()
			generation, _ := CreationGeneration(test.dgd)
			resolution := ResolveDeclaration(test.dgd, test.labels, test.served, test.platform, generation)
			require.Equal(t, original, test.dgd)

			t.Log("Compare the declaration, the L2Accepted reason and message, and the dropped features")
			require.Equal(t, test.want, resolution.Declaration)
			require.Equal(t, test.wantReason, resolution.Reason)
			require.Equal(t, test.wantMessage, resolution.Message)
			require.Equal(t, test.wantDropped, resolution.Dropped)
		})
	}
}

// D-PRL-02 (SRD PRL-02, DSC-07): the generation is the creation time in Unix
// milliseconds, so a recreated DGD (a later creation time) always stamps a
// higher generation, whatever its metadata.generation.
func TestGenerationRisesAcrossRecreation(t *testing.T) {
	t.Log("Stamp the original and a recreated DGD of the same name")
	original := poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) { dgd.Generation = 9 })
	recreated := poolGraph(func(dgd *v1beta1.DynamoGraphDeployment) {
		dgd.Generation = 1
		dgd.CreationTimestamp = metav1.NewTime(original.CreationTimestamp.Add(time.Second))
	})
	first, ok := CreationGeneration(original)
	require.True(t, ok)
	second, ok := CreationGeneration(recreated)
	require.True(t, ok)

	t.Log("The stamp is the creation time in milliseconds and rises across the recreate")
	require.Equal(t, uint64(original.CreationTimestamp.UnixMilli()), first)
	require.Greater(t, second, first)
	require.EqualValues(t, 1000, second-first)
}

// D-DEP-03 (SRD MDL-01, SVC-06), D-PRL-02 (SRD PRL-02, DSC-07): a first
// declaration takes now (never below the creation time); a declaration after
// an in-place withdrawal rises to max(floor+1, now); otherwise the floor, the
// higher of status.l2.generation and the declared pool.json's, is kept. A
// tenant-written ConfigMap generation is ignored and the arithmetic
// saturates at MaxInt64.
func TestNextGeneration(t *testing.T) {
	dgd := poolGraph(nil)
	created, _ := CreationGeneration(dgd)
	now := dgd.CreationTimestamp.Add(time.Hour)
	nowMillis := uint64(now.UnixMilli())
	withdrawn := new(metav1.NewTime(dgd.CreationTimestamp.Add(30 * time.Minute)))
	const twoTo63 = uint64(1) << 63
	for _, test := range []struct {
		name        string
		previous    *v1beta1.L2Status
		current     CurrentDeclaration
		now         time.Time
		want        uint64
		wantIgnored bool
	}{
		// First declarations: now, never below the creation time.
		{name: "a first declaration takes now", want: nowMillis},
		{name: "both lost: a first declaration again, now", current: CurrentDeclaration{}, want: nowMillis},
		{name: "an operator clock behind the creation time still never goes below it", now: dgd.CreationTimestamp.Add(-time.Minute), want: created},

		// Declared pools: the floor, never lowered.
		{name: "a declared pool keeps its generation", previous: &v1beta1.L2Status{Generation: int64(created + 5000)},
			current: CurrentDeclaration{Exists: true, Declared: true, Generation: new(created + 5000)}, want: created + 5000},
		{name: "never lowered below the recorded generation", previous: &v1beta1.L2Status{Generation: int64(created + 1)}, want: created + 1},
		{name: "status lost, the ConfigMap still holds a higher generation: a re-declaration stays at it",
			current: CurrentDeclaration{Exists: true, Declared: true, Generation: new(created + 9000)}, want: created + 9000},
		{name: "status stale, the ConfigMap holds the raised generation: no second raise",
			previous: &v1beta1.L2Status{Generation: int64(created), WithdrawnAt: withdrawn},
			current:  CurrentDeclaration{Exists: true, Declared: true, Generation: new(nowMillis - 10)}, want: nowMillis - 10},

		// Re-declaration after an in-place withdrawal: max(floor+1, now).
		{name: "withdrawn in place per status rises to now", previous: &v1beta1.L2Status{Generation: int64(created), WithdrawnAt: withdrawn}, want: nowMillis},
		{name: "status lost, a ConfigMap without pool.json still shows the withdrawal", current: CurrentDeclaration{Exists: true}, want: nowMillis},
		{name: "a floor ahead of the clock still rises by one", previous: &v1beta1.L2Status{Generation: int64(nowMillis + 7), WithdrawnAt: withdrawn}, want: nowMillis + 8},
		{name: "the raise saturates at MaxInt64", previous: &v1beta1.L2Status{Generation: math.MaxInt64, WithdrawnAt: withdrawn}, want: math.MaxInt64},

		// Tenant-written ConfigMap generations are ignored, never adopted.
		{name: "a ConfigMap generation within the lead is a floor", previous: &v1beta1.L2Status{Generation: int64(created)},
			current: CurrentDeclaration{Exists: true, Declared: true, Generation: new(nowMillis + uint64(MaxGenerationLead.Milliseconds()))},
			want:    nowMillis + uint64(MaxGenerationLead.Milliseconds())},
		{name: "a ConfigMap generation far ahead is ignored", previous: &v1beta1.L2Status{Generation: int64(created)},
			current: CurrentDeclaration{Exists: true, Declared: true, Generation: new(nowMillis + uint64(MaxGenerationLead.Milliseconds()) + 1)},
			want:    created, wantIgnored: true},
		{name: "a ConfigMap generation of 2^63 is ignored", previous: &v1beta1.L2Status{Generation: int64(created)},
			current: CurrentDeclaration{Exists: true, Declared: true, Generation: new(twoTo63)}, want: created, wantIgnored: true},
		{name: "a ConfigMap generation of 2^64-1 is ignored", previous: &v1beta1.L2Status{Generation: int64(created)},
			current: CurrentDeclaration{Exists: true, Declared: true, Generation: new(uint64(math.MaxUint64))}, want: created, wantIgnored: true},
		{name: "with status lost, an ignored ConfigMap generation leaves a first declaration",
			current: CurrentDeclaration{Exists: true, Declared: true, Generation: new(uint64(math.MaxUint64))}, want: nowMillis, wantIgnored: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Compute the next generation")
			clock := now
			if !test.now.IsZero() {
				clock = test.now
			}
			generation, ignored := NextGeneration(dgd, test.previous, &test.current, clock)
			require.Equal(t, test.want, generation)
			require.Equal(t, test.wantIgnored, ignored)
			require.LessOrEqual(t, generation, uint64(math.MaxInt64), "status.l2 must hold every generation")
		})
	}

	t.Log("Only a rendered file with a generation counts as declared")
	require.Equal(t, new(uint64(1796119200000)), DeclaredGeneration(`{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"generation":1796119200000}`))
	require.Equal(t, new(uint64(math.MaxUint64)), DeclaredGeneration(`{"generation":18446744073709551615}`))
	t.Log("A file rendered before drains moved to Stargate still carries the deprecated desired_state key; its generation is read")
	require.Equal(t, new(uint64(1796119200000)), DeclaredGeneration(`{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"desired_state":"active","generation":1796119200000}`))
	require.Nil(t, DeclaredGeneration(`{"models":[{"name":"m"}]}`))
	require.Nil(t, DeclaredGeneration(`not json`))
}

// D-DEP-11 (SRD MDL-15): the file encoding is pool-link's format and stable.
func TestRenderDeclarationFileGolden(t *testing.T) {
	t.Log("Encode a declaration with every field the operator writes")
	file, err := RenderDeclarationFile(&PoolDeclaration{
		BackendKind: "dynamo", Features: []string{"kv_aware_selection", "token_input"}, RoutingKey: "function-42",
		Models: []DeclaredModel{{Name: "Qwen/Qwen3-0.6B"}}, Weight: new(int32(0)), Generation: 1796119200000,
	})
	require.NoError(t, err)

	t.Log("Compare the exact bytes: field names are pool-link's and an explicit zero weight is kept")
	require.Equal(t,
		`{"backend_kind":"dynamo","features":["kv_aware_selection","token_input"],"routing_key":"function-42",`+
			`"models":[{"name":"Qwen/Qwen3-0.6B"}],"weight":0,"generation":1796119200000}`,
		file)

	t.Log("D-SG-23 (SRD MDL-07, DSC-11): the declaration carries no desired state or drain keys; Stargate manages drains")
	require.NotContains(t, file, "desired_state")
	require.NotContains(t, file, "drain_")

	t.Log("Omitted optional fields are left out")
	file, err = RenderDeclarationFile(&PoolDeclaration{BackendKind: "dynamo", RoutingKey: "k", Models: []DeclaredModel{{Name: "m"}}, Generation: 1000})
	require.NoError(t, err)
	require.Equal(t, `{"backend_kind":"dynamo","routing_key":"k","models":[{"name":"m"}],"generation":1000}`, file)
}
