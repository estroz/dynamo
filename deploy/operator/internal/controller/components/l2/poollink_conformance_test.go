// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// This file checks the operator's `pool.json` against pool-link's declaration
// rules. pool-link is Rust (`lib/global/pool-link/src/control/declaration.rs`)
// and has no standalone checker binary, so the test carries a Go copy of its
// parser rules (parsePoolLinkDeclaration) and proves the copy against
// pool-link's own fixtures (the `declaration_file_*` tests there) before using
// it on what the operator renders. Keep both in step with declaration.rs.
//
// D-SG-23 (SRD MDL-07, DSC-11): drains are managed top-down by Stargate, so
// pool-link accepts the keys `desired_state`, `drain_started_unix_ms` and
// `drain_deadline_unix_ms` only as deprecated input and drops them fully: any
// JSON value is accepted, including null and a wrong type. The copy does no
// type check and applies no rule to them.

// poolLinkDeclarationFile mirrors pool-link's `DeclarationFile`; unknown fields
// are refused as `#[serde(deny_unknown_fields)]` does.
type poolLinkDeclarationFile struct {
	BackendKind *string                 `json:"backend_kind"`
	Features    []string                `json:"features"`
	RoutingKey  *string                 `json:"routing_key"`
	Models      *[]poolLinkDeclaredItem `json:"models"`
	// Deprecated and ignored: already-rendered files carry desired_state.
	DesiredState        json.RawMessage `json:"desired_state"`
	DrainStartedUnixMs  json.RawMessage `json:"drain_started_unix_ms"`
	DrainDeadlineUnixMs json.RawMessage `json:"drain_deadline_unix_ms"`
	Weight              *uint8          `json:"weight"`
	Generation          *uint64         `json:"generation"`
}

type poolLinkDeclaredItem struct {
	Name     *string           `json:"name"`
	Metadata map[string]string `json:"metadata"`
}

// parsePoolLinkDeclaration applies pool-link's `PoolDeclaration::parse` rules
// for a reader of backend kind `dynamo` and returns the first broken rule.
func parsePoolLinkDeclaration(file string) error {
	decoder := json.NewDecoder(bytes.NewReader([]byte(file)))
	decoder.DisallowUnknownFields()
	var parsed poolLinkDeclarationFile
	if err := decoder.Decode(&parsed); err != nil {
		return err
	}
	if decoder.More() {
		return errors.New("trailing characters")
	}

	// Kind, models and names.
	if parsed.BackendKind != nil && *parsed.BackendKind != "dynamo" {
		if *parsed.BackendKind != "openai_http" {
			return errors.New("unknown backend kind")
		}
		return errors.New("expected dynamo")
	}
	if parsed.Models == nil {
		return errors.New("missing field `models`")
	}
	if len(*parsed.Models) == 0 {
		return errors.New("models must list at least one model")
	}
	names := map[string]bool{}
	for _, model := range *parsed.Models {
		if model.Name == nil {
			return errors.New("missing field `name`")
		}
		if strings.TrimSpace(*model.Name) == "" {
			return errors.New("model names must not be empty")
		}
		if names[*model.Name] {
			return fmt.Errorf("model %q is declared twice", *model.Name)
		}
		names[*model.Name] = true
		if len(model.Metadata) > 64 {
			return errors.New("too many metadata entries")
		}
	}
	if len(*parsed.Models) > 1024 {
		return errors.New("too many models")
	}

	// Routing key, weight and generation.
	if parsed.RoutingKey != nil && *parsed.RoutingKey == "" {
		return errors.New("routing_key must not be empty")
	}
	if parsed.Weight != nil && *parsed.Weight > 100 {
		return errors.New("weight must be at most 100")
	}
	if parsed.Generation != nil && *parsed.Generation == 0 {
		return errors.New("generation must be at least 1")
	}
	return nil
}

// D-SG-23 (SRD DSC-11), D-DEP-11 (SRD MDL-15): the Go copy agrees with
// pool-link on pool-link's own fixtures.
func TestPoolLinkRuleCopyMatchesPoolLinkFixtures(t *testing.T) {
	t.Log("Accept the every-field fixture and the minimal fixture of declaration_file_parses_every_field")
	for _, accepted := range []string{
		`{
			"backend_kind": "dynamo",
			"features": ["stateful_responses", "kv_aware_selection", "from_the_future"],
			"routing_key": "team-a",
			"models": [
				{"name": "model-a", "metadata": {"z": "1", "a": "2"}},
				{"name": "model-b"}
			],
			"desired_state": "draining",
			"drain_started_unix_ms": 1000,
			"weight": 40,
			"generation": 1796083200000
		}`,
		`{"models": [{"name": "model-a"}]}`,
		// The deprecated drain keys are accepted and ignored, alone or together.
		`{"desired_state": "draining", "models": [{"name": "a"}]}`,
		`{"drain_deadline_unix_ms": 5, "models": [{"name": "a"}]}`,
		`{"desired_state": "active", "drain_started_unix_ms": 1, "models": [{"name": "a"}]}`,
		// Odd values are dropped too: no type check on the deprecated keys.
		`{"desired_state": 7, "drain_deadline_unix_ms": "x", "models": [{"name": "a"}]}`,
		`{"desired_state": null, "drain_started_unix_ms": -1, "drain_deadline_unix_ms": {"a": [1]}, "models": [{"name": "a"}]}`,
	} {
		require.NoError(t, parsePoolLinkDeclaration(accepted), accepted)
	}

	t.Log("Refuse each fixture of declaration_file_rejects_each_broken_rule")
	for _, refused := range []string{
		`{"models": []}`,
		`{"models": [{"name": ""}]}`,
		`{"models": [{"name": "  "}]}`,
		`{"models": [{"name": "a"}, {"name": "a"}]}`,
		`{"backend_kind": "openai_http", "models": [{"name": "a"}]}`,
		`{"backend_kind": "triton", "models": [{"name": "a"}]}`,
		`{"routing_key": "", "models": [{"name": "a"}]}`,
		`{"weight": 101, "models": [{"name": "a"}]}`,
		`{"generation": 0, "models": [{"name": "a"}]}`,
		`{"generation": -1, "models": [{"name": "a"}]}`,
		`{"models": [{"name": "a"}], "extra": 1}`,
		`{"models": [{"name": "a", "metadata": {"k": 1}}]}`,
	} {
		require.Error(t, parsePoolLinkDeclaration(refused), refused)
	}
}

// D-DEP-03 (SRD MDL-01), D-DEP-08 (SRD MDL-12), D-DEP-16 (SRD BKD-05): every
// declaration the operator renders is one pool-link accepts.
func TestRenderedDeclarationsParseWithPoolLinkRules(t *testing.T) {
	platform := &configv1alpha1.L2Configuration{Seed: "stargate:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
		AllowedFeatures: []string{"kv_aware_selection", "token_input", "mid_stream_migration", "stateful_responses", "rendered_requests"}}
	for _, spec := range []*v1beta1.L2Spec{
		{},
		{Models: []string{"a", "b"}, Weight: new(int32(0))},
		{Weight: new(int32(100)), Features: []v1beta1.L2Feature{
			v1beta1.L2FeatureKVAwareSelection, v1beta1.L2FeatureTokenInput, v1beta1.L2FeatureMidStreamMigration,
			v1beta1.L2FeatureStatefulResponses, v1beta1.L2FeatureRenderedRequests,
		}},
		{Models: []string{`model "quoted" <&>`, "model/with/slashes"}},
	} {
		t.Log("Render the declaration of", spec)
		dgd := &v1beta1.DynamoGraphDeployment{
			Name: "graph", Namespace: "ns",
			CreationTimestamp: metav1.NewTime(time.Unix(math.MaxInt32, 0)),
			Spec: v1beta1.DynamoGraphDeploymentSpec{
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}},
				L2:         spec,
			},
		}
		generation, _ := CreationGeneration(dgd)
		resolution := ResolveDeclaration(dgd, map[string]string{RoutingKeyLabel: "key"}, []string{"served"}, platform, generation)
		require.NotNil(t, resolution.Declaration, resolution.Message)
		file, err := RenderDeclarationFile(resolution.Declaration)
		require.NoError(t, err)

		t.Log("pool-link's rules accept it: ", file)
		require.NoError(t, parsePoolLinkDeclaration(file), file)
	}
}
