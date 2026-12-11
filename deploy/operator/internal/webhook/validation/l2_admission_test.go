// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package validation_test

import (
	"fmt"
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

// l2DGDForAdmission is the admission DSL of a DGD that declares an L2 pool:
// the shared frontend and worker graph with an empty spec.l2.
func l2DGDForAdmission(change func(*v1beta1.DynamoGraphDeployment)) *v1beta1.DynamoGraphDeployment {
	dgd := betaDGDForAdmission(nil)
	dgd.Spec.L2 = &v1beta1.L2Spec{}
	if change != nil {
		change(dgd)
	}
	return dgd
}

// D-DEP-08 (SRD MDL-12, MDL-13), D-DEP-10 (SRD MDL-14, PSA-08): admission
// refuses a second frontend and owner attempts to set operator-owned L2
// settings, flags or identity on the frontend, in both source APIs.
func l2DGDAdmissionCases(t *testing.T) []dgdAdmissionTestCase {
	t.Helper()
	const ownedGraphEnv = "DYN_L2_* variables, DYN_ENABLE_ANTHROPIC_API, DYN_ROUTER_SESSION_AFFINITY_MODE and DYN_ROUTER_SESSION_AFFINITY_TTL_SECS in spec.env reach the L2 frontend, where the operator sets them when spec.l2 is set; set affinity for a worker in its podTemplate env"
	const ownedEnv = "DYN_L2_* variables, DYN_ENABLE_ANTHROPIC_API, DYN_ROUTER_SESSION_AFFINITY_MODE and DYN_ROUTER_SESSION_AFFINITY_TTL_SECS are set by the operator on an L2 frontend"
	const ownedArgs = "--l2-* arguments, --enable-anthropic-api, --router-session-affinity-mode and --router-session-affinity-ttl-secs are set by the operator when spec.l2 is set; tune affinity with spec.l2.sessionAffinity"
	frontendSpec := field.NewPath("spec", "components").Index(0).Child("podTemplate", "spec")
	mainContainer := frontendSpec.Child("containers").Index(0)
	var tests []dgdAdmissionTestCase
	for _, alpha := range []bool{false, true} {
		rows := []dgdAdmissionTestCase{
			// Accepted declarations.
			{name: "empty declaration", deployment: l2DGDForAdmission(nil)},
			{name: "every owner field", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.L2 = &v1beta1.L2Spec{Models: []string{"a", "b"}, Weight: new(int32(0)),
					Features:        []v1beta1.L2Feature{v1beta1.L2FeatureKVAwareSelection, v1beta1.L2FeatureRenderedRequests},
					SessionAffinity: &v1beta1.L2SessionAffinitySpec{Enabled: new(true), TTLSeconds: new(int32(60))}}
			})},
			{name: "worker L2-looking settings are not the frontend's", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[1].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_L2_SEED", Value: "x:1"}}
			})},
			{name: "hand-wired frontend without spec.l2 keeps its own L2 settings", deployment: betaDGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Env = []corev1.EnvVar{{Name: "DYN_L2_POOL_CONFIG", Value: "/pool.json"}}
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Args = []string{"--l2-seed", "stargate:4433"}
			})},

			// Schema bounds.
			{name: "weight above 100", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.L2.Weight = new(int32(101))
			}), wantSchemaErr: "spec.l2.weight: Invalid value: 101: spec.l2.weight in body should be less than or equal to 100"},
			{name: "zero affinity TTL", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.L2.SessionAffinity = &v1beta1.L2SessionAffinitySpec{TTLSeconds: new(int32(0))}
			}), wantSchemaErr: "spec.l2.sessionAffinity.ttlSeconds: Invalid value: 0: spec.l2.sessionAffinity.ttlSeconds in body should be greater than or equal to 1"},

			// One DGD is one pool behind one frontend.
			{name: "second frontend", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				frontend := dgd.Spec.Components[0].DeepCopy()
				frontend.ComponentName = "frontend-b"
				dgd.Spec.Components = append(dgd.Spec.Components, *frontend)
			}), wantWebhookErrs: []string{field.Forbidden(field.NewPath("spec", "l2"), "requires exactly one frontend component, found 2").Error()}},
			{name: "no frontend", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components = dgd.Spec.Components[1:]
			}), wantWebhookErrs: []string{field.Forbidden(field.NewPath("spec", "l2"), "requires exactly one frontend component, found 0").Error()}},
			{name: "blank model name", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.L2.Models = []string{"  "}
			}), wantWebhookErrs: []string{field.Invalid(field.NewPath("spec", "l2", "models").Index(0), "  ", "must not be blank").Error()}},

			// The operator owns the frontend's L2 env, flags and identity.
			{name: "owner DYN_L2 env on the frontend", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "OK", Value: "1"}, {Name: "DYN_L2_SEED", Value: "x:1"}}
			}), wantWebhookErrs: []string{field.Forbidden(mainContainer.Child("env").Index(1).Child("name"), ownedEnv).Error()}},
			{name: "owner DYN_L2 env and affinity mode and TTL for every component", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Env = []corev1.EnvVar{{Name: "DYN_L2_POOL_CONFIG", Value: "/pool.json"}, {Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "hard"},
					{Name: "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", Value: "5"}, {Name: "DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES", Value: "100000"}}
			}), wantWebhookErrs: []string{
				field.Forbidden(field.NewPath("spec", "env").Index(0).Child("name"), ownedGraphEnv).Error(),
				field.Forbidden(field.NewPath("spec", "env").Index(1).Child("name"), ownedGraphEnv).Error(),
				field.Forbidden(field.NewPath("spec", "env").Index(2).Child("name"), ownedGraphEnv).Error(),
			}},
			{name: "owner --l2 argument and command", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				main := &dgd.Spec.Components[0].PodTemplate.Spec.Containers[0]
				main.Command = []string{"/bin/sh", "-c", "python3 -m dynamo.frontend --l2-tls-insecure"}
				main.Args = []string{"--http-port", "8000", "--l2-seed=stargate:4433"}
			}), wantWebhookErrs: []string{
				field.Forbidden(mainContainer.Child("command").Index(2), ownedArgs).Error(),
				field.Forbidden(mainContainer.Child("args").Index(2), ownedArgs).Error(),
			}},
			{name: "owner session affinity mode and TTL flags and variables", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				main := &dgd.Spec.Components[0].PodTemplate.Spec.Containers[0]
				main.Args = []string{"--router-session-affinity-mode", "hard", "--router-session-affinity-ttl-secs=60"}
				main.Env = []corev1.EnvVar{{Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "hard"}, {Name: "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", Value: "60"}}
			}), wantWebhookErrs: []string{
				field.Forbidden(mainContainer.Child("env").Index(0).Child("name"), ownedEnv).Error(),
				field.Forbidden(mainContainer.Child("env").Index(1).Child("name"), ownedEnv).Error(),
				field.Forbidden(mainContainer.Child("args").Index(0), ownedArgs).Error(),
				field.Forbidden(mainContainer.Child("args").Index(2), ownedArgs).Error(),
			}},
			{name: "owner Anthropic API switch as variable, graph variable and flags", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				main := &dgd.Spec.Components[0].PodTemplate.Spec.Containers[0]
				main.Env = []corev1.EnvVar{{Name: "DYN_ENABLE_ANTHROPIC_API", Value: "false"}}
				main.Args = []string{"--no-enable-anthropic-api", "--enable-anthropic-api=false"}
				dgd.Spec.Env = []corev1.EnvVar{{Name: "DYN_ENABLE_ANTHROPIC_API", Value: "0"}}
			}), wantWebhookErrs: []string{
				field.Forbidden(field.NewPath("spec", "env").Index(0).Child("name"), ownedGraphEnv).Error(),
				field.Forbidden(mainContainer.Child("env").Index(0).Child("name"), ownedEnv).Error(),
				field.Forbidden(mainContainer.Child("args").Index(0), ownedArgs).Error(),
				field.Forbidden(mainContainer.Child("args").Index(1), ownedArgs).Error(),
			}},
			{name: "a worker may set the Anthropic switch", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[1].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_ENABLE_ANTHROPIC_API", Value: "1"}}
			})},
			{name: "the affinity table size stays the owner's, and workers set their own affinity", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				main := &dgd.Spec.Components[0].PodTemplate.Spec.Containers[0]
				main.Args = []string{"--router-session-affinity-max-entries", "100000"}
				main.Env = []corev1.EnvVar{{Name: "DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES", Value: "100000"}}
				dgd.Spec.Env = []corev1.EnvVar{{Name: "DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES", Value: "100000"}}
				dgd.Spec.Components[1].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_ROUTER_SESSION_AFFINITY_MODE", Value: "hard"},
					{Name: "DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", Value: "60"}}
			})},
			{name: "owner identity and env aggregate", deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[0].PodTemplate.Spec.ServiceAccountName = "mine"
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_L2_TOKEN_FILE", Value: "/t"}}
			}), wantWebhookErrs: []string{
				field.Forbidden(frontendSpec.Child("serviceAccountName"), "the L2 pool identity is set by the operator when spec.l2 is set").Error(),
				field.Forbidden(mainContainer.Child("env").Index(0).Child("name"), ownedEnv).Error(),
			}},
			{name: "adding spec.l2 to a hand-wired frontend on update", oldDeployment: betaDGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_L2_SEED", Value: "x:1"}}
			}), deployment: l2DGDForAdmission(func(dgd *v1beta1.DynamoGraphDeployment) {
				dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_L2_SEED", Value: "x:1"}}
			}), wantWebhookErrs: []string{field.Forbidden(mainContainer.Child("env").Index(0).Child("name"), ownedEnv).Error()}},
		}
		for _, row := range rows {
			row.name = fmt.Sprintf("L2 alpha=%t %s", alpha, row.name)
			if alpha {
				converted := &v1alpha1.DynamoGraphDeployment{}
				require.NoError(t, converted.ConvertFrom(row.deployment.(*v1beta1.DynamoGraphDeployment)))
				row.deployment = converted
				if row.oldDeployment != nil {
					old := &v1alpha1.DynamoGraphDeployment{}
					require.NoError(t, old.ConvertFrom(row.oldDeployment.(*v1beta1.DynamoGraphDeployment)))
					row.oldDeployment = old
				}
			}
			tests = append(tests, row)
		}
	}
	return tests
}
