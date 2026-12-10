// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package v1alpha1

import (
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// D-DEP-08 (SRD MDL-12), D-PRL-02 (SRD PRL-02): spec.l2 and status.l2 are the
// same types in both versions and convert natively, with no preservation
// payload, in both directions.
func TestL2NativeConversion(t *testing.T) {
	for _, test := range []struct {
		name   string
		spec   *v1beta1.L2Spec
		status *v1beta1.L2Status
	}{
		{name: "absent"},
		{name: "empty declares the served model", spec: &v1beta1.L2Spec{}, status: &v1beta1.L2Status{PoolID: "cluster-a/ns/graph-l2", RoutingKey: "function-7", Generation: 1796119200000,
			FeedCertificate: true, DeclaredAt: new(metav1.NewTime(time.Date(2026, 12, 6, 9, 0, 0, 0, time.UTC)))}},
		{name: "withdrawn in place keeps its pool ID, generation and declaration time", status: &v1beta1.L2Status{PoolID: "ns/graph-l2", Generation: 1796119200000,
			WithdrawnAt: new(metav1.NewTime(time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC))),
			DeclaredAt:  new(metav1.NewTime(time.Date(2026, 12, 6, 9, 0, 0, 0, time.UTC)))}},
		{name: "every owner field including explicit zero weight", spec: &v1beta1.L2Spec{
			Models:          []string{"b", "a"},
			Features:        []v1beta1.L2Feature{v1beta1.L2FeatureTokenInput, v1beta1.L2FeatureKVAwareSelection},
			Weight:          new(int32(0)),
			SessionAffinity: &v1beta1.L2SessionAffinitySpec{Enabled: new(false), TTLSeconds: new(int32(60))},
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Own one hub DGD carrying the L2 declaration")
			hub := &v1beta1.DynamoGraphDeployment{Spec: v1beta1.DynamoGraphDeploymentSpec{
				Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{ComponentName: "frontend", ComponentType: v1beta1.ComponentTypeFrontend}},
				L2:         test.spec,
			}, Status: v1beta1.DynamoGraphDeploymentStatus{L2: test.status}}
			original := hub.DeepCopy()

			t.Log("Convert natively to alpha without hiding spec.l2 in annotations or changing the source")
			alpha := &DynamoGraphDeployment{}
			require.NoError(t, alpha.ConvertFrom(hub))
			require.Equal(t, test.spec, alpha.Spec.L2)
			require.Equal(t, test.status, alpha.Status.L2)
			require.Empty(t, alpha.Annotations)
			require.Equal(t, original, hub)

			t.Log("Round-trip back to the hub")
			roundTripped := &v1beta1.DynamoGraphDeployment{}
			require.NoError(t, alpha.ConvertTo(roundTripped))
			require.Equal(t, test.spec, roundTripped.Spec.L2)
			require.Equal(t, test.status, roundTripped.Status.L2)

			t.Log("Live alpha removal clears the hub field, including in a reused destination")
			alpha.Spec.L2 = nil
			alpha.Status.L2 = nil
			require.NoError(t, alpha.ConvertTo(roundTripped))
			require.Nil(t, roundTripped.Spec.L2)
			require.Nil(t, roundTripped.Status.L2)
		})
	}
}
