// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"slices"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
)

// featureOrder is pool-link's `Feature::ALL` order, the order declared
// features are written in so the file is stable.
var featureOrder = []v1beta1.L2Feature{
	v1beta1.L2FeatureKVAwareSelection,
	v1beta1.L2FeatureTokenInput,
	v1beta1.L2FeatureMidStreamMigration,
	v1beta1.L2FeatureStatefulResponses,
	v1beta1.L2FeatureRenderedRequests,
}

// D-DEP-16 (SRD BKD-05): what the components support, a static table for the
// one backend kind this operator declares.
//
// supportedFeatures are the features the Dynamo frontend supports as a pool
// proxy:
//   - kv_aware_selection: Stargate places by the conversation key and the
//     frontend steers the session to a worker (D-SG-12, D-PXY-08).
//   - token_input: the frontend accepts `nvext.token_data`.
//
// Not supported: stateful_responses (the frontend refuses
// `previous_response_id`), mid_stream_migration and rendered_requests (P2).
//
// Design note: D-DEP-16 derives support from backend kind and component
// versions. Every frontend image that has the L2 pool proxy supports the same
// set today, so the table has no version gates yet; a later frontend that adds
// a feature adds a runtime-version gate here.
var supportedFeatures = []v1beta1.L2Feature{
	v1beta1.L2FeatureKVAwareSelection,
	v1beta1.L2FeatureTokenInput,
}

const (
	droppedNotSupported = "not supported by the dynamo backend"
	droppedNotAllowed   = "not allowed by the platform"
)

// resolveFeatures returns the features to declare, in pool-link order, and the
// requested features that are dropped with why. requested is the owner's
// spec.l2.features and allowed the platform allow-list; neither is mutated.
func resolveFeatures(requested []v1beta1.L2Feature, allowed []string) ([]string, []DroppedFeature) {
	var declared []string
	var dropped []DroppedFeature
	for _, feature := range featureOrder {
		if !slices.Contains(requested, feature) {
			continue
		}
		switch {
		case !slices.Contains(supportedFeatures, feature):
			dropped = append(dropped, DroppedFeature{Feature: feature, Reason: droppedNotSupported})
		case !slices.Contains(allowed, string(feature)):
			dropped = append(dropped, DroppedFeature{Feature: feature, Reason: droppedNotAllowed})
		default:
			declared = append(declared, string(feature))
		}
	}
	return declared, dropped
}
