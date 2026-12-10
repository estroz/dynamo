// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package poolrelay

import (
	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
)

// D-PRL-09 (SRD PRL-01, PRL-03): the L2 pool relay watches the same sources
// as Pool Relay, so the DGD controller's L2 reconciler uses Pool Relay's own
// rules instead of a copy that could drift. These two entry points expose them
// unchanged.

// SupportsPodDiscovery reports whether every worker and frontend of dgd uses
// Kubernetes pod-mode discovery, as Pool Relay requires of its source. dgd
// must not be nil; it is not mutated.
func SupportsPodDiscovery(dgd *v1beta1.DynamoGraphDeployment, defaultBackend configv1alpha1.DiscoveryBackend) (bool, error) {
	return supportsPodDiscovery(dgd, defaultBackend)
}

// SourceNamespaces returns the sorted, distinct Dynamo namespaces of dgd's
// worker components: the status-reported runtime namespace of a component,
// else the namespace it derives. dgd must not be nil; it is not mutated.
func SourceNamespaces(dgd *v1beta1.DynamoGraphDeployment) []string {
	return sourceNamespaces(dgd)
}
