// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"fmt"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// RedeclarationGrace bounds how long after a re-declaration L2Routable and
// L2Coverage stay Unknown with reason Pending while no read shows a frontend
// replica a member again (the Pylon Operator's grace). Past it the
// conditions report what the frontends show.
const RedeclarationGrace = time.Minute

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): status does not report a pool as
// unroutable from readings taken before, or right after, it was declared
// again.
//
// configurationRefusalCodes are the refusal codes by which Stargate says no
// for a configuration reason (the Pylon Operator's set): conclusive on the
// first read after a re-declaration, so they end its window.
var configurationRefusalCodes = []string{RefusalNotAuthorized, RefusalRoutingKeyConflict, RefusalInvalidAnnouncement, RefusalRegistrationConflict}

// refusedForConfiguration reports whether a running Pod's known reading
// shows a configuration refusal code.
func (s Snapshot) refusedForConfiguration() bool {
	for _, pod := range s.Pods {
		for _, code := range configurationRefusalCodes {
			if pod.Running && pod.Known() && pod.Membership.Refusals[code] > 0 {
				return true
			}
		}
	}
	return false
}

// Redeclaration is a pool's latest declaration after an in-place withdrawal,
// kept by the Observer for RedeclarationGrace (Observer.OpenRedeclaration).
// While it lasts, L2Routable and L2Coverage are Unknown with reason Pending,
// which emits no event, until a read shows a frontend replica a member,
// Stargate refuses the declared generation as withdrawn or refuses the pool
// for a configuration reason, or the grace passes. A change of models,
// features or weight opens none; a withdrawal closes it, and a DGD of the
// same name created again does not inherit it (Observer.Track).
//
// Design note: the window lives in memory, as in the Pylon Operator. After
// an operator restart inside one, the conditions report what the frontends
// show.
type Redeclaration struct {
	// At is when the operator declared the pool again.
	At time.Time
	// Generation is the raised generation it declared.
	Generation uint64
}

// Conditions returns L2Routable and L2Coverage at generation (the DGD's
// metadata.generation) for a pool declared at declared, inside the window
// r, from the latest pass (observed false before one), and whether the
// window ends. A pass that shows a member, Stargate's refusal of declared
// as withdrawn, or a configuration refusal (configurationRefusalCodes) is
// reported as it is and ends the window; one whose membership is Unknown is
// reported as it is; otherwise, and before the first pass, both conditions
// are Unknown with reason Pending. The transient refusals after a
// re-declaration (`pool_withdrawn` from the old tombstone,
// `stale_incarnation`, `other` for a stream that ended) stay Pending.
func (r Redeclaration) Conditions(snapshot Snapshot, observed bool, generation int64, declared uint64) (routable, coverage metav1.Condition, closed bool) {
	why := "no read of the frontends' metrics has completed since then"
	if observed {
		routable, coverage = snapshot.Conditions(generation, declared)
		switch {
		case routable.Status == metav1.ConditionTrue, routable.Reason == v1beta1.DGDL2ReasonPoolWithdrawnByStargate, snapshot.refusedForConfiguration():
			return routable, coverage, true
		case routable.Status == metav1.ConditionUnknown:
			return routable, coverage, false
		}
		why = fmt.Sprintf("the frontend replicas have not rejoined in the latest read (%s: %s)", routable.Reason, routable.Message)
	}
	routable = metav1.Condition{Type: v1beta1.DGDConditionL2Routable, Status: metav1.ConditionUnknown, ObservedGeneration: generation,
		Reason: v1beta1.DGDL2ReasonPending, Message: fmt.Sprintf(
			"the pool was declared again at generation %d at %s; %s. L2Routable reports what the frontends show once a read shows a member, at the latest at %s",
			r.Generation, r.At.UTC().Format(time.RFC3339), why, r.At.Add(RedeclarationGrace).UTC().Format(time.RFC3339))}
	coverage = metav1.Condition{Type: v1beta1.DGDConditionL2Coverage, Status: metav1.ConditionUnknown, ObservedGeneration: generation,
		Reason: v1beta1.DGDL2ReasonPending, Message: "L2Routable is Unknown with reason " + v1beta1.DGDL2ReasonPending}
	return routable, coverage, false
}
