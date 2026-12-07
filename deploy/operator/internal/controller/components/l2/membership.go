// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
)

// Metric names and labels of the frontend's L2 collector
// (lib/frontend/llm/src/l2/metrics.rs, `RelayMetrics`). Compatibility kept:
// the operator reads exactly these series and labels.
const (
	// stargateReplicasMetric is a gauge per `state`: Stargate replicas by what
	// they make of this frontend replica (`RelayRole::status`).
	stargateReplicasMetric = "dynamo_frontend_l2_stargate_replicas"
	// listedReplicasMetric is a gauge: replicas in the followed replica list,
	// present only with a discovery seed.
	listedReplicasMetric = "dynamo_frontend_l2_discovery_listed_replicas"
	memberStateLabel     = "state"
)

// ReplicaMembership is one frontend replica's L2 membership, read from its
// metrics. Each count is a number of Stargate replicas.
type ReplicaMembership struct {
	// Pod is the frontend Pod's name.
	Pod string
	// Running is false when the replica exposes no L2 series: L2 is not
	// started in it (starting up, or not wired).
	Running bool
	// Joining: `poolHello` sent, not answered yet.
	Joining int64
	// Member: Stargate accepted the announcement and routes to this replica.
	Member int64
	// NotMember: refused, the control stream ended, or `pool withdrawn`.
	NotMember int64
	// Unresponsive: Stargate stopped answering control frames.
	Unresponsive int64
	// Listed is the replica-list size; nil with a single-replica seed.
	Listed *int64
}

// Known is the number of Stargate replicas the frontend replica tracks.
func (m ReplicaMembership) Known() int64 {
	return m.Joining + m.Member + m.NotMember + m.Unresponsive
}

// covers reports whether the replica is a member of every Stargate replica it
// knows of, and of at least as many as the replica list names.
func (m ReplicaMembership) covers() bool {
	if m.Member == 0 || m.Member < m.Known() {
		return false
	}
	return m.Listed == nil || m.Member >= *m.Listed
}

// ParseMembership reads one replica's membership from a Prometheus text
// exposition. A body without the L2 series yields Running false and no error.
func ParseMembership(pod string, body io.Reader) (ReplicaMembership, error) {
	parser := expfmt.NewTextParser(model.UTF8Validation)
	families, err := parser.TextToMetricFamilies(body)
	if err != nil {
		return ReplicaMembership{}, fmt.Errorf("parse metrics of frontend Pod %s: %w", pod, err)
	}
	membership := ReplicaMembership{Pod: pod}
	replicas, found := families[stargateReplicasMetric]
	if !found {
		return membership, nil
	}
	membership.Running = true

	// One gauge per member state; unknown states (a later frontend) are ignored.
	for _, metric := range replicas.GetMetric() {
		value := int64(gaugeValue(metric))
		for _, label := range metric.GetLabel() {
			if label.GetName() != memberStateLabel {
				continue
			}
			switch label.GetValue() {
			case "joining":
				membership.Joining = value
			case "member":
				membership.Member = value
			case "not_member":
				membership.NotMember = value
			case "unresponsive":
				membership.Unresponsive = value
			}
		}
	}
	if listed, found := families[listedReplicasMetric]; found && len(listed.GetMetric()) > 0 {
		value := int64(gaugeValue(listed.GetMetric()[0]))
		membership.Listed = &value
	}
	return membership, nil
}

// gaugeValue returns a gauge or untyped sample's value.
func gaugeValue(metric *dto.Metric) float64 {
	if metric.GetGauge() != nil {
		return metric.GetGauge().GetValue()
	}
	return metric.GetUntyped().GetValue()
}

// MembershipScraper reads one running frontend Pod's L2 membership. The
// production scraper is ScrapeFrontendMembership; tests supply a fake through
// the same controller option.
type MembershipScraper func(ctx context.Context, pod *corev1.Pod) (ReplicaMembership, error)

// scrapeTimeout bounds one Pod's metrics request.
const scrapeTimeout = 3 * time.Second

// scrapeClient is shared by all scrapes, so connections are pooled.
var scrapeClient = &http.Client{Timeout: scrapeTimeout}

// D-DEP-12 (SRD MDL-15, OBS-11): membership is read from the frontends' own
// metrics over HTTP, the way the Pylon Operator scrapes Pylon.
//
// ScrapeFrontendMembership GETs `/metrics` from the frontend's HTTP port (the
// main container's `http` port, else 8000) at the Pod IP. pod must not be nil
// and must have a Pod IP.
func ScrapeFrontendMembership(ctx context.Context, pod *corev1.Pod) (ReplicaMembership, error) {
	port := int32(commonconsts.DynamoServicePort)
	for _, container := range pod.Spec.Containers {
		if container.Name != commonconsts.MainContainerName {
			continue
		}
		for _, containerPort := range container.Ports {
			if containerPort.Name == commonconsts.DynamoContainerPortName {
				port = containerPort.ContainerPort
			}
		}
	}
	endpoint := "http://" + net.JoinHostPort(pod.Status.PodIP, strconv.Itoa(int(port))) + "/metrics"

	// One bounded GET; the caller treats any failure as an unknown membership.
	ctx, cancel := context.WithTimeout(ctx, scrapeTimeout)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return ReplicaMembership{}, fmt.Errorf("create metrics request for frontend Pod %s: %w", pod.Name, err)
	}
	response, err := scrapeClient.Do(request)
	if err != nil {
		return ReplicaMembership{}, fmt.Errorf("read metrics of frontend Pod %s: %w", pod.Name, err)
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		return ReplicaMembership{}, fmt.Errorf("metrics of frontend Pod %s: HTTP %d", pod.Name, response.StatusCode)
	}
	return ParseMembership(pod.Name, response.Body)
}

// Observation is the membership of a frontend's running replicas at one
// reconcile.
type Observation struct {
	// Replicas are the replicas whose metrics were read, sorted by Pod name.
	Replicas []ReplicaMembership
	// Unreadable names the running replicas whose metrics could not be read.
	Unreadable []string
}

// NewObservation sorts replicas and unreadable by Pod name; it takes ownership
// of both slices.
func NewObservation(replicas []ReplicaMembership, unreadable []string) Observation {
	sort.Slice(replicas, func(i, j int) bool { return replicas[i].Pod < replicas[j].Pod })
	sort.Strings(unreadable)
	return Observation{Replicas: replicas, Unreadable: unreadable}
}

// AnyMember reports whether any read replica is a member of a Stargate replica.
func (o Observation) AnyMember() bool {
	for _, replica := range o.Replicas {
		if replica.Member > 0 {
			return true
		}
	}
	return false
}

// D-DEP-13 (SRD MDL-16, PRL-02): a pool is withdrawn when no replica is a
// member anywhere and every running replica was read.
//
// Withdrawn reports whether the pool is known to have left L2: every running
// replica's metrics were read and none is a member of any Stargate replica.
// With no running replica the pool has nothing announcing it.
func (o Observation) Withdrawn() bool {
	return len(o.Unreadable) == 0 && !o.AnyMember()
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): L2Routable and L2Coverage from the
// replicas' membership.
//
// Design note: the frontend's metrics count refusals (`not_member`) but carry
// no reason; Stargate's refusal reason is only in the frontend's log (the
// `NotMember { reason }` state), so the condition message points there.
//
// Conditions returns the L2Routable and L2Coverage conditions of o at
// generation.
func (o Observation) Conditions(generation int64) (routable, coverage metav1.Condition) {
	routable = metav1.Condition{Type: v1beta1.DGDConditionL2Routable, Status: metav1.ConditionFalse, ObservedGeneration: generation}
	coverage = metav1.Condition{Type: v1beta1.DGDConditionL2Coverage, Status: metav1.ConditionFalse, ObservedGeneration: generation}
	unreadable := ""
	if len(o.Unreadable) > 0 {
		unreadable = fmt.Sprintf("; metrics unreadable from %s", strings.Join(o.Unreadable, ", "))
	}

	// Without any readable replica there is nothing to judge membership by.
	running := 0
	for _, replica := range o.Replicas {
		if replica.Running {
			running++
		}
	}
	switch {
	case len(o.Replicas) == 0 && len(o.Unreadable) == 0:
		routable.Reason, routable.Message = v1beta1.DGDL2ReasonNoReplicas, "no running frontend replica"
		coverage.Reason, coverage.Message = routable.Reason, routable.Message
		return routable, coverage
	case running == 0:
		routable.Reason = v1beta1.DGDL2ReasonMetricsUnavailable
		routable.Message = "no running frontend replica exposes L2 metrics yet" + unreadable
		coverage.Reason, coverage.Message = routable.Reason, routable.Message
		return routable, coverage
	}

	// Routable: some replica is a member somewhere.
	members, joining, refused, unresponsive := 0, int64(0), int64(0), int64(0)
	for _, replica := range o.Replicas {
		if replica.Member > 0 {
			members++
		}
		joining += replica.Joining
		refused += replica.NotMember
		unresponsive += replica.Unresponsive
	}
	if members > 0 {
		routable.Status, routable.Reason = metav1.ConditionTrue, v1beta1.DGDL2ReasonMember
		routable.Message = fmt.Sprintf("%d of %d frontend replicas are members of at least one Stargate replica%s", members, running, unreadable)
	} else {
		routable.Reason = v1beta1.DGDL2ReasonNotMember
		routable.Message = fmt.Sprintf(
			"no frontend replica is a member of a Stargate replica (joining: %d, refused or ended: %d, unresponsive: %d); Stargate's refusal reason is in the frontend log%s",
			joining, refused, unresponsive, unreadable)
	}

	// Coverage: some replica is a member of every Stargate replica it knows.
	for _, replica := range o.Replicas {
		if replica.covers() {
			coverage.Status, coverage.Reason = metav1.ConditionTrue, v1beta1.DGDL2ReasonFullCoverage
			coverage.Message = fmt.Sprintf("frontend replica %s is a member of all %d Stargate replicas", replica.Pod, replica.Member)
			return routable, coverage
		}
	}
	best := ReplicaMembership{}
	for _, replica := range o.Replicas {
		if replica.Member > best.Member {
			best = replica
		}
	}
	coverage.Reason = v1beta1.DGDL2ReasonPartialCoverage
	coverage.Message = fmt.Sprintf("no frontend replica is a member of every Stargate replica; best: %d of %d", best.Member, max(best.Known(), ptr.Deref(best.Listed, 0)))
	return routable, coverage
}
