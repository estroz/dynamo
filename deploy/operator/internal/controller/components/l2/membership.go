// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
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
	"k8s.io/apimachinery/pkg/types"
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
	// Proxy is false when the replica exposes no L2 series: its pool proxy
	// is not started (starting up, or an image without it).
	Proxy bool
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

// Tracked is the number of Stargate replicas the frontend replica tracks.
func (m ReplicaMembership) Tracked() int64 {
	return m.Joining + m.Member + m.NotMember + m.Unresponsive
}

// covers reports whether the replica is a member of every Stargate replica it
// tracks, and of at least as many as the replica list names.
func (m ReplicaMembership) covers() bool {
	if m.Member == 0 || m.Member < m.Tracked() {
		return false
	}
	return m.Listed == nil || m.Member >= *m.Listed
}

// ParseMembership reads one replica's membership from a Prometheus text
// exposition. A body without the L2 series yields Proxy false and no error.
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
	membership.Proxy = true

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

const (
	// ScrapeTimeout bounds one Pod's metrics request.
	ScrapeTimeout = 2 * time.Second
	// MaxScrapeBytes caps a metrics body. A frontend's whole exposition is a
	// few hundred KiB; a larger body is refused unparsed.
	MaxScrapeBytes = 4 << 20
)

// ErrScrapeTooLarge is the error of a metrics body over MaxScrapeBytes.
var ErrScrapeTooLarge = errors.New("metrics body exceeds the scrape cap")

// scrapeClient is shared by all scrapes, so connections are pooled. It
// follows no redirect: the frontend image is the owner's, and a redirect
// would send the operator's request anywhere in the cluster.
var scrapeClient = &http.Client{
	Timeout:       ScrapeTimeout,
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

// D-DEP-12 (SRD MDL-15, OBS-11): membership is read from the frontends' own
// metrics over HTTP, the way the Pylon Operator scrapes Pylon. The frontend
// image is the owner's, so the read is bounded in time and size and follows
// no redirect.
//
// ScrapeFrontendMembership GETs `/metrics` from the frontend's HTTP port (the
// main container's `http` port, else 8000) at the Pod IP. A body over
// MaxScrapeBytes, a redirect or any status other than 200 is a failed scrape.
// pod must not be nil and must have a Pod IP.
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
	return scrapeEndpoint(ctx, scrapeClient, pod.Name, endpoint)
}

// scrapeEndpoint reads and parses one bounded metrics body from endpoint.
func scrapeEndpoint(ctx context.Context, client *http.Client, pod, endpoint string) (ReplicaMembership, error) {
	ctx, cancel := context.WithTimeout(ctx, ScrapeTimeout)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return ReplicaMembership{}, fmt.Errorf("create metrics request for frontend Pod %s: %w", pod, err)
	}
	response, err := client.Do(request)
	if err != nil {
		return ReplicaMembership{}, fmt.Errorf("read metrics of frontend Pod %s: %w", pod, err)
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		return ReplicaMembership{}, fmt.Errorf("metrics of frontend Pod %s: HTTP %d", pod, response.StatusCode)
	}

	// Read at most one byte past the cap, so an oversized body is refused unparsed.
	body, err := io.ReadAll(io.LimitReader(response.Body, MaxScrapeBytes+1))
	if err != nil {
		return ReplicaMembership{}, fmt.Errorf("read metrics of frontend Pod %s: %w", pod, err)
	}
	if len(body) > MaxScrapeBytes {
		return ReplicaMembership{}, fmt.Errorf("metrics of frontend Pod %s: %w (%d bytes)", pod, ErrScrapeTooLarge, MaxScrapeBytes)
	}
	return ParseMembership(pod, bytes.NewReader(body))
}

// PodReading is one owned frontend Pod in an observation pass.
type PodReading struct {
	// Pod is the Pod's name.
	Pod string
	// UID identifies the Pod across passes.
	UID types.UID
	// Running is true in phase Running with a Pod IP; only running Pods are scraped.
	Running bool
	// Scraped is true when the Pod's metrics were read in this pass.
	Scraped bool
	// Reused is true when this pass's scrape failed and Membership is the
	// Pod's last good reading, at most the observer's reuse window old.
	Reused bool
	// Membership is what the Pod reported; zero when unknown.
	Membership ReplicaMembership
}

// Known reports whether the Pod's membership is known, from this pass or a
// recent one.
func (p PodReading) Known() bool {
	return p.Scraped || p.Reused
}

// Snapshot is the L2 membership of one DGD's owned frontend Pods at one pass.
type Snapshot struct {
	// At is when the pass started.
	At time.Time
	// Pods are the owned frontend Pods not in a terminal phase, sorted by name.
	Pods []PodReading
}

// count returns the number of Pods matching match.
func (s Snapshot) count(match func(PodReading) bool) int {
	n := 0
	for _, pod := range s.Pods {
		if match(pod) {
			n++
		}
	}
	return n
}

// unknown is the number of running Pods whose membership is unknown.
func (s Snapshot) unknown() int {
	return s.count(func(p PodReading) bool { return p.Running && !p.Known() })
}

// D-DEP-13 (SRD MDL-16, PRL-02), D-DEP-12 (SRD MDL-15): removal waits for
// positive evidence: an earlier reading never proves a Pod left.
//
// Withdrawn reports whether the pool is known to have left L2 after since:
// the pass started at least a second after since (metav1 times have second
// resolution), and every running Pod was scraped in this pass and has left:
// it runs no pool proxy, or it is a member of no Stargate replica and none
// counts it joining or unresponsive. A joining replica may still be accepted,
// and an unresponsive one may rejoin when Stargate answers again, so neither
// is evidence of a withdrawal. With no running Pod nothing announces the pool.
//
// Design note: "a member of none" stands in for the frontend's withdrawn
// generation (D-DEP-12), which the operator will read once the frontend
// exports it.
func (s Snapshot) Withdrawn(since time.Time) bool {
	if s.At.Before(since.Add(time.Second)) {
		return false
	}
	for _, pod := range s.Pods {
		if !pod.Running {
			continue
		}
		if !pod.Scraped {
			return false
		}
		membership := pod.Membership
		if membership.Proxy && (membership.Member > 0 || membership.Joining > 0 || membership.Unresponsive > 0) {
			return false
		}
	}
	return true
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): L2Routable and L2Coverage from the
// Pods' membership. A failed scrape is Unknown, never "not a member".
//
// Design note: the frontend's metrics count refusals (`not_member`) but carry
// no reason; Stargate's refusal reason is only in the frontend's log (the
// `NotMember { reason }` state), so the condition message points there.
//
// Conditions returns the L2Routable and L2Coverage conditions of s at
// generation, in this order of reasons: Member when any Pod is known to be a
// member; NoReplicas when no Pod runs; MetricsUnavailable (Unknown) while a
// running Pod's membership is unknown, since it may be the member;
// ProxyNotRunning when no Pod exposes L2 series; NotMember otherwise.
// Coverage is Unknown while routability is, False with NotRoutable while it
// is False, and otherwise True when one known Pod is a member of every
// Stargate replica it tracks.
func (s Snapshot) Conditions(generation int64) (routable, coverage metav1.Condition) {
	routable = s.routable(generation)
	coverage = metav1.Condition{Type: v1beta1.DGDConditionL2Coverage, ObservedGeneration: generation}
	switch routable.Status {
	case metav1.ConditionUnknown:
		coverage.Status, coverage.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonMetricsUnavailable
		coverage.Message = "L2Routable is Unknown with reason " + routable.Reason
		return routable, coverage
	case metav1.ConditionFalse:
		coverage.Status, coverage.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonNotRoutable
		coverage.Message = "L2Routable is False with reason " + routable.Reason
		return routable, coverage
	}

	// Full coverage needs one known Pod that is a member everywhere it knows.
	for _, pod := range s.Pods {
		if pod.Known() && pod.Membership.covers() {
			coverage.Status, coverage.Reason = metav1.ConditionTrue, v1beta1.DGDL2ReasonFullCoverage
			coverage.Message = fmt.Sprintf("frontend replica %s is a member of all %d Stargate replicas", pod.Pod, pod.Membership.Member)
			return routable, coverage
		}
	}
	if s.unknown() > 0 {
		coverage.Status, coverage.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonMetricsUnavailable
		coverage.Message = "no known frontend replica is a member of every Stargate replica; " + s.unknownMessage()
		return routable, coverage
	}
	best := ReplicaMembership{}
	for _, pod := range s.Pods {
		if pod.Membership.Member > best.Member {
			best = pod.Membership
		}
	}
	coverage.Status, coverage.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonPartialCoverage
	coverage.Message = fmt.Sprintf("no frontend replica is a member of every Stargate replica; best: %d of %d", best.Member, max(best.Tracked(), ptr.Deref(best.Listed, 0)))
	return routable, coverage
}

// routable derives L2Routable.
func (s Snapshot) routable(generation int64) metav1.Condition {
	routable := metav1.Condition{Type: v1beta1.DGDConditionL2Routable, ObservedGeneration: generation}
	members := s.count(func(p PodReading) bool { return p.Known() && p.Membership.Member > 0 })
	running := s.count(func(p PodReading) bool { return p.Running })
	switch {
	case members > 0:
		routable.Status, routable.Reason = metav1.ConditionTrue, v1beta1.DGDL2ReasonMember
		routable.Message = fmt.Sprintf("%d of %d running frontend replicas are members of at least one Stargate replica", members, running)
		if unknown := s.unknown(); unknown > 0 {
			routable.Message += fmt.Sprintf("; the membership of %d is unknown", unknown)
		}
	case running == 0:
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonNoReplicas
		routable.Message = "no running frontend replica"
	case s.unknown() > 0:
		routable.Status, routable.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonMetricsUnavailable
		routable.Message = s.unknownMessage()
	case s.count(func(p PodReading) bool { return p.Known() && p.Membership.Proxy }) == 0:
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonProxyNotRunning
		routable.Message = "no running frontend replica exposes L2 metrics: the pool proxy is starting, or the frontend image lacks it"
	default:
		var joining, refused, unresponsive int64
		for _, pod := range s.Pods {
			joining += pod.Membership.Joining
			refused += pod.Membership.NotMember
			unresponsive += pod.Membership.Unresponsive
		}
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonNotMember
		routable.Message = fmt.Sprintf(
			"no frontend replica is a member of a Stargate replica (joining: %d, refused or ended: %d, unresponsive: %d); Stargate's refusal reason is in the frontend log",
			joining, refused, unresponsive)
	}
	return routable
}

// unknownMessage explains running Pods whose membership is unknown.
func (s Snapshot) unknownMessage() string {
	var names []string
	for _, pod := range s.Pods {
		if pod.Running && !pod.Known() {
			names = append(names, pod.Pod)
		}
	}
	return fmt.Sprintf("the metrics of %d of %d running frontend replicas (%s) could not be read for several intervals, so their L2 membership is unknown; "+
		"check that the operator can reach the frontend's HTTP port (for example a NetworkPolicy)",
		len(names), s.count(func(p PodReading) bool { return p.Running }), strings.Join(names, ", "))
}
