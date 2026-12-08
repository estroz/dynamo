// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net"
	"net/http"
	"slices"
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
// (lib/frontend/llm/src/l2/metrics.rs, `RelayMetrics`, and the metrics
// catalog). Compatibility kept: the operator reads exactly these series and
// labels, in both shapes the frontend has exported. The older shape has one
// `stargate_replicas` series per `state` and no withdrawal gauges; the newer
// one splits `state="not_member"` by a `refusal` code and adds
// `withdrawn{cause}` and `withdrawn_generation`.
const (
	// stargateReplicasMetric is a gauge per `state` (and, in the newer shape,
	// `refusal`): Stargate replicas by what they make of this frontend replica
	// (`RelayRole::status`).
	stargateReplicasMetric = "dynamo_frontend_l2_stargate_replicas"
	// withdrawnMetric is a gauge per `cause`: 1 for why the pool is withdrawn on
	// this replica, 0 for the other causes, all 0 while it is not withdrawn.
	withdrawnMetric = "dynamo_frontend_l2_withdrawn"
	// withdrawnGenerationMetric is a gauge: the generation the pool is
	// withdrawn at, in Unix milliseconds; 0 while not withdrawn, or withdrawn
	// without a generation.
	withdrawnGenerationMetric = "dynamo_frontend_l2_withdrawn_generation"
	// listedReplicasMetric is a gauge: replicas in the followed replica list,
	// present only with a discovery seed.
	listedReplicasMetric = "dynamo_frontend_l2_discovery_listed_replicas"
	memberStateLabel     = "state"
	refusalLabel         = "refusal"
	withdrawalCauseLabel = "cause"
)

// Refusal codes of a not-member Stargate replica: pool-link's
// `control::REFUSAL_CODES`, the frontend's `refusal` label values.
const (
	RefusalPoolWithdrawn        = "pool_withdrawn"
	RefusalNotAuthorized        = "not_authorized"
	RefusalRoutingKeyConflict   = "routing_key_conflict"
	RefusalStaleIncarnation     = "stale_incarnation"
	RefusalRegistrationConflict = "registration_conflict"
	RefusalInvalidAnnouncement  = "invalid_announcement"
	RefusalOther                = "other"
)

// refusalCodes is the bounded set of refusal codes the operator keeps; any
// other label value (a later frontend, or an owner's image) counts as
// RefusalOther, so a frontend cannot grow the status messages.
var refusalCodes = []string{RefusalPoolWithdrawn, RefusalNotAuthorized, RefusalRoutingKeyConflict,
	RefusalStaleIncarnation, RefusalRegistrationConflict, RefusalInvalidAnnouncement, RefusalOther}

// Withdrawal causes of a frontend replica: pool-link's `WithdrawalCause`, the
// frontend's `cause` label values.
const (
	// WithdrawalDeleted: the replica read the declaration's deletion and sent
	// `withdraw` on every stream.
	WithdrawalDeleted = "deleted"
	// WithdrawalRefused: a Stargate replica refused the announcement with
	// `pool withdrawn` (it holds a withdrawal of the declared generation); the
	// replica withdrew on its own and sent `withdraw` on its other streams.
	WithdrawalRefused = "refused"
	// WithdrawalUndeclared: the replica started without a declaration file and
	// has had none since; it announced nothing.
	WithdrawalUndeclared = "undeclared"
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
	// Refusals counts the NotMember Stargate replicas by refusal code, only
	// the codes with a non-zero count; nil when there are none, or from a
	// frontend without the `refusal` label.
	Refusals map[string]int64
	// Unresponsive: Stargate stopped answering control frames.
	Unresponsive int64
	// Listed is the replica-list size; nil with a single-replica seed.
	Listed *int64
	// Withdrawal is the replica's withdrawal; nil from a frontend without the
	// withdrawal gauges.
	Withdrawal *ReplicaWithdrawal
}

// ReplicaWithdrawal is what a frontend replica's withdrawal gauges report.
type ReplicaWithdrawal struct {
	// Cause is WithdrawalDeleted, WithdrawalRefused or WithdrawalUndeclared;
	// empty while the pool is not withdrawn on the replica.
	Cause string
	// Generation is the withdrawn generation in Unix milliseconds; 0 while
	// not withdrawn, or withdrawn without a generation.
	Generation uint64
}

// Tracked is the number of Stargate replicas the frontend replica tracks.
func (m ReplicaMembership) Tracked() int64 {
	return m.Joining + m.Member + m.NotMember + m.Unresponsive
}

// covers reports whether the replica is a member of every Stargate replica it
// tracks, and of at least as many as the replica list names. A replica whose
// list is empty covers nothing: its only tracked entry may be the list
// seed's credential refusal (pool-link's `replica-list seed` relay status,
// present only while no replica is listed), which is no Stargate replica.
func (m ReplicaMembership) covers() bool {
	if m.Member == 0 || m.Member < m.Tracked() || (m.Listed != nil && *m.Listed == 0) {
		return false
	}
	return m.Listed == nil || m.Member >= *m.Listed
}

// listsReplicas reports whether the replica dials Stargate replicas: a
// single-replica seed (no list), or a non-empty replica list.
func (m ReplicaMembership) listsReplicas() bool {
	return m.Listed == nil || *m.Listed > 0
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): the membership, the refusal codes
// and the withdrawal are read from the frontend's metrics, in both shapes.
//
// ParseMembership reads one replica's membership from a Prometheus text
// exposition. The samples of one `state` are summed, so the newer shape (one
// `not_member` series per refusal code) and the older one (one series per
// state) give the same counts; unknown states (a later frontend) are
// ignored. A body without the L2 series yields Proxy false and no error; one
// without `dynamo_frontend_l2_withdrawn` yields a nil Withdrawal.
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

	// Sum each state's samples, and the not-member ones by refusal code.
	for _, metric := range replicas.GetMetric() {
		value := int64(gaugeValue(metric))
		switch labelValue(metric, memberStateLabel) {
		case "joining":
			membership.Joining += value
		case "member":
			membership.Member += value
		case "not_member":
			membership.NotMember += value
			if code := labelValue(metric, refusalLabel); code != "" && value > 0 {
				if !slices.Contains(refusalCodes, code) {
					code = RefusalOther
				}
				if membership.Refusals == nil {
					membership.Refusals = map[string]int64{}
				}
				membership.Refusals[code] += value
			}
		case "unresponsive":
			membership.Unresponsive += value
		}
	}
	if listed, found := families[listedReplicasMetric]; found && len(listed.GetMetric()) > 0 {
		value := int64(gaugeValue(listed.GetMetric()[0]))
		membership.Listed = &value
	}

	// The withdrawal gauges, when the frontend exports them.
	withdrawn, found := families[withdrawnMetric]
	if !found {
		return membership, nil
	}
	membership.Withdrawal = &ReplicaWithdrawal{}
	for _, cause := range []string{WithdrawalDeleted, WithdrawalRefused, WithdrawalUndeclared} {
		for _, metric := range withdrawn.GetMetric() {
			if membership.Withdrawal.Cause == "" && labelValue(metric, withdrawalCauseLabel) == cause && gaugeValue(metric) == 1 {
				membership.Withdrawal.Cause = cause
			}
		}
	}
	if generation, found := families[withdrawnGenerationMetric]; found && len(generation.GetMetric()) > 0 {
		value := gaugeValue(generation.GetMetric()[0])
		if value >= 1 && value < math.MaxUint64 {
			membership.Withdrawal.Generation = uint64(value)
		}
	}
	return membership, nil
}

// labelValue returns the value of a sample's label name, empty when absent.
func labelValue(metric *dto.Metric, name string) string {
	for _, label := range metric.GetLabel() {
		if label.GetName() == name {
			return label.GetValue()
		}
	}
	return ""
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
	// Terminating is true when the Pod is being deleted.
	Terminating bool
	// Started is when the Pod's main container (the frontend) last started;
	// zero when unknown.
	Started time.Time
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
// Withdrawn reports whether the pool, declared at generation, is known to
// have left L2 after since: the pass started at least a second after since
// (metav1 times have second resolution), and every running Pod was scraped
// in this pass and has left (ReplicaMembership.Left). With no running Pod
// nothing announces the pool.
func (s Snapshot) Withdrawn(since time.Time, generation uint64) bool {
	if s.At.Before(since.Add(time.Second)) {
		return false
	}
	for _, pod := range s.Pods {
		if !pod.Running {
			continue
		}
		if !pod.Scraped || !pod.Membership.Left(generation) {
			return false
		}
	}
	return true
}

// D-DEP-13 (SRD MDL-16, PRL-02): a replica has applied the withdrawal of
// generation, read from its withdrawal gauges where it exports them.
//
// Left reports whether the replica has left the pool withdrawn at
// generation. A replica without a pool proxy has left. With the withdrawal
// gauges, the replica has left when it withdrew the pool at generation,
// because it read the deletion (`deleted`) or because a Stargate replica
// refused it as withdrawn at generation (`refused`), or when it never had a
// declaration (`undeclared`, it announced nothing). A withdrawal at an
// unknown generation (0, on either side) never counts, as in the Pylon
// Operator: the removal then waits for the bound. Without the gauges (a
// frontend from before them) it has left when it is a member of no Stargate
// replica and none counts it joining or unresponsive: a joining replica may
// still be accepted, and an unresponsive one may rejoin when Stargate answers
// again.
//
// Design note (D-DEP-13): a `refused` withdrawal at the generation counts as
// well as a `deleted` one. Stargate refuses with `pool withdrawn` only while
// it holds a withdrawal of that generation, which only a replica that read
// the deletion sends, and pool-link keeps the `refused` cause when the
// replica reads the deletion later (`RelayRole::withdraw` does nothing once
// the role is withdrawn). Requiring `deleted` would hold every pool whose
// replicas learned the withdrawal from Stargate first until the bound. A
// replica withdrawn at another generation (a lower one, after a quick
// re-declaration and removal) does not count, so such a removal waits for
// the bound.
func (m ReplicaMembership) Left(generation uint64) bool {
	switch {
	case !m.Proxy:
		return true
	case m.Withdrawal == nil:
		return m.Member == 0 && m.Joining == 0 && m.Unresponsive == 0
	}
	switch m.Withdrawal.Cause {
	case WithdrawalDeleted, WithdrawalRefused:
		return generation > 0 && m.Withdrawal.Generation == generation
	case WithdrawalUndeclared:
		return true
	}
	return false
}

// DeclarationNotAppliedGrace bounds how long after the operator wrote a
// declaration (status.l2.declaredAt) a replica that has not applied it reads
// Unknown with reason Pending, about three kubelet refreshes of a mounted
// ConfigMap. Past it, L2Routable is False with reason DeclarationNotApplied.
const DeclarationNotAppliedGrace = 3 * time.Minute

// Declared is the declaration the frontends' membership is judged against.
// The zero value is a pool that is not declared (it withdraws).
type Declared struct {
	// Generation is the declared generation; 0 while the pool withdraws.
	Generation uint64
	// At is when the operator wrote the declaration (status.l2.declaredAt).
	At time.Time
}

// D-DEP-12 (SRD MDL-15, OBS-11): a pool proxy that lists no Stargate replica
// is Pending for DeclarationNotAppliedGrace from the later of the declaration
// and its start, so a routine restart is a fresh start.
//
// ListingFrom returns when the grace for proxies that report no Stargate
// replica starts: the later of written (the declaration's time) and the
// earliest start among the running Pods, with a known reading, whose pool
// proxy runs; written when no such start is known.
func (s Snapshot) ListingFrom(written time.Time) time.Time {
	var earliest time.Time
	for _, pod := range s.Pods {
		if pod.Running && pod.Known() && pod.Membership.Proxy && !pod.Started.IsZero() && (earliest.IsZero() || pod.Started.Before(earliest)) {
			earliest = pod.Started
		}
	}
	if earliest.After(written) {
		return earliest
	}
	return written
}

// D-DEP-12 (SRD MDL-15, OBS-11): a pool proxy that reports no Stargate
// replica, or whose every tracked replica is still joining, has not reached
// Stargate yet.
//
// dialing reports whether no running Pod with a known reading counts a
// Stargate replica as anything but joining: none is a member of one, refused
// or ended by one, or unresponsive to it.
func (s Snapshot) dialing() bool {
	return s.count(func(p PodReading) bool {
		m := p.Membership
		return p.Running && p.Known() && (m.Member > 0 || m.NotMember > 0 || m.Unresponsive > 0)
	}) == 0
}

// dialingMessage describes a dialing snapshot: no Stargate replica reported,
// or how many are still joining.
func (s Snapshot) dialingMessage() string {
	var joining int64
	for _, pod := range s.Pods {
		if pod.Running && pod.Known() {
			joining += pod.Membership.Joining
		}
	}
	if joining == 0 {
		return "no frontend replica whose pool proxy runs reports a Stargate replica"
	}
	return fmt.Sprintf("the Stargate replicas the frontends track (%d) are all still joining: their poolHello is not answered", joining)
}

// configurationRefusalCodes are the refusal codes by which Stargate says no
// for a configuration reason (the Pylon Operator's set). They are
// conclusive: they end a re-declaration window and rank above Pending.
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

// D-DEP-12 (SRD MDL-15, OBS-11): after a declaration change, a replica that
// has not read the new declaration yet says nothing about it.
//
// notApplied returns the running Pods, with a known reading and not being
// deleted, whose replica has not applied the declaration of generation: its
// withdrawal gauges show it withdrawn (deleted or refused) at a lower
// generation, or started without a declaration (`undeclared`). None when
// generation is 0 (no declared generation) or from a frontend without the
// withdrawal gauges.
func (s Snapshot) notApplied(generation uint64) []string {
	var names []string
	for _, pod := range s.Pods {
		withdrawal := pod.Membership.Withdrawal
		if generation == 0 || !pod.Running || pod.Terminating || !pod.Known() || withdrawal == nil {
			continue
		}
		switch withdrawal.Cause {
		case WithdrawalUndeclared:
			names = append(names, pod.Pod)
		case WithdrawalDeleted, WithdrawalRefused:
			if withdrawal.Generation < generation {
				names = append(names, pod.Pod)
			}
		}
	}
	return names
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11), D-DEP-03 (SRD MDL-01): replicas that
// withdrew because Stargate refused the declared generation as withdrawn.
//
// refusedAt returns the running, known Pods whose replica withdrew the pool
// at generation because a Stargate replica refused it as withdrawn, by name.
// None when generation is 0 (no declared generation).
func (s Snapshot) refusedAt(generation uint64) []string {
	var names []string
	for _, pod := range s.Pods {
		withdrawal := pod.Membership.Withdrawal
		if generation != 0 && pod.Running && pod.Known() && withdrawal != nil &&
			withdrawal.Cause == WithdrawalRefused && withdrawal.Generation == generation {
			names = append(names, pod.Pod)
		}
	}
	return names
}

// RefusalMessage describes the not-member answers in every Pod's reading,
// for L2Routable and L2Accepted: by refusal code where the frontend reports
// one, the rest as without a code (a frontend from before the `refusal`
// label). Empty when no Stargate replica counts a replica as not a member.
func (s Snapshot) RefusalMessage() string {
	var notMember, coded int64
	byCode := map[string]int64{}
	for _, pod := range s.Pods {
		notMember += pod.Membership.NotMember
		for code, count := range pod.Membership.Refusals {
			byCode[code] += count
			coded += count
		}
	}
	if notMember == 0 && coded == 0 {
		return ""
	}
	parts := []string{}
	for _, code := range slices.Sorted(maps.Keys(byCode)) {
		parts = append(parts, fmt.Sprintf("%s (%d)", code, byCode[code]))
	}
	if uncoded := notMember - coded; uncoded > 0 {
		parts = append(parts, fmt.Sprintf("without a refusal code (%d)", uncoded))
	}
	return fmt.Sprintf("Stargate replicas refused %d announcements: %s", max(notMember, coded), strings.Join(parts, ", "))
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): while the owner's declaration is
// refused, during the withdrawal and after its release, the pool is not
// routable, and the conditions stay, so a refusal does not produce a Warning
// each time they reappear.
//
// NotAccepted returns L2Routable False with reason NotAccepted and L2Coverage
// False with reason NotRoutable, at generation (the DGD's
// metadata.generation). The message is neutral: the same verdict covers a
// refused or removed declaration, an object conflict and the first minutes
// of a withdrawal, while replicas may still be members.
func NotAccepted(generation int64) (routable, coverage metav1.Condition) {
	routable = metav1.Condition{Type: v1beta1.DGDConditionL2Routable, Status: metav1.ConditionFalse, ObservedGeneration: generation,
		Reason:  v1beta1.DGDL2ReasonNotAccepted,
		Message: "L2Accepted is False (see its reason): the pool is not declared, or is being withdrawn"}
	coverage = metav1.Condition{Type: v1beta1.DGDConditionL2Coverage, Status: metav1.ConditionFalse, ObservedGeneration: generation,
		Reason: v1beta1.DGDL2ReasonNotRoutable, Message: "L2Routable is False with reason " + v1beta1.DGDL2ReasonNotAccepted}
	return routable, coverage
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): L2Routable and L2Coverage from the
// Pods' membership. A failed scrape is Unknown, never "not a member", and a
// refused announcement surfaces with Stargate's refusal code.
//
// Conditions returns the L2Routable and L2Coverage conditions of s at
// generation (the DGD's metadata.generation), for the pool's declaration
// declared (zero while it is withdrawing) at now. L2Routable takes the first
// reason that applies, in the order both operators share (SDD D-DEP-12):
//   - NotAccepted (False) while the pool is not declared (declared is zero:
//     refused or removed, while it withdraws and after), whatever the
//     replicas report;
//   - PoolWithdrawnByStargate (False) when a known replica withdrew because
//     Stargate refused the declared generation as withdrawn;
//   - Member (True) when any Pod is known to be a member;
//   - NoReplicas (False) when no Pod runs;
//   - MetricsUnavailable (Unknown) while a running Pod's membership is
//     unknown, since it may be the member;
//   - NotMember (False) when a replica reports a configuration refusal code;
//   - Pending (Unknown) while a replica read in this pass has not applied
//     the declared generation, until DeclarationNotAppliedGrace after
//     declared.At (now when unknown), so the time the kubelet takes is not
//     reported as False, then DeclarationNotApplied (False);
//   - ProxyNotRunning (False) when no Pod exposes L2 series: this
//     operator's equivalent of the Pylon Operator's WaitingForUpstream, the
//     reason the SDD reports a pod whose pool proxy has not started under.
//     The frontend registers its L2 series as L2 starts, before it serves,
//     so a frontend still starting is an unreadable scrape
//     (MetricsUnavailable), and one that serves without them is not wired or
//     lacks the pool proxy;
//   - Pending (Unknown) while no replica reports a Stargate replica, or
//     every replica they track is still joining (dialing), until
//     DeclarationNotAppliedGrace after ListingFrom(declared.At), then
//     NotMember (False) naming the seed and the ingress to check;
//   - NotMember (False) otherwise.
//
// Pending is always Unknown. Messages name the refusal codes the replicas
// report. L2Coverage is Unknown while L2Routable is (Pending with Pending,
// else MetricsUnavailable), False with NotRoutable while it is False, and
// otherwise True with AllStargates when one known Pod is a member of every
// Stargate replica it tracks, Unknown with Pending while no replica lists a
// Stargate replica, else False with Partial.
func (s Snapshot) Conditions(generation int64, declared Declared, now time.Time) (routable, coverage metav1.Condition) {
	routable = s.routable(generation, declared, now)
	coverage = metav1.Condition{Type: v1beta1.DGDConditionL2Coverage, ObservedGeneration: generation}
	switch routable.Status {
	case metav1.ConditionUnknown:
		coverage.Status, coverage.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonMetricsUnavailable
		if routable.Reason == v1beta1.DGDL2ReasonPending {
			coverage.Reason = v1beta1.DGDL2ReasonPending
		}
		coverage.Message = "L2Routable is Unknown with reason " + routable.Reason
		return routable, coverage
	case metav1.ConditionFalse:
		coverage.Status, coverage.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonNotRoutable
		coverage.Message = "L2Routable is False with reason " + routable.Reason
		return routable, coverage
	}

	// D-DEP-12 (SRD MDL-15, OBS-11): with no listed Stargate replica there is
	// nothing to judge yet: Pending, never Partial, whose count could include
	// the list seed's refusal, which is no Stargate replica.
	if s.count(func(p PodReading) bool { return p.Known() && p.Membership.Proxy && p.Membership.listsReplicas() }) == 0 && s.unknown() == 0 {
		coverage.Status, coverage.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonPending
		coverage.Message = "the frontends' Stargate replica lists are empty; coverage is judged once a replica is listed"
		return routable, coverage
	}

	// Full coverage needs one known Pod that is a member everywhere it knows.
	for _, pod := range s.Pods {
		if pod.Known() && pod.Membership.covers() {
			coverage.Status, coverage.Reason = metav1.ConditionTrue, v1beta1.DGDL2ReasonAllStargates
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
	coverage.Status, coverage.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonPartial
	coverage.Message = fmt.Sprintf("no frontend replica is a member of every Stargate replica; best: %d of %d. "+
		"The frontend's metrics count Stargate replicas without naming them, so the missing ones cannot be named here; "+
		"the frontend's log names each replica's state, and Stargate's pool members name the replicas that count the pool",
		best.Member, max(best.Tracked(), ptr.Deref(best.Listed, 0)))
	return routable, coverage
}

// routable derives L2Routable.
func (s Snapshot) routable(generation int64, declared Declared, now time.Time) metav1.Condition {
	routable := metav1.Condition{Type: v1beta1.DGDConditionL2Routable, ObservedGeneration: generation}
	members := s.count(func(p PodReading) bool { return p.Known() && p.Membership.Member > 0 })
	running := s.count(func(p PodReading) bool { return p.Running })
	refusals := s.RefusalMessage()
	refused := s.refusedAt(declared.Generation)
	pending := s.notApplied(declared.Generation)
	var joining, unresponsive int64
	for _, pod := range s.Pods {
		joining += pod.Membership.Joining
		unresponsive += pod.Membership.Unresponsive
	}
	notMember := fmt.Sprintf("no frontend replica is a member of a Stargate replica (joining: %d, unresponsive: %d)", joining, unresponsive)
	if refusals != "" {
		notMember += "; " + refusals
	}
	written := declared.At
	if written.IsZero() {
		written = now
	}
	switch {
	case declared.Generation == 0:
		routable, _ = NotAccepted(generation)
		if members > 0 {
			routable.Message += fmt.Sprintf("; %d of %d running frontend replicas are still members of a Stargate replica", members, running)
		}
	case len(refused) > 0:
		// D-DEP-03 (SRD MDL-01): reported, never answered by raising the generation.
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonPoolWithdrawnByStargate
		routable.Message = fmt.Sprintf("frontend replicas %s withdrew the pool because Stargate refused generation %d as withdrawn "+
			"(it holds a withdrawal of this generation); no replica rejoins until a higher generation is declared, "+
			"which the operator does when spec.l2 is removed and, once the withdrawal finished, restored",
			strings.Join(refused, ", "), declared.Generation)
	case members > 0:
		routable.Status, routable.Reason = metav1.ConditionTrue, v1beta1.DGDL2ReasonMember
		routable.Message = fmt.Sprintf("%d of %d running frontend replicas are members of at least one Stargate replica", members, running)
		if unknown := s.unknown(); unknown > 0 {
			routable.Message += fmt.Sprintf("; the membership of %d is unknown", unknown)
		}
		if refusals != "" {
			routable.Message += "; " + refusals
		}
		if len(pending) > 0 {
			routable.Message += fmt.Sprintf("; frontend replicas %s have not applied the declaration at generation %d, written at %s",
				strings.Join(pending, ", "), declared.Generation, written.UTC().Format(time.RFC3339))
		}
	case running == 0:
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonNoReplicas
		routable.Message = "no running frontend replica"
	case s.unknown() > 0:
		routable.Status, routable.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonMetricsUnavailable
		routable.Message = s.unknownMessage()
	case s.refusedForConfiguration():
		routable.Status, routable.Reason, routable.Message = metav1.ConditionFalse, v1beta1.DGDL2ReasonNotMember, notMember
	case len(pending) > 0 && now.Before(written.Add(DeclarationNotAppliedGrace)):
		routable.Status, routable.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonPending
		routable.Message = fmt.Sprintf("frontend replicas %s have not applied the declaration at generation %d yet: they are withdrawn at an earlier generation "+
			"or started without a declaration. L2Routable is False with reason %s if they have not by %s",
			strings.Join(pending, ", "), declared.Generation, v1beta1.DGDL2ReasonDeclarationNotApplied, written.Add(DeclarationNotAppliedGrace).UTC().Format(time.RFC3339))
	case len(pending) > 0:
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonDeclarationNotApplied
		routable.Message = fmt.Sprintf("frontend replicas %s have not applied the declaration at generation %d, written at %s: they are withdrawn at an earlier generation "+
			"or started without a declaration, so the kubelet has not delivered pool.json to them. Check the Pods' volumes and events; restarting the Pods reads it again",
			strings.Join(pending, ", "), declared.Generation, written.UTC().Format(time.RFC3339))
	case s.count(func(p PodReading) bool { return p.Known() && p.Membership.Proxy }) == 0:
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonProxyNotRunning
		routable.Message = "no running frontend replica exposes L2 metrics: the pool proxy is starting, or the frontend image lacks it"
	case s.dialing() && now.Before(s.ListingFrom(written).Add(DeclarationNotAppliedGrace)):
		routable.Status, routable.Reason = metav1.ConditionUnknown, v1beta1.DGDL2ReasonPending
		routable.Message = fmt.Sprintf("%s; the pool proxy is starting or dialing. L2Routable is False with reason %s if no replica is a member by %s",
			s.dialingMessage(), v1beta1.DGDL2ReasonNotMember, s.ListingFrom(written).Add(DeclarationNotAppliedGrace).UTC().Format(time.RFC3339))
	case s.dialing():
		routable.Status, routable.Reason = metav1.ConditionFalse, v1beta1.DGDL2ReasonNotMember
		routable.Message = fmt.Sprintf("%s %s after %s (the later of the declaration and the earliest frontend start): "+
			"check the L2 seed (DYN_L2_DISCOVERY_SEED or DYN_L2_SEED in the operator's l2 configuration) and that Stargate's ingress is reachable from the frontend Pods",
			s.dialingMessage(), DeclarationNotAppliedGrace, s.ListingFrom(written).UTC().Format(time.RFC3339))
	default:
		routable.Status, routable.Reason, routable.Message = metav1.ConditionFalse, v1beta1.DGDL2ReasonNotMember, notMember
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
