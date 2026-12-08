// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// frontendL2Metrics is an exposition in the older shape of the frontend's
// `RelayMetrics` collector (lib/frontend/llm/src/l2/metrics.rs): one series
// per state, no refusal code and no withdrawal gauges, with neighbouring
// frontend series around it.
const frontendL2Metrics = `# HELP dynamo_frontend_requests_total Total requests
# TYPE dynamo_frontend_requests_total counter
dynamo_frontend_requests_total{model="m"} 12
# HELP dynamo_frontend_l2_stargate_replicas Stargate replicas by what they make of this L2 pool proxy replica
# TYPE dynamo_frontend_l2_stargate_replicas gauge
dynamo_frontend_l2_stargate_replicas{state="joining"} 1
dynamo_frontend_l2_stargate_replicas{state="member"} 2
dynamo_frontend_l2_stargate_replicas{state="not_member"} 3
dynamo_frontend_l2_stargate_replicas{state="unresponsive"} 4
# HELP dynamo_frontend_l2_discovery_listed_replicas Stargate replicas in the followed L2 replica list
# TYPE dynamo_frontend_l2_discovery_listed_replicas gauge
dynamo_frontend_l2_discovery_listed_replicas 10
`

// frontendL2MetricsWithRefusals is an exposition in the newer shape of the
// frontend's `RelayMetrics` collector (lib/frontend/llm/src/l2/metrics.rs at
// l2/frontend-2): ten `stargate_replicas` series, `not_member` once per
// refusal code, and the withdrawal gauges, all present from the start. The
// replica is a member of one Stargate replica, refused by two for a routing
// key conflict and by one for another reason, and not withdrawn.
const frontendL2MetricsWithRefusals = `# HELP dynamo_frontend_l2_stargate_replicas Stargate replicas by what they make of this L2 pool proxy replica, and why not a member
# TYPE dynamo_frontend_l2_stargate_replicas gauge
dynamo_frontend_l2_stargate_replicas{refusal="",state="joining"} 0
dynamo_frontend_l2_stargate_replicas{refusal="",state="member"} 1
dynamo_frontend_l2_stargate_replicas{refusal="",state="unresponsive"} 0
dynamo_frontend_l2_stargate_replicas{refusal="invalid_announcement",state="not_member"} 0
dynamo_frontend_l2_stargate_replicas{refusal="not_authorized",state="not_member"} 0
dynamo_frontend_l2_stargate_replicas{refusal="other",state="not_member"} 1
dynamo_frontend_l2_stargate_replicas{refusal="pool_withdrawn",state="not_member"} 0
dynamo_frontend_l2_stargate_replicas{refusal="registration_conflict",state="not_member"} 0
dynamo_frontend_l2_stargate_replicas{refusal="routing_key_conflict",state="not_member"} 2
dynamo_frontend_l2_stargate_replicas{refusal="stale_incarnation",state="not_member"} 0
# HELP dynamo_frontend_l2_withdrawn Why the L2 pool is withdrawn on this pool proxy replica: 1 for the current cause, 0 for the others; all 0 while it is not withdrawn
# TYPE dynamo_frontend_l2_withdrawn gauge
dynamo_frontend_l2_withdrawn{cause="deleted"} 0
dynamo_frontend_l2_withdrawn{cause="refused"} 0
dynamo_frontend_l2_withdrawn{cause="undeclared"} 0
# HELP dynamo_frontend_l2_withdrawn_generation The declaration generation the L2 pool is withdrawn at on this pool proxy replica; 0 while it is not withdrawn, or withdrawn without a generation
# TYPE dynamo_frontend_l2_withdrawn_generation gauge
dynamo_frontend_l2_withdrawn_generation 0
`

// frontendL2MetricsWithdrawn is the newer shape for a replica that read the
// declaration's deletion and withdrew generation 1796119200000: every Stargate
// replica now answers `pool withdrawn`.
const frontendL2MetricsWithdrawn = `# TYPE dynamo_frontend_l2_stargate_replicas gauge
dynamo_frontend_l2_stargate_replicas{refusal="",state="joining"} 0
dynamo_frontend_l2_stargate_replicas{refusal="",state="member"} 0
dynamo_frontend_l2_stargate_replicas{refusal="",state="unresponsive"} 0
dynamo_frontend_l2_stargate_replicas{refusal="other",state="not_member"} 0
dynamo_frontend_l2_stargate_replicas{refusal="pool_withdrawn",state="not_member"} 3
# TYPE dynamo_frontend_l2_withdrawn gauge
dynamo_frontend_l2_withdrawn{cause="deleted"} 1
dynamo_frontend_l2_withdrawn{cause="refused"} 0
dynamo_frontend_l2_withdrawn{cause="undeclared"} 0
# TYPE dynamo_frontend_l2_withdrawn_generation gauge
dynamo_frontend_l2_withdrawn_generation 1.7961192e+12
`

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): the frontend's membership, refusal
// codes and withdrawal are read by their exact names and labels, in both
// shapes the frontend has exported; a state's samples are summed.
func TestParseMembership(t *testing.T) {
	for _, test := range []struct {
		name    string
		body    string
		want    ReplicaMembership
		wantErr bool
	}{
		{name: "older shape: one series per state, no refusal code, no withdrawal gauges", body: frontendL2Metrics,
			want: ReplicaMembership{Pod: "frontend-0", Proxy: true, Joining: 1, Member: 2, NotMember: 3, Unresponsive: 4, Listed: new(int64(10))}},
		{name: "newer shape: not-member summed over its refusal codes, not withdrawn", body: frontendL2MetricsWithRefusals,
			want: ReplicaMembership{Pod: "frontend-0", Proxy: true, Member: 1, NotMember: 3,
				Refusals: map[string]int64{RefusalRoutingKeyConflict: 2, RefusalOther: 1}, Withdrawal: &ReplicaWithdrawal{}}},
		{name: "newer shape: withdrawn after reading the deletion, at its generation", body: frontendL2MetricsWithdrawn,
			want: ReplicaMembership{Pod: "frontend-0", Proxy: true, NotMember: 3, Refusals: map[string]int64{RefusalPoolWithdrawn: 3},
				Withdrawal: &ReplicaWithdrawal{Cause: WithdrawalDeleted, Generation: 1796119200000}}},
		{name: "newer shape: an unknown refusal code counts as other, an unknown cause is no withdrawal", body: `# TYPE dynamo_frontend_l2_stargate_replicas gauge
dynamo_frontend_l2_stargate_replicas{refusal="made_up",state="not_member"} 2
dynamo_frontend_l2_stargate_replicas{refusal="other",state="not_member"} 1
# TYPE dynamo_frontend_l2_withdrawn gauge
dynamo_frontend_l2_withdrawn{cause="drained"} 1
`, want: ReplicaMembership{Pod: "frontend-0", Proxy: true, NotMember: 3, Refusals: map[string]int64{RefusalOther: 3}, Withdrawal: &ReplicaWithdrawal{}}},
		{name: "a frontend without L2 series runs no pool proxy", body: "# TYPE dynamo_frontend_requests_total counter\ndynamo_frontend_requests_total 1\n",
			want: ReplicaMembership{Pod: "frontend-0"}},
		{name: "a malformed exposition is an error", body: "not a metric line {", wantErr: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Parse the exposition")
			membership, err := ParseMembership("frontend-0", strings.NewReader(test.body))
			if test.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			require.Equal(t, test.want, membership)
		})
	}
}

// D-DEP-12 (SRD MDL-15, OBS-11): the production scraper reads /metrics from
// the main container's http port at the Pod IP, bounded in size, and follows
// no redirect.
func TestScrapeFrontendMembership(t *testing.T) {
	t.Log("Serve the frontend exposition, an oversized body and a redirect on a local port")
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		switch request.URL.Path {
		case "/metrics":
			_, _ = writer.Write([]byte(frontendL2Metrics))
		case "/huge":
			_, _ = writer.Write([]byte("# TYPE x gauge\n"))
			_, _ = writer.Write([]byte(strings.Repeat("x 1\n", MaxScrapeBytes/4+1)))
		case "/redirect":
			http.Redirect(writer, request, "/metrics", http.StatusFound)
		default:
			writer.WriteHeader(http.StatusNotFound)
		}
	}))
	defer server.Close()
	host, port, err := net.SplitHostPort(strings.TrimPrefix(server.URL, "http://"))
	require.NoError(t, err)
	portNumber, err := strconv.Atoi(port)
	require.NoError(t, err)

	t.Log("Scrape the Pod through its named http port")
	pod := &corev1.Pod{
		Name:   "frontend-0",
		Spec:   corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Ports: []corev1.ContainerPort{{Name: "http", ContainerPort: int32(portNumber)}}}}},
		Status: corev1.PodStatus{PodIP: host},
	}
	membership, err := ScrapeFrontendMembership(t.Context(), pod)
	require.NoError(t, err)
	require.Equal(t, int64(2), membership.Member)

	t.Log("A body over the cap is refused unparsed")
	_, err = scrapeEndpoint(t.Context(), scrapeClient, "frontend-0", server.URL+"/huge")
	require.True(t, errors.Is(err, ErrScrapeTooLarge), "%v", err)

	t.Log("A redirect is not followed and fails the scrape")
	_, err = scrapeEndpoint(t.Context(), scrapeClient, "frontend-0", server.URL+"/redirect")
	require.ErrorContains(t, err, "HTTP 302")

	t.Log("A closed port is an error, which the Observer records as unreadable")
	server.Close()
	_, err = ScrapeFrontendMembership(t.Context(), pod)
	require.Error(t, err)
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): conditions from a pass. A failed
// scrape is Unknown, never "not a member".
func TestSnapshotConditions(t *testing.T) {
	const declared = uint64(1796119200000)
	member := ReplicaMembership{Proxy: true, Member: 1}
	refusedAsWithdrawn := ReplicaMembership{Proxy: true, NotMember: 2, Refusals: map[string]int64{RefusalPoolWithdrawn: 2},
		Withdrawal: &ReplicaWithdrawal{Cause: WithdrawalRefused, Generation: declared}}
	for _, test := range []struct {
		name string
		// declared is the declared generation, declaredGeneration when 0
		// unless withdrawing (no declaration).
		declared    uint64
		withdrawing bool
		// writtenAgo is how long before now the declaration was written; with
		// unknownWrite its write time is unknown.
		writtenAgo     time.Duration
		unknownWrite   bool
		pods           []PodReading
		wantRoutable   metav1.ConditionStatus
		wantReason     string
		wantMessage    string
		wantCoverage   metav1.ConditionStatus
		wantCovReason  string
		wantCovMessage string
	}{
		{name: "no running replica",
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNoReplicas, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a member read in this pass", pods: []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: member}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonAllStargates},
		{name: "one failed scrape reuses the last reading", pods: []PodReading{{Pod: "f-0", Running: true, Reused: true, Membership: member}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonAllStargates},
		{name: "a long outage is Unknown", pods: []PodReading{{Pod: "f-0", Running: true}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonMetricsUnavailable, wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonMetricsUnavailable},
		{name: "an unreadable replica beside a joining one is Unknown, not NotMember", pods: []PodReading{
			{Pod: "f-0", Running: true}, {Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Joining: 1}}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonMetricsUnavailable, wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonMetricsUnavailable},
		{name: "a member settles routability while another replica is unknown", pods: []PodReading{
			{Pod: "f-0", Running: true}, {Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1, NotMember: 1}}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonMetricsUnavailable},
		{name: "no pool proxy yet", pods: []PodReading{{Pod: "f-0", Running: true, Scraped: true}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonProxyNotRunning, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "refused everywhere by an older frontend: no refusal code", pods: []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember, wantMessage: "Stargate replicas refused 2 announcements: without a refusal code (2)",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "refused everywhere: Stargate's refusal codes, summed over the replicas", declared: declared, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2, Refusals: map[string]int64{RefusalRoutingKeyConflict: 2}}},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 1, Refusals: map[string]int64{RefusalNotAuthorized: 1}}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember,
			wantMessage:  "Stargate replicas refused 3 announcements: not_authorized (1), routing_key_conflict (2)",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a member beside a refused replica names the refusal", declared: declared, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: member},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 1, Refusals: map[string]int64{RefusalStaleIncarnation: 1}}}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantMessage: "Stargate replicas refused 1 announcements: stale_incarnation (1)",
			wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonAllStargates},
		{name: "a replica Stargate refused as withdrawn at the declared generation: the pool is withdrawn, also beside a member", declared: declared, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: member},
			{Pod: "f-1", Running: true, Scraped: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonPoolWithdrawnByStargate, wantMessage: "frontend replicas f-1 withdrew the pool because Stargate refused generation 1796119200000 as withdrawn",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "after a re-declaration, a replica withdrawn at the older generation has not read it yet: Pending, not False", declared: declared + 1, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending, wantMessage: "frontend replicas f-0 have not applied the declaration at generation 1796119200001 yet",
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "a replica that started without a declaration has not read it yet: Pending", declared: declared, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalUndeclared, 0, 0)}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending,
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "a replica that rejoined settles routability beside one still pending", declared: declared + 1, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1, Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantMessage: "; frontend replicas f-0 have not applied the declaration at generation 1796119200001",
			wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonAllStargates},
		{name: "a replica being deleted is not counted as not applied", declared: declared + 1, pods: []PodReading{
			{Pod: "f-0", Running: true, Terminating: true, Scraped: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember,
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "an empty replica list covers nothing, and the list seed's refusal is not counted as a Stargate replica", pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1, NotMember: 1,
				Refusals: map[string]int64{RefusalNotAuthorized: 1}, Listed: new(int64(0))}}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember,
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "a sibling with an empty replica list does not hide full coverage", pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 1, Refusals: map[string]int64{RefusalNotAuthorized: 1}, Listed: new(int64(0))}},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 2, Listed: new(int64(2))}}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember,
			wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonAllStargates},
		{name: "a reused reading also shows a replica that has not applied the declaration", declared: declared + 1, pods: []PodReading{
			{Pod: "f-0", Running: true, Reused: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending,
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "not applied within three minutes of the write: still Pending", declared: declared + 1, writtenAgo: 2*time.Minute + 50*time.Second, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending, wantMessage: "L2Routable is False with reason DeclarationNotApplied if they have not by",
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "not applied three minutes after the write: DeclarationNotApplied", declared: declared + 1, writtenAgo: 3 * time.Minute, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonDeclarationNotApplied, wantMessage: "frontend replicas f-0 have not applied the declaration at generation 1796119200001",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "not applied with an unknown write time: the grace counts from now", declared: declared + 1, unknownWrite: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending,
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "a configuration refusal from another replica ranks above Pending", declared: declared + 1, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 1, Refusals: map[string]int64{RefusalRoutingKeyConflict: 1},
				Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember, wantMessage: "routing_key_conflict (1)",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a transient refusal does not rank above Pending", declared: declared + 1, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 1, Refusals: map[string]int64{RefusalOther: 1},
				Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending,
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "while the pool withdraws, a refused withdrawal is NotAccepted", withdrawing: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: refusedAsWithdrawn}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotAccepted,
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "while the pool withdraws, NotAccepted ranks above no running replica and unreadable metrics", withdrawing: true, pods: []PodReading{
			{Pod: "f-0", Running: true}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotAccepted,
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a refused declaration ranks first: NotAccepted beside a member, which the neutral message counts", withdrawing: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: member}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotAccepted,
			wantMessage:  "the pool is not declared, or is being withdrawn; 1 of 1 running frontend replicas are still members of a Stargate replica",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "no replica reports a Stargate replica yet: Pending, not NotMember", writtenAgo: 2 * time.Minute, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending, wantMessage: "no frontend replica whose pool proxy runs reports a Stargate replica; the pool proxy is starting or dialing",
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "no replica reports a Stargate replica three minutes after the declaration and its start: NotMember, naming the seed and ingress", writtenAgo: 3 * time.Minute, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Started: time.Date(2026, 12, 7, 11, 50, 0, 0, time.UTC), Membership: ReplicaMembership{Proxy: true, Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember, wantMessage: "check the L2 seed",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a proxy that restarted a minute ago and lists no Stargate replica yet: a fresh start, Pending", writtenAgo: time.Hour, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Started: time.Date(2026, 12, 7, 11, 59, 0, 0, time.UTC), Membership: ReplicaMembership{Proxy: true, Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending, wantMessage: "if no replica is a member by 2026-12-07T12:02:00Z",
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "the earliest proxy start counts, not a later restart of a sibling", writtenAgo: time.Hour, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Started: time.Date(2026, 12, 7, 11, 0, 0, 0, time.UTC), Membership: ReplicaMembership{Proxy: true, Withdrawal: &ReplicaWithdrawal{}}},
			{Pod: "f-1", Running: true, Scraped: true, Started: time.Date(2026, 12, 7, 11, 59, 0, 0, time.UTC), Membership: ReplicaMembership{Proxy: true, Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember,
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "every tracked Stargate replica still joining: Pending within the grace", writtenAgo: 2 * time.Minute, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Joining: 2, Withdrawal: &ReplicaWithdrawal{}}},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending, wantMessage: "the Stargate replicas the frontends track (2) are all still joining",
			wantCoverage: metav1.ConditionUnknown, wantCovReason: v1beta1.DGDL2ReasonPending},
		{name: "every tracked Stargate replica still joining after the grace: NotMember, naming the seed and ingress", writtenAgo: 3 * time.Minute, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Joining: 2, Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember, wantMessage: "are all still joining: their poolHello is not answered 3m0s after",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a joining replica beside one that ended is not dialing: NotMember at once", writtenAgo: time.Minute, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Joining: 1, NotMember: 1, Refusals: map[string]int64{RefusalOther: 1},
				Withdrawal: &ReplicaWithdrawal{}}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember, wantMessage: "other (1)",
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a frontend without L2 metrics long after the declaration is reported from readiness, never NotMember", writtenAgo: time.Hour, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Started: time.Date(2026, 12, 7, 11, 0, 0, 0, time.UTC)}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonProxyNotRunning,
			wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "members of some Stargate replicas only", pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1, Unresponsive: 1}},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 2, Listed: new(int64(3))}}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonPartial,
			wantCovMessage: "best: 2 of 3. The frontend's metrics count Stargate replicas without naming them, so the missing ones cannot be named here"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Derive both conditions at the DGD generation")
			now := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)
			generation := test.declared
			if generation == 0 && !test.withdrawing {
				generation = declared
			}
			written := Declared{Generation: generation, At: now.Add(-test.writtenAgo)}
			if test.withdrawing {
				written = Declared{}
			}
			if test.unknownWrite {
				written.At = time.Time{}
			}
			routable, coverage := Snapshot{At: now, Pods: test.pods}.Conditions(7, written, now)
			require.Equal(t, v1beta1.DGDConditionL2Routable, routable.Type)
			require.Equal(t, v1beta1.DGDConditionL2Coverage, coverage.Type)
			require.Equal(t, int64(7), routable.ObservedGeneration)
			require.Equal(t, int64(7), coverage.ObservedGeneration)
			require.Equal(t, test.wantRoutable, routable.Status, routable.Message)
			require.Equal(t, test.wantReason, routable.Reason)
			require.Contains(t, routable.Message, test.wantMessage)
			require.NotContains(t, routable.Message, "frontend log")
			require.Equal(t, test.wantCoverage, coverage.Status, coverage.Message)
			require.Equal(t, test.wantCovReason, coverage.Reason)
			require.Contains(t, coverage.Message, test.wantCovMessage)
		})
	}
}

// withdrawnMembership is the test DSL for a replica in the newer metrics
// shape, member of member Stargate replicas, not a member of two, whose
// withdrawal gauges report cause at generation.
func withdrawnMembership(cause string, generation uint64, member int64) ReplicaMembership {
	return ReplicaMembership{Proxy: true, Member: member, NotMember: 2, Withdrawal: &ReplicaWithdrawal{Cause: cause, Generation: generation}}
}

// D-DEP-13 (SRD MDL-16, PRL-02): removal waits for positive evidence from one
// pass that started after the withdrawal: the withdrawal gauges where the
// frontend exports them, else membership of none.
func TestSnapshotWithdrawn(t *testing.T) {
	const generation = uint64(1796119200000)
	since := time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)
	after := since.Add(5 * time.Second)
	for _, test := range []struct {
		name string
		at   time.Time
		pods []PodReading
		want bool
	}{
		{name: "no running replica", at: after, want: true},
		{name: "every running replica read and a member of none", at: after, want: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2}}, {Pod: "f-1"}}},
		{name: "a pass from before the withdrawal proves nothing", at: since, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true}}},
		{name: "a replica is still a member", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1}}}},
		{name: "an earlier reading of no membership does not prove the replica left", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Reused: true}}},
		{name: "an unreadable replica holds the removal", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true}, {Pod: "f-1", Running: true, Scraped: true}}},
		{name: "a joining replica may still be accepted", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Joining: 1, NotMember: 1}}}},
		{name: "an unresponsive replica may rejoin when Stargate answers", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Unresponsive: 1}}}},
		{name: "a replica without a pool proxy has left", at: after, want: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{}}}},
		{name: "gauges: read the deletion and withdrew the generation", at: after, want: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalDeleted, generation, 0)}}},
		{name: "gauges: the withdrawal stands even before a Stargate replica answered it", at: after, want: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalDeleted, generation, 1)}}},
		{name: "gauges: refused as withdrawn at the generation (a sibling read the deletion first)", at: after, want: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalRefused, generation, 0)}}},
		{name: "gauges: started without a declaration and announced nothing", at: after, want: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalUndeclared, 0, 0)}}},
		{name: "gauges: withdrawn at another generation", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalDeleted, generation-1, 0)}}},
		{name: "gauges: withdrawn without a generation", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalDeleted, 0, 0)}}},
		{name: "gauges: a member of none that has not withdrawn yet", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: withdrawnMembership("", 0, 0)}}},
		{name: "mixed versions: an older replica a member of none and a newer one withdrawn", at: after, want: true, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 1}},
			{Pod: "f-1", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalDeleted, generation, 0)}}},
		{name: "mixed versions: a newer replica withdrawn and an older one still a member", at: after, pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1}},
			{Pod: "f-1", Running: true, Scraped: true, Membership: withdrawnMembership(WithdrawalDeleted, generation, 0)}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Decide the withdrawal of the generation from one pass")
			require.Equal(t, test.want, Snapshot{At: test.at, Pods: test.pods}.Withdrawn(since, generation))
		})
	}
}

// D-DEP-13 (SRD MDL-16, PRL-02): a withdrawal at an unknown generation (0)
// never counts as left, as in the Pylon Operator; a replica that never had a
// declaration has left whatever the generation.
func TestReplicaLeftUnknownGeneration(t *testing.T) {
	for _, test := range []struct {
		name       string
		membership ReplicaMembership
		generation uint64
		want       bool
	}{
		{name: "deleted without a generation, withdrawing an unknown generation", membership: withdrawnMembership(WithdrawalDeleted, 0, 0)},
		{name: "refused without a generation, withdrawing an unknown generation", membership: withdrawnMembership(WithdrawalRefused, 0, 0)},
		{name: "deleted at a generation, withdrawing an unknown generation", membership: withdrawnMembership(WithdrawalDeleted, 1796119200000, 0)},
		{name: "deleted at the withdrawn generation", membership: withdrawnMembership(WithdrawalDeleted, 1796119200000, 0), generation: 1796119200000, want: true},
		{name: "undeclared, withdrawing an unknown generation", membership: withdrawnMembership(WithdrawalUndeclared, 0, 0), want: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Decide whether the replica has left")
			require.Equal(t, test.want, test.membership.Left(test.generation))
		})
	}
}

// D-DEP-12 (SRD MDL-15, OBS-11): a pass whose refusal codes or withdrawal
// changed enqueues the graph; the same content does not.
func TestSnapshotDigestSeesRefusalsAndWithdrawal(t *testing.T) {
	base := PodReading{Pod: "f-0", UID: "uid-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2,
		Refusals: map[string]int64{RefusalRoutingKeyConflict: 1, RefusalOther: 1}, Withdrawal: &ReplicaWithdrawal{}}}
	for _, test := range []struct {
		name     string
		changed  ReplicaMembership
		wantSame bool
	}{
		{name: "the same content", wantSame: true, changed: ReplicaMembership{Proxy: true, NotMember: 2,
			Refusals: map[string]int64{RefusalOther: 1, RefusalRoutingKeyConflict: 1}, Withdrawal: &ReplicaWithdrawal{}}},
		{name: "another refusal code", changed: ReplicaMembership{Proxy: true, NotMember: 2,
			Refusals: map[string]int64{RefusalNotAuthorized: 1, RefusalOther: 1}, Withdrawal: &ReplicaWithdrawal{}}},
		{name: "withdrawn", changed: ReplicaMembership{Proxy: true, NotMember: 2,
			Refusals: map[string]int64{RefusalRoutingKeyConflict: 1, RefusalOther: 1}, Withdrawal: &ReplicaWithdrawal{Cause: WithdrawalRefused, Generation: 7}}},
		{name: "the gauges gone (an older frontend)", changed: ReplicaMembership{Proxy: true, NotMember: 2,
			Refusals: map[string]int64{RefusalRoutingKeyConflict: 1, RefusalOther: 1}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Compare the digests of the two passes")
			changed := base
			changed.Membership = test.changed
			require.Equal(t, test.wantSame, snapshotDigest([]PodReading{base}) == snapshotDigest([]PodReading{changed}))
		})
	}
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): inside the window after a
// re-declaration both conditions are Unknown with reason Pending until a
// read shows a member or Stargate's refusal of the declared generation,
// which end the window; Unknown readings are reported as they are.
func TestRedeclarationConditions(t *testing.T) {
	const declared = uint64(1796119300000)
	window := Redeclaration{At: time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC), Generation: declared}
	for _, test := range []struct {
		name       string
		observed   bool
		pods       []PodReading
		wantStatus metav1.ConditionStatus
		wantReason string
		wantClosed bool
	}{
		{name: "no pass yet: Pending", wantStatus: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending},
		{name: "a pass shows no member yet: Pending, not NotMember", observed: true,
			pods:       []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2}}},
			wantStatus: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending},
		{name: "a pass shows no pool proxy yet: Pending, not ProxyNotRunning", observed: true,
			pods:       []PodReading{{Pod: "f-0", Running: true, Scraped: true}},
			wantStatus: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending},
		{name: "a member ends the window", observed: true, wantClosed: true,
			pods:       []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1}}},
			wantStatus: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember},
		{name: "Stargate refusing the declared generation as withdrawn ends the window", observed: true, wantClosed: true,
			pods: []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 1,
				Withdrawal: &ReplicaWithdrawal{Cause: WithdrawalRefused, Generation: declared}}}},
			wantStatus: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonPoolWithdrawnByStargate},
		{name: "a configuration refusal ends the window and is reported at once", observed: true, wantClosed: true,
			pods:       []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2, Refusals: map[string]int64{RefusalRoutingKeyConflict: 2}}}},
			wantStatus: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember},
		{name: "a refusal by the old tombstone stays Pending", observed: true,
			pods: []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2,
				Refusals: map[string]int64{RefusalPoolWithdrawn: 1, RefusalStaleIncarnation: 1}}}},
			wantStatus: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonPending},
		{name: "unreadable metrics are reported as they are", observed: true,
			pods:       []PodReading{{Pod: "f-0", Running: true}},
			wantStatus: metav1.ConditionUnknown, wantReason: v1beta1.DGDL2ReasonMetricsUnavailable},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Derive both conditions inside the window")
			routable, coverage, closed := window.Conditions(Snapshot{At: window.At.Add(time.Second), Pods: test.pods}, test.observed, 7,
				Declared{Generation: declared, At: window.At}, window.At.Add(time.Second))
			require.Equal(t, test.wantStatus, routable.Status, routable.Message)
			require.Equal(t, test.wantReason, routable.Reason)
			require.Equal(t, test.wantClosed, closed)
			require.Equal(t, int64(7), routable.ObservedGeneration)
			if test.wantReason == v1beta1.DGDL2ReasonPending {
				require.Equal(t, metav1.ConditionUnknown, coverage.Status)
				require.Equal(t, v1beta1.DGDL2ReasonPending, coverage.Reason)
				require.Contains(t, routable.Message, "declared at generation 1796119300000")
			}
		})
	}
}
