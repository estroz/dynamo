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

// frontendL2Metrics is an exposition in the shape of the frontend's
// `RelayMetrics` collector (lib/frontend/llm/src/l2/metrics.rs), with
// neighbouring frontend series around it.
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

// D-DEP-12 (SRD MDL-15, OBS-11): the frontend's membership series are read by
// their exact names and labels.
func TestParseMembership(t *testing.T) {
	t.Log("Read every member state and the listed replica count")
	membership, err := ParseMembership("frontend-0", strings.NewReader(frontendL2Metrics))
	require.NoError(t, err)
	require.Equal(t, ReplicaMembership{Pod: "frontend-0", Proxy: true, Joining: 1, Member: 2, NotMember: 3, Unresponsive: 4, Listed: new(int64(10))}, membership)

	t.Log("A frontend without L2 series runs no pool proxy")
	membership, err = ParseMembership("frontend-1", strings.NewReader("# TYPE dynamo_frontend_requests_total counter\ndynamo_frontend_requests_total 1\n"))
	require.NoError(t, err)
	require.Equal(t, ReplicaMembership{Pod: "frontend-1"}, membership)

	t.Log("A malformed exposition is an error")
	_, err = ParseMembership("frontend-2", strings.NewReader("not a metric line {"))
	require.Error(t, err)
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
	member := ReplicaMembership{Proxy: true, Member: 1}
	for _, test := range []struct {
		name          string
		pods          []PodReading
		wantRoutable  metav1.ConditionStatus
		wantReason    string
		wantCoverage  metav1.ConditionStatus
		wantCovReason string
	}{
		{name: "no running replica",
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNoReplicas, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "a member read in this pass", pods: []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: member}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonFullCoverage},
		{name: "one failed scrape reuses the last reading", pods: []PodReading{{Pod: "f-0", Running: true, Reused: true, Membership: member}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonFullCoverage},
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
		{name: "refused everywhere", pods: []PodReading{{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, NotMember: 2}}},
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNotRoutable},
		{name: "members of some Stargate replicas only", pods: []PodReading{
			{Pod: "f-0", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 1, Unresponsive: 1}},
			{Pod: "f-1", Running: true, Scraped: true, Membership: ReplicaMembership{Proxy: true, Member: 2, Listed: new(int64(3))}}},
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonPartialCoverage},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Derive both conditions at the DGD generation")
			routable, coverage := Snapshot{At: time.Now(), Pods: test.pods}.Conditions(7)
			require.Equal(t, v1beta1.DGDConditionL2Routable, routable.Type)
			require.Equal(t, v1beta1.DGDConditionL2Coverage, coverage.Type)
			require.Equal(t, int64(7), routable.ObservedGeneration)
			require.Equal(t, int64(7), coverage.ObservedGeneration)
			require.Equal(t, test.wantRoutable, routable.Status, routable.Message)
			require.Equal(t, test.wantReason, routable.Reason)
			require.Equal(t, test.wantCoverage, coverage.Status, coverage.Message)
			require.Equal(t, test.wantCovReason, coverage.Reason)
		})
	}
}

// D-DEP-13 (SRD MDL-16, PRL-02): removal waits for positive evidence from one
// pass that started after the withdrawal.
func TestSnapshotWithdrawn(t *testing.T) {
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
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Decide the withdrawal from one pass")
			require.Equal(t, test.want, Snapshot{At: test.at, Pods: test.pods}.Withdrawn(since))
		})
	}
}
