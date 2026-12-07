// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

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
	require.Equal(t, ReplicaMembership{Pod: "frontend-0", Running: true, Joining: 1, Member: 2, NotMember: 3, Unresponsive: 4, Listed: new(int64(10))}, membership)

	t.Log("A frontend without L2 series is not running L2")
	membership, err = ParseMembership("frontend-1", strings.NewReader("# TYPE dynamo_frontend_requests_total counter\ndynamo_frontend_requests_total 1\n"))
	require.NoError(t, err)
	require.Equal(t, ReplicaMembership{Pod: "frontend-1"}, membership)

	t.Log("A malformed exposition is an error")
	_, err = ParseMembership("frontend-2", strings.NewReader("not a metric line {"))
	require.Error(t, err)
}

// D-DEP-12 (SRD MDL-15, OBS-11): the production scraper reads /metrics from
// the main container's http port at the Pod IP.
func TestScrapeFrontendMembership(t *testing.T) {
	t.Log("Serve the frontend exposition on a local port")
	server := httptest.NewServer(http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		if request.URL.Path != "/metrics" {
			writer.WriteHeader(http.StatusNotFound)
			return
		}
		_, _ = writer.Write([]byte(frontendL2Metrics))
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

	t.Log("A closed port is an error, which the reconciler records as unreadable")
	server.Close()
	_, err = ScrapeFrontendMembership(t.Context(), pod)
	require.Error(t, err)
}

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11), D-DEP-13 (SRD MDL-16): conditions and
// the withdrawal decision from the replicas' membership.
func TestObservationConditions(t *testing.T) {
	for _, test := range []struct {
		name          string
		observation   Observation
		wantRoutable  metav1.ConditionStatus
		wantReason    string
		wantCoverage  metav1.ConditionStatus
		wantCovReason string
		wantMessage   string
		wantWithdrawn bool
	}{
		{name: "no running replica", observation: NewObservation(nil, nil),
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNoReplicas, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonNoReplicas,
			wantMessage: "no running frontend replica", wantWithdrawn: true},
		{name: "only unreadable replicas", observation: NewObservation(nil, []string{"f-1", "f-0"}),
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonMetricsUnavailable, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonMetricsUnavailable,
			wantMessage: "no running frontend replica exposes L2 metrics yet; metrics unreadable from f-0, f-1"},
		{name: "L2 not started yet", observation: NewObservation([]ReplicaMembership{{Pod: "f-0"}}, nil),
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonMetricsUnavailable, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonMetricsUnavailable,
			wantMessage: "no running frontend replica exposes L2 metrics yet", wantWithdrawn: true},
		{name: "refused everywhere", observation: NewObservation([]ReplicaMembership{{Pod: "f-0", Running: true, NotMember: 2, Joining: 1}}, nil),
			wantRoutable: metav1.ConditionFalse, wantReason: v1beta1.DGDL2ReasonNotMember, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonPartialCoverage,
			wantMessage:   "no frontend replica is a member of a Stargate replica (joining: 1, refused or ended: 2, unresponsive: 0); Stargate's refusal reason is in the frontend log",
			wantWithdrawn: true},
		{name: "member of some Stargate replicas", observation: NewObservation([]ReplicaMembership{
			{Pod: "f-1", Running: true, Member: 1, NotMember: 1}, {Pod: "f-0", Running: true, Member: 1, Unresponsive: 1}}, nil),
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonPartialCoverage,
			wantMessage: "2 of 2 frontend replicas are members of at least one Stargate replica"},
		{name: "one replica covers every known Stargate replica", observation: NewObservation([]ReplicaMembership{
			{Pod: "f-0", Running: true, Member: 1, Joining: 1}, {Pod: "f-1", Running: true, Member: 2}}, []string{"f-2"}),
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionTrue, wantCovReason: v1beta1.DGDL2ReasonFullCoverage,
			wantMessage: "2 of 2 frontend replicas are members of at least one Stargate replica; metrics unreadable from f-2"},
		{name: "the replica list names more Stargate replicas than the replica tracks", observation: NewObservation([]ReplicaMembership{
			{Pod: "f-0", Running: true, Member: 2, Listed: new(int64(3))}}, nil),
			wantRoutable: metav1.ConditionTrue, wantReason: v1beta1.DGDL2ReasonMember, wantCoverage: metav1.ConditionFalse, wantCovReason: v1beta1.DGDL2ReasonPartialCoverage,
			wantMessage: "1 of 1 frontend replicas are members of at least one Stargate replica"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Derive both conditions at the DGD generation")
			routable, coverage := test.observation.Conditions(7)
			require.Equal(t, v1beta1.DGDConditionL2Routable, routable.Type)
			require.Equal(t, v1beta1.DGDConditionL2Coverage, coverage.Type)
			require.Equal(t, int64(7), routable.ObservedGeneration)
			require.Equal(t, int64(7), coverage.ObservedGeneration)
			require.Equal(t, test.wantRoutable, routable.Status)
			require.Equal(t, test.wantReason, routable.Reason)
			require.Equal(t, test.wantMessage, routable.Message)
			require.Equal(t, test.wantCoverage, coverage.Status)
			require.Equal(t, test.wantCovReason, coverage.Reason)

			t.Log("The pool counts as withdrawn only when every running replica was read and none is a member")
			require.Equal(t, test.wantWithdrawn, test.observation.Withdrawn())
		})
	}
}
