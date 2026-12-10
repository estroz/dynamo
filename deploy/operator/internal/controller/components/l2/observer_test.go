// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// fakeMembership answers scrapes from a table of Pod name to reading; a Pod
// set to fail returns an error.
type fakeMembership struct {
	mu       sync.Mutex
	readings map[string]ReplicaMembership
	failing  map[string]bool
}

func (f *fakeMembership) set(pod string, reading ReplicaMembership, failing bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.readings[pod], f.failing[pod] = reading, failing
}

func (f *fakeMembership) scrape(_ context.Context, pod *corev1.Pod) (ReplicaMembership, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.failing[pod.Name] {
		return ReplicaMembership{}, errors.New("connection refused")
	}
	reading := f.readings[pod.Name]
	reading.Pod = pod.Name
	return reading, nil
}

// gatedMembership answers every scrape with reading once a token arrives on
// gate, after signalling started, so a test can act while a pass is in
// flight.
type gatedMembership struct {
	reading ReplicaMembership
	started chan struct{}
	gate    chan struct{}
}

func (g *gatedMembership) scrape(_ context.Context, pod *corev1.Pod) (ReplicaMembership, error) {
	g.started <- struct{}{}
	<-g.gate
	reading := g.reading
	reading.Pod = pod.Name
	return reading, nil
}

// controllerRef is a controller owner reference to kind/name/uid.
func controllerRef(apiVersion, kind, name string, uid types.UID) []metav1.OwnerReference {
	return []metav1.OwnerReference{{APIVersion: apiVersion, Kind: kind, Name: name, UID: uid, Controller: new(true)}}
}

// frontendPod is a running frontend Pod of graph "graph" controlled by owners.
func frontendPod(name, hash string, owners []metav1.OwnerReference) *corev1.Pod {
	labels := map[string]string{commonconsts.KubeLabelDynamoGraphDeploymentName: "graph", commonconsts.KubeLabelDynamoComponent: "frontend"}
	if hash != "" {
		labels[appsv1.DefaultDeploymentUniqueLabelKey] = hash
	}
	return &corev1.Pod{Name: name, Namespace: "ns", UID: types.UID(name + "-uid"), Labels: labels, OwnerReferences: owners,
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"}}
}

// relayPod is a running relay Pod of graph "graph" controlled by owners.
func relayPod(name, hash string, owners []metav1.OwnerReference) *corev1.Pod {
	labels := RelayPodSelector("graph")
	if hash != "" {
		labels[appsv1.DefaultDeploymentUniqueLabelKey] = hash
	}
	return &corev1.Pod{Name: name, Namespace: "ns", UID: types.UID(name + "-uid"), Labels: labels, OwnerReferences: owners,
		Spec:   corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Ports: []corev1.ContainerPort{{Name: "http", ContainerPort: RelayHTTPPort}}}}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.1"}}
}

// relayDeployment is the relay Deployment `graph-l2-relay`, controlled by the
// DGD with UID "graph-uid".
func relayDeployment() *appsv1.Deployment {
	return &appsv1.Deployment{Name: "graph-l2-relay", Namespace: "ns", UID: "relay-deploy-uid",
		OwnerReferences: controllerRef("nvidia.com/v1beta1", "DynamoGraphDeployment", "graph", "graph-uid")}
}

// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11), D-PRL-09: only the graph's own relay
// Pods are read, each scrape that fails reuses the last reading for the reuse
// window, then the Pod's membership is unknown, and the graph is woken only
// when the pass changed.
func TestObserverPassesOwnPodsReuseAndEvents(t *testing.T) {
	t.Log("Build a graph with a relay Deployment and two relay Pods, and impostors with the relay's labels")
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	require.NoError(t, v1beta1.AddToScheme(scheme))
	const graphUID = types.UID("graph-uid")
	reader := fake.NewClientBuilder().WithScheme(scheme).
		WithObjects(
			relayDeployment(),
			&appsv1.Deployment{Name: "foreign", Namespace: "ns", UID: "foreign-uid"},
			relayPod("relay-0", "abc12", controllerRef("apps/v1", "ReplicaSet", "graph-l2-relay-abc12", "rs-uid")),
			relayPod("relay-1", "abc12", controllerRef("apps/v1", "ReplicaSet", "graph-l2-relay-abc12", "rs-uid")),
			relayPod("unowned", "", nil),
			relayPod("foreign-deployment", "abc12", controllerRef("apps/v1", "ReplicaSet", "foreign-abc12", "rs2-uid")),
			relayPod("forged-hash", "zzz", controllerRef("apps/v1", "ReplicaSet", "graph-l2-relay-abc12", "rs-uid")),
			relayPod("not-a-replicaset", "abc12", controllerRef("apps/v1", "StatefulSet", "graph-l2-relay-abc12", "rs-uid")),
		).Build()
	membership := &fakeMembership{readings: map[string]ReplicaMembership{}, failing: map[string]bool{}}
	membership.set("relay-0", ReplicaMembership{Proxy: true, Member: 1}, false)
	membership.set("relay-1", ReplicaMembership{Proxy: true, NotMember: 1}, false)
	observer := NewObserver(reader, membership.scrape, 10*time.Second)
	clock := time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)
	observer.now = func() time.Time { return clock }
	graph := types.NamespacedName{Namespace: "ns", Name: "graph"}
	observer.Track(ObserverTarget{Graph: graph, UID: graphUID})

	t.Log("A pass reads only the Pods of the graph's relay Deployment, and wakes the graph")
	observer.Observe(t.Context(), graph)
	snapshot, found := observer.Snapshot(graph)
	require.True(t, found)
	require.Equal(t, []PodReading{
		{Pod: "relay-0", UID: "relay-0-uid", Running: true, Scraped: true, Membership: ReplicaMembership{Pod: "relay-0", Proxy: true, Member: 1}},
		{Pod: "relay-1", UID: "relay-1-uid", Running: true, Scraped: true, Membership: ReplicaMembership{Pod: "relay-1", Proxy: true, NotMember: 1}},
	}, snapshot.Pods)
	require.Len(t, observer.Events(), 1)
	<-observer.Events()

	t.Log("An unchanged pass wakes nothing")
	clock = clock.Add(10 * time.Second)
	observer.Observe(t.Context(), graph)
	require.Empty(t, observer.Events())

	t.Log("A failed scrape reuses the member's last reading, so the pool stays routable")
	membership.set("relay-0", ReplicaMembership{}, true)
	clock = clock.Add(10 * time.Second)
	observer.Observe(t.Context(), graph)
	snapshot, _ = observer.Snapshot(graph)
	require.True(t, snapshot.Pods[0].Reused)
	routable, _ := snapshot.Conditions(1, Declared{Generation: 1, At: clock}, clock)
	require.Equal(t, metav1.ConditionTrue, routable.Status)
	require.False(t, snapshot.Withdrawn(clock.Add(-time.Hour), 1), "a reused reading never proves a withdrawal")

	t.Log("After the reuse window the member's membership is unknown and the conditions are Unknown")
	clock = clock.Add(ReuseIntervals*10*time.Second + time.Second)
	observer.Observe(t.Context(), graph)
	snapshot, _ = observer.Snapshot(graph)
	require.False(t, snapshot.Pods[0].Known())
	routable, coverage := snapshot.Conditions(1, Declared{Generation: 1, At: clock}, clock)
	require.Equal(t, metav1.ConditionUnknown, routable.Status)
	require.Equal(t, v1beta1.DGDL2ReasonMetricsUnavailable, routable.Reason)
	require.Equal(t, metav1.ConditionUnknown, coverage.Status)

	t.Log("Untracking forgets the graph")
	observer.Untrack(graph)
	_, found = observer.Snapshot(graph)
	require.False(t, found)
}

// D-DEP-12 (SRD MDL-16): the Observer's own goroutines run the passes; a
// tracked graph is read without any reconcile.
func TestObserverStartRunsPasses(t *testing.T) {
	t.Log("Start the Observer with a short interval on one owned relay Pod")
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	require.NoError(t, v1beta1.AddToScheme(scheme))
	reader := fake.NewClientBuilder().WithScheme(scheme).
		WithObjects(
			relayDeployment(),
			relayPod("deployment-pod", "abc12", controllerRef("apps/v1", "ReplicaSet", "graph-l2-relay-abc12", "rs-uid")),
		).Build()
	membership := &fakeMembership{readings: map[string]ReplicaMembership{"deployment-pod": {Proxy: true, Member: 1}}, failing: map[string]bool{}}
	observer := NewObserver(reader, membership.scrape, 20*time.Millisecond)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- observer.Start(ctx) }()
	graph := types.NamespacedName{Namespace: "ns", Name: "graph"}
	observer.Track(ObserverTarget{Graph: graph, UID: "graph-uid"})

	t.Log("The graph is woken once its first pass is recorded")
	select {
	case woken := <-observer.Events():
		require.Equal(t, client.ObjectKey{Namespace: "ns", Name: "graph"}, client.ObjectKeyFromObject(woken.Object))
	case <-time.After(5 * time.Second):
		t.Fatal("no pass was run")
	}
	snapshot, found := observer.Snapshot(graph)
	require.True(t, found)
	require.Len(t, snapshot.Pods, 1)

	t.Log("Stopping the manager stops the Observer")
	cancel()
	require.NoError(t, <-done)
}

// D-DEP-13 (SRD MDL-17, PRL-02): Invalidate discards the Snapshot and a pass
// already in flight, once per mark, never a pass begun after it; it neither
// wakes the graph nor makes an unchanged pass look like a change. One pass
// runs per graph at a time, and a pass begun before Untrack never records
// into the entry a later Track creates.
func TestObserverInvalidate(t *testing.T) {
	t.Log("A graph with one DCD-backed relay Pod that reports no relay metrics")
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	require.NoError(t, v1beta1.AddToScheme(scheme))
	const graphUID = types.UID("graph-uid")
	reader := fake.NewClientBuilder().WithScheme(scheme).
		WithObjects(
			relayDeployment(),
			relayPod("deployment-pod", "abc12", controllerRef("apps/v1", "ReplicaSet", "graph-l2-relay-abc12", "rs-uid")),
		).Build()
	membership := &gatedMembership{started: make(chan struct{}, 4), gate: make(chan struct{}, 4)}
	observer := NewObserver(reader, membership.scrape, 10*time.Second)
	clock := time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)
	observer.now = func() time.Time { return clock }
	graph := types.NamespacedName{Namespace: "ns", Name: "graph"}
	target := ObserverTarget{Graph: graph, UID: graphUID}

	t.Log("Invalidating a graph that is not tracked does nothing")
	observer.Invalidate(graph, "withdrawal 1")
	_, found := observer.Snapshot(graph)
	require.False(t, found)

	t.Log("A pass records a Snapshot and wakes the graph")
	observer.Track(target)
	membership.gate <- struct{}{}
	observer.Observe(t.Context(), graph)
	<-membership.started
	_, found = observer.Snapshot(graph)
	require.True(t, found)
	require.Len(t, observer.Events(), 1)
	<-observer.Events()

	t.Log("Invalidate discards the Snapshot; the next pass reads the same, so it records without waking the graph")
	observer.Invalidate(graph, "withdrawal 1")
	_, found = observer.Snapshot(graph)
	require.False(t, found)
	membership.gate <- struct{}{}
	observer.Observe(t.Context(), graph)
	<-membership.started
	_, found = observer.Snapshot(graph)
	require.True(t, found)
	require.Empty(t, observer.Events())

	t.Log("Invalidate with the same mark again does nothing; a new mark discards")
	observer.Invalidate(graph, "withdrawal 1")
	_, found = observer.Snapshot(graph)
	require.True(t, found)
	observer.Invalidate(graph, "generation 2")
	_, found = observer.Snapshot(graph)
	require.False(t, found)

	t.Log("A pass in flight when Invalidate comes records nothing")
	done := make(chan struct{})
	go func() {
		observer.Observe(t.Context(), graph)
		close(done)
	}()
	<-membership.started
	observer.Invalidate(graph, "withdrawal 3")
	membership.gate <- struct{}{}
	<-done
	_, found = observer.Snapshot(graph)
	require.False(t, found)
	require.Empty(t, observer.Events())

	t.Log("A pass claimed before Untrack and Track records nothing into the new entry, and no second pass starts meanwhile")
	clock = clock.Add(time.Minute)
	require.Equal(t, []types.NamespacedName{graph}, observer.claimDue())
	done = make(chan struct{})
	go func() {
		observer.Observe(t.Context(), graph)
		close(done)
	}()
	<-membership.started
	observer.Untrack(graph)
	observer.Track(target)
	require.Empty(t, observer.claimDue())
	membership.gate <- struct{}{}
	<-done
	_, found = observer.Snapshot(graph)
	require.False(t, found)

	t.Log("A DGD of the same name created again starts afresh: no Snapshot, and a pass in flight for the earlier DGD records nothing")
	membership.gate <- struct{}{}
	observer.Observe(t.Context(), graph)
	<-membership.started
	_, found = observer.Snapshot(graph)
	require.True(t, found)
	done = make(chan struct{})
	go func() {
		observer.Observe(t.Context(), graph)
		close(done)
	}()
	<-membership.started
	observer.Track(ObserverTarget{Graph: graph, UID: "graph-uid-2"})
	_, found = observer.Snapshot(graph)
	require.False(t, found)
	membership.gate <- struct{}{}
	<-done
	_, found = observer.Snapshot(graph)
	require.False(t, found)
}

// D-DEP-12 (SRD MDL-16, OBS-11): a re-declaration window lasts
// RedeclarationGrace unless closed, survives Invalidate, and ends with the
// graph's observation.
func TestObserverRedeclarationWindow(t *testing.T) {
	t.Log("An Observer with a settable clock and one tracked graph")
	observer := NewObserver(nil, nil, 10*time.Second)
	clock := time.Date(2026, 12, 7, 10, 0, 0, 0, time.UTC)
	observer.now = func() time.Time { return clock }
	graph := types.NamespacedName{Namespace: "ns", Name: "graph"}

	t.Log("A graph that is not tracked opens no window")
	observer.OpenRedeclaration(graph, 7)
	_, open := observer.Redeclaration(graph)
	require.False(t, open)

	t.Log("An open window stands across Invalidate until the grace passes")
	observer.Track(ObserverTarget{Graph: graph})
	observer.OpenRedeclaration(graph, 7)
	observer.Invalidate(graph, "generation 7")
	clock = clock.Add(RedeclarationGrace - time.Second)
	window, open := observer.Redeclaration(graph)
	require.True(t, open)
	require.Equal(t, Redeclaration{At: clock.Add(-RedeclarationGrace + time.Second), Generation: 7}, window)
	clock = clock.Add(time.Second)
	_, open = observer.Redeclaration(graph)
	require.False(t, open)

	t.Log("Opening the window again for the same generation keeps its start")
	observer.OpenRedeclaration(graph, 12)
	opened := clock
	clock = clock.Add(30 * time.Second)
	observer.OpenRedeclaration(graph, 12)
	window, open = observer.Redeclaration(graph)
	require.True(t, open)
	require.Equal(t, opened, window.At)

	t.Log("Closing a window ends it at once")
	observer.OpenRedeclaration(graph, 8)
	observer.CloseRedeclaration(graph)
	_, open = observer.Redeclaration(graph)
	require.False(t, open)

	t.Log("Untrack forgets the window")
	observer.OpenRedeclaration(graph, 9)
	observer.Untrack(graph)
	observer.Track(ObserverTarget{Graph: graph})
	_, open = observer.Redeclaration(graph)
	require.False(t, open)

	t.Log("A DGD of the same name created again (another UID) inherits neither the window nor the epoch")
	observer.OpenRedeclaration(graph, 10)
	observer.Track(ObserverTarget{Graph: graph, UID: "graph-uid-2"})
	_, open = observer.Redeclaration(graph)
	require.False(t, open)
	observer.OpenRedeclaration(graph, 11)
	observer.Track(ObserverTarget{Graph: graph, UID: "graph-uid-2"})
	_, open = observer.Redeclaration(graph)
	require.True(t, open, "the same DGD keeps its window when its target is updated")
}

// D-DEP-12 (SRD MDL-16, OBS-11): a relay Pod being deleted is read, and
// marked, so a replica that is shutting down is not counted as one that has
// not applied the declaration; its main container's start is read for the
// grace of a relay that lists no Stargate replica.
func TestObserverMarksTerminatingPods(t *testing.T) {
	t.Log("A graph whose one relay Pod is being deleted")
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	require.NoError(t, v1beta1.AddToScheme(scheme))
	const graphUID = types.UID("graph-uid")
	terminating := relayPod("deployment-pod", "abc12", controllerRef("apps/v1", "ReplicaSet", "graph-l2-relay-abc12", "rs-uid"))
	terminating.DeletionTimestamp, terminating.Finalizers = new(metav1.Now()), []string{"example.com/hold"}
	started := metav1.NewTime(time.Date(2026, 12, 7, 9, 0, 0, 0, time.UTC))
	terminating.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: started}}}}
	reader := fake.NewClientBuilder().WithScheme(scheme).
		WithObjects(
			relayDeployment(),
			terminating,
		).Build()
	membership := &fakeMembership{readings: map[string]ReplicaMembership{}, failing: map[string]bool{}}
	observer := NewObserver(reader, membership.scrape, 10*time.Second)
	graph := types.NamespacedName{Namespace: "ns", Name: "graph"}
	observer.Track(ObserverTarget{Graph: graph, UID: graphUID})

	t.Log("A pass reads it as running and terminating")
	observer.Observe(t.Context(), graph)
	snapshot, found := observer.Snapshot(graph)
	require.True(t, found)
	require.Len(t, snapshot.Pods, 1)
	require.True(t, snapshot.Pods[0].Running)
	require.True(t, snapshot.Pods[0].Terminating)
	require.True(t, started.Time.Equal(snapshot.Pods[0].Started), "the main container's start is read")
}

// D-DEP-13 (SRD MDL-17, PRL-02): the pool's wired frontends are found only
// through the graph's own workload, a DCD's Deployment or a Grove PodClique,
// also inside a PodCliqueScalingGroup; labelled impostors never count.
func TestOwnedFrontendPodsReachTheGraph(t *testing.T) {
	t.Log("Build a graph with a DCD-backed and a Grove-backed frontend Pod, and labelled impostors")
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	require.NoError(t, v1beta1.AddToScheme(scheme))
	require.NoError(t, grovev1alpha1.AddToScheme(scheme))
	const graphUID = types.UID("graph-uid")
	reader := fake.NewClientBuilder().WithScheme(scheme).
		WithIndex(&corev1.Pod{}, podcontroller.ComponentIndex, podcontroller.ComponentIndexValues).
		WithObjects(
			&v1beta1.DynamoComponentDeployment{Name: "graph-frontend", Namespace: "ns", UID: "dcd-uid",
				OwnerReferences: controllerRef("nvidia.com/v1beta1", "DynamoGraphDeployment", "graph", graphUID)},
			&appsv1.Deployment{Name: "graph-frontend", Namespace: "ns", UID: "deploy-uid",
				OwnerReferences: controllerRef("nvidia.com/v1beta1", "DynamoComponentDeployment", "graph-frontend", "dcd-uid")},
			&appsv1.Deployment{Name: "foreign", Namespace: "ns", UID: "foreign-uid"},
			&grovev1alpha1.PodCliqueSet{Name: "graph", Namespace: "ns", UID: "pcs-uid",
				OwnerReferences: controllerRef("nvidia.com/v1beta1", "DynamoGraphDeployment", "graph", graphUID)},
			&grovev1alpha1.PodClique{Name: "graph-0-frontend", Namespace: "ns", UID: "clique-uid",
				OwnerReferences: controllerRef("grove.io/v1alpha1", "PodCliqueSet", "graph", "pcs-uid")},
			&grovev1alpha1.PodCliqueScalingGroup{Name: "graph-0-group", Namespace: "ns", UID: "group-uid",
				OwnerReferences: controllerRef("grove.io/v1alpha1", "PodCliqueSet", "graph", "pcs-uid")},
			&grovev1alpha1.PodClique{Name: "graph-0-group-0-frontend", Namespace: "ns", UID: "grouped-clique-uid",
				OwnerReferences: controllerRef("grove.io/v1alpha1", "PodCliqueScalingGroup", "graph-0-group", "group-uid")},
			&appsv1.Deployment{Name: "stale-frontend", Namespace: "ns", UID: "stale-deploy-uid",
				OwnerReferences: controllerRef("nvidia.com/v1beta1", "DynamoComponentDeployment", "graph-frontend", "old-dcd-uid")},
			frontendPod("deployment-pod", "abc12", controllerRef("apps/v1", "ReplicaSet", "graph-frontend-abc12", "rs-uid")),
			frontendPod("clique-pod", "", controllerRef("grove.io/v1alpha1", "PodClique", "graph-0-frontend", "clique-uid")),
			frontendPod("grouped-clique-pod", "", controllerRef("grove.io/v1alpha1", "PodClique", "graph-0-group-0-frontend", "grouped-clique-uid")),
			frontendPod("other-incarnation", "abc12", controllerRef("apps/v1", "ReplicaSet", "stale-frontend-abc12", "rs3-uid")),
			frontendPod("unowned", "", nil),
			frontendPod("foreign-deployment", "abc12", controllerRef("apps/v1", "ReplicaSet", "foreign-abc12", "rs2-uid")),
			frontendPod("forged-hash", "zzz", controllerRef("apps/v1", "ReplicaSet", "graph-frontend-abc12", "rs-uid")),
		).Build()

	t.Log("Only the Pods whose controller chain reaches the graph count, also through a PodCliqueScalingGroup")
	t.Log("A Deployment controlled by another incarnation of the frontend DCD does not count")
	pods, err := OwnedFrontendPods(t.Context(), reader, ObserverTarget{Graph: types.NamespacedName{Namespace: "ns", Name: "graph"}, UID: graphUID, Frontends: []string{"frontend"}})
	require.NoError(t, err)
	names := make([]string, 0, len(pods))
	for _, pod := range pods {
		names = append(names, pod.Name)
	}
	require.ElementsMatch(t, []string{"clique-pod", "deployment-pod", "grouped-clique-pod"}, names)
}
