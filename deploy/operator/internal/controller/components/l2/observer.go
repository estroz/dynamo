// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"context"
	"fmt"
	"maps"
	"math/rand/v2"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	grovev1alpha1 "github.com/ai-dynamo/grove/operator/api/core/v1alpha1"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): the relays' membership is read
// outside the DGD reconcile.
//
// Design note: the DGD controller has one worker and also runs rollouts,
// scaling and readiness for every graph, so it never waits on a relay's
// network. The Observer is a manager runnable with its own goroutines: it
// scrapes each tracked graph's owned relay Pods every interval, in
// parallel with bounded concurrency and a deadline per pass, keeps each Pod's
// last good reading, and enqueues the graph through an event channel only
// when what the conditions or the removal read from the pass changed. The
// reconcile reads the latest Snapshot from memory. A graph whose metrics are
// unreachable therefore costs only its own pass, never another graph's
// reconcile.

// kindReplicaSet is the owner kind of a Deployment's Pods.
const kindReplicaSet = "ReplicaSet"

// Observer defaults.
const (
	// ReuseIntervals is how many intervals a Pod's last good reading stands
	// in for failed scrapes before its membership is unknown.
	ReuseIntervals = 3
	// observerPodConcurrency bounds the concurrent scrapes of one pass.
	observerPodConcurrency = 8
	// observerPassConcurrency bounds the concurrent passes across graphs.
	observerPassConcurrency = 4
	// observerPassTimeout bounds one pass: listing and every scrape.
	observerPassTimeout = 5 * time.Second
	// observerJitter is the largest fraction of the interval added to or
	// removed from each graph's next pass, so the passes spread out.
	observerJitter = 0.1
)

// ObserverTarget names a graph whose relay Pods are observed (their
// Deployment is RelayName(Graph.Name)) and whose frontend Pods carry its L2
// wiring.
type ObserverTarget struct {
	// Graph is the DGD.
	Graph types.NamespacedName
	// UID is the DGD's UID; only Pods whose controller chain reaches it count.
	UID types.UID
	// Frontends are the DGD's frontend component names; OwnedFrontendPods
	// reads them to see which Pods still run as the pool identity.
	Frontends []string
}

// lastReading is a Pod's last good reading and when it was taken.
type lastReading struct {
	membership ReplicaMembership
	at         time.Time
}

// observed is one tracked graph.
type observed struct {
	target ObserverTarget
	due    time.Time
	// epoch is handed out by the Observer when the entry is created and at
	// every Invalidate, never twice; a pass records its readings only into
	// the entry, at the epoch, it began with.
	epoch uint64
	// invalidated is the mark of the latest Invalidate.
	invalidated string
	snapshot    *Snapshot
	digest      string
	last        map[types.UID]lastReading
	// redeclared is the window after the graph's latest re-declaration.
	redeclared *Redeclaration
}

// Observer reads the L2 membership of tracked graphs' relay Pods in the
// background. Track, Untrack and Snapshot are safe for concurrent use.
type Observer struct {
	reader   client.Reader
	scrape   MembershipScraper
	interval time.Duration
	maxReuse time.Duration
	events   chan event.GenericEvent
	wake     chan struct{}
	// now is the clock of the reuse window; time.Now in production.
	now func() time.Time

	mu      sync.Mutex
	targets map[types.NamespacedName]*observed
	// epochs is the last epoch handed out.
	epochs uint64
	// running holds the graphs a pass is running for, whatever their entry:
	// one pass per graph at a time, across Untrack and Track.
	running map[types.NamespacedName]bool
}

// nextEpoch hands out a new epoch. o.mu must be held.
func (o *Observer) nextEpoch() uint64 {
	o.epochs++
	return o.epochs
}

// NewObserver returns an Observer that reads Pods and their controllers
// through reader (the manager cache with the Pod component index), scrapes
// with scrape every interval, and reuses a reading for ReuseIntervals
// intervals. interval must be positive.
func NewObserver(reader client.Reader, scrape MembershipScraper, interval time.Duration) *Observer {
	return &Observer{
		reader:   reader,
		scrape:   scrape,
		interval: interval,
		maxReuse: ReuseIntervals * interval,
		events:   make(chan event.GenericEvent, 1024),
		wake:     make(chan struct{}, 1),
		now:      time.Now,
		targets:  map[types.NamespacedName]*observed{},
		running:  map[types.NamespacedName]bool{},
	}
}

// Events delivers a DGD stub whenever a graph's observation changed; the DGD
// controller watches it as a channel source.
func (o *Observer) Events() <-chan event.GenericEvent {
	return o.events
}

// Track starts, or updates, the observation of target. A new target is
// observed at once. A target whose DGD UID changed (a DGD of the same name
// created again) starts afresh: nothing observed of the earlier DGD, its
// Snapshot, readings, a pass in flight or a re-declaration window, carries
// over. A new entry never reuses an epoch, so a pass begun before an
// Untrack never records into the entry a later Track creates.
func (o *Observer) Track(target ObserverTarget) {
	o.mu.Lock()
	defer o.mu.Unlock()
	current, found := o.targets[target.Graph]
	if found && current.target.UID == target.UID {
		current.target = target
		return
	}
	o.targets[target.Graph] = &observed{target: target, epoch: o.nextEpoch(), last: map[types.UID]lastReading{}}
	select {
	case o.wake <- struct{}{}:
	default:
	}
}

// Untrack ends the observation of graph and forgets its readings.
func (o *Observer) Untrack(graph types.NamespacedName) {
	o.mu.Lock()
	defer o.mu.Unlock()
	delete(o.targets, graph)
}

// D-DEP-13 (SRD MDL-17, PRL-02): no reading begun before a declaration
// change counts after it, as in the Pylon Operator's Poller.
//
// Invalidate discards graph's Snapshot, its last good readings and the
// readings of a pass already in flight, so every reading Snapshot returns
// afterwards began after the call. It only discards: it neither wakes a pass
// nor clears the change digest, so the next pass enqueues the graph only if
// it reads differently, and a caller that keeps invalidating cannot drive
// the Observer and the DGD controller in a loop. It acts once per mark (a
// call with the mark of the previous one does nothing): the caller names
// the withdrawal or the generation it invalidates for, which must not be
// empty. It is called before pool.json is removed (a removal the server
// applied but the client saw fail is covered too) and when a new generation
// is declared. A graph that is not tracked is left alone.
func (o *Observer) Invalidate(graph types.NamespacedName, mark string) {
	o.mu.Lock()
	defer o.mu.Unlock()
	current, found := o.targets[graph]
	if !found || current.invalidated == mark {
		return
	}
	current.epoch, current.invalidated = o.nextEpoch(), mark
	current.snapshot = nil
	current.last = map[types.UID]lastReading{}
}

// OpenRedeclaration starts graph's re-declaration window now, for the raised
// generation it declared. A window already open for that generation keeps
// its start; a graph that is not tracked is left alone.
func (o *Observer) OpenRedeclaration(graph types.NamespacedName, generation uint64) {
	o.mu.Lock()
	defer o.mu.Unlock()
	current, found := o.targets[graph]
	if !found || (current.redeclared != nil && current.redeclared.Generation == generation) {
		return
	}
	current.redeclared = &Redeclaration{At: o.now(), Generation: generation}
}

// Redeclaration returns graph's re-declaration window while it lasts, false
// when none is open or RedeclarationGrace has passed.
func (o *Observer) Redeclaration(graph types.NamespacedName) (Redeclaration, bool) {
	o.mu.Lock()
	defer o.mu.Unlock()
	current, found := o.targets[graph]
	if !found || current.redeclared == nil {
		return Redeclaration{}, false
	}
	if !o.now().Before(current.redeclared.At.Add(RedeclarationGrace)) {
		current.redeclared = nil
		return Redeclaration{}, false
	}
	return *current.redeclared, true
}

// CloseRedeclaration ends graph's re-declaration window.
func (o *Observer) CloseRedeclaration(graph types.NamespacedName) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if current, found := o.targets[graph]; found {
		current.redeclared = nil
	}
}

// Snapshot returns the latest pass of graph, or false before its first pass.
func (o *Observer) Snapshot(graph types.NamespacedName) (Snapshot, bool) {
	o.mu.Lock()
	defer o.mu.Unlock()
	current, found := o.targets[graph]
	if !found || current.snapshot == nil {
		return Snapshot{}, false
	}
	snapshot := *current.snapshot
	snapshot.Pods = append([]PodReading(nil), current.snapshot.Pods...)
	return snapshot, true
}

// NeedLeaderElection keeps the Observer with the leader, which runs the DGD
// controller it feeds.
func (o *Observer) NeedLeaderElection() bool {
	return true
}

// Start runs passes until ctx ends: every due graph is observed in its own
// goroutine, at most observerPassConcurrency at a time.
func (o *Observer) Start(ctx context.Context) error {
	slots := make(chan struct{}, observerPassConcurrency)
	ticker := time.NewTicker(max(min(o.interval/2, time.Second), 10*time.Millisecond))
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
		case <-o.wake:
		}
		for _, graph := range o.claimDue() {
			select {
			case slots <- struct{}{}:
			case <-ctx.Done():
				return nil
			}
			go func(graph types.NamespacedName) {
				defer func() { <-slots }()
				o.Observe(ctx, graph)
			}(graph)
		}
	}
}

// claimDue marks every due graph in flight and returns them.
func (o *Observer) claimDue() []types.NamespacedName {
	now := o.now()
	o.mu.Lock()
	defer o.mu.Unlock()
	var due []types.NamespacedName
	for graph, current := range o.targets {
		if !o.running[graph] && !now.Before(current.due) {
			o.running[graph] = true
			due = append(due, graph)
		}
	}
	return due
}

// Observe runs one pass for graph: lists its owned relay Pods, scrapes
// every running Pod in parallel within observerPassTimeout, records the
// Snapshot and enqueues the graph when the Snapshot changed. A failed
// listing keeps the previous Snapshot.
func (o *Observer) Observe(ctx context.Context, graph types.NamespacedName) {
	o.mu.Lock()
	current, found := o.targets[graph]
	if !found {
		o.mu.Unlock()
		return
	}
	target, epoch := current.target, current.epoch
	o.mu.Unlock()
	start := o.now()
	passCtx, cancel := context.WithTimeout(ctx, observerPassTimeout)
	defer cancel()

	// Only Pods of the graph's own relay Deployment are read.
	pods, err := OwnedRelayPods(passCtx, o.reader, target)
	if err != nil {
		log.FromContext(ctx).Error(err, "listing L2 relay Pods failed; keeping the last observation", "dgd", graph)
		o.record(ctx, graph, nil, start, epoch)
		return
	}

	// Scrape the running Pods in parallel; each scrape is bounded by its own timeout.
	readings := make([]PodReading, len(pods))
	slots := make(chan struct{}, observerPodConcurrency)
	var wait sync.WaitGroup
	for i := range pods {
		pod := &pods[i]
		readings[i] = PodReading{Pod: pod.Name, UID: pod.UID, Running: pod.Status.Phase == corev1.PodRunning && pod.Status.PodIP != "",
			Terminating: !pod.DeletionTimestamp.IsZero()}
		for _, status := range pod.Status.ContainerStatuses {
			if status.Name == commonconsts.MainContainerName && status.State.Running != nil {
				readings[i].Started = status.State.Running.StartedAt.Time
			}
		}
		if !readings[i].Running {
			continue
		}
		wait.Add(1)
		go func(i int, pod *corev1.Pod) {
			defer wait.Done()
			slots <- struct{}{}
			defer func() { <-slots }()
			membership, err := o.scrape(passCtx, pod)
			if err != nil {
				log.FromContext(ctx).V(1).Info("L2 relay metrics unreadable; the last reading stands in for a while", "dgd", graph, "pod", pod.Name, "error", err.Error())
				return
			}
			readings[i].Scraped, readings[i].Membership = true, membership
		}(i, pod)
	}
	wait.Wait()
	o.record(ctx, graph, readings, start, epoch)
}

// record stores a pass's readings (nil after a failed listing), fills in the
// last good reading of a running Pod whose scrape failed when it is at most
// the reuse window old, drops older and vanished readings, schedules the next
// pass and enqueues the graph when the Snapshot changed. A pass begun at
// another epoch (Invalidate came since, or the entry was replaced) records
// nothing and leaves the entry's schedule alone, so an invalidated graph is
// read again at the next tick.
func (o *Observer) record(ctx context.Context, graph types.NamespacedName, readings []PodReading, start time.Time, epoch uint64) {
	now := o.now()
	o.mu.Lock()
	delete(o.running, graph)
	current, found := o.targets[graph]
	if !found {
		o.mu.Unlock()
		return
	}
	if current.epoch != epoch {
		o.mu.Unlock()
		return
	}
	current.due = now.Add(time.Duration(float64(o.interval) * (1 + observerJitter*(2*rand.Float64()-1))))
	if readings == nil {
		o.mu.Unlock()
		return
	}

	// Remember fresh readings and stand in for failed scrapes within the window.
	seen := make(map[types.UID]bool, len(readings))
	for i := range readings {
		reading := &readings[i]
		seen[reading.UID] = true
		switch {
		case reading.Scraped:
			current.last[reading.UID] = lastReading{membership: reading.Membership, at: now}
		case reading.Running:
			if last, ok := current.last[reading.UID]; ok && now.Sub(last.at) <= o.maxReuse {
				reading.Reused, reading.Membership = true, last.membership
			}
		}
	}
	for uid, last := range current.last {
		if !seen[uid] || now.Sub(last.at) > o.maxReuse {
			delete(current.last, uid)
		}
	}
	sort.Slice(readings, func(i, j int) bool { return readings[i].Pod < readings[j].Pod })
	current.snapshot = &Snapshot{At: start, Pods: readings}
	digest := snapshotDigest(readings)
	changed := digest != current.digest
	current.digest = digest
	o.mu.Unlock()

	// Wake the graph's reconcile only for a change it can act on.
	if !changed {
		return
	}
	select {
	case o.events <- event.GenericEvent{Object: &v1beta1.DynamoGraphDeployment{Name: graph.Name, Namespace: graph.Namespace}}:
	case <-ctx.Done():
	}
}

// D-DEP-12 (SRD MDL-16), D-PRL-09: only Pods of the operator's own relay
// Deployment are read: a Pod that merely carries the relay's labels can
// neither make a pool look routable nor hold its removal.
//
// OwnedRelayPods lists the Pods of target's relay Deployment
// (`<dgd>-l2-relay`) that are not in a terminal phase and whose controller
// chain leads to the DGD: a ReplicaSet of that Deployment, which the DGD
// controls. reader must be the manager cache.
func OwnedRelayPods(ctx context.Context, reader client.Reader, target ObserverTarget) ([]corev1.Pod, error) {
	podList := &corev1.PodList{}
	if err := reader.List(ctx, podList, client.InNamespace(target.Graph.Namespace), client.MatchingLabels(RelayPodSelector(target.Graph.Name))); err != nil {
		return nil, fmt.Errorf("list the relay Pods of DGD %s: %w", target.Graph.Name, err)
	}
	var owned []corev1.Pod
	for i := range podList.Items {
		pod := &podList.Items[i]
		if pod.Status.Phase == corev1.PodSucceeded || pod.Status.Phase == corev1.PodFailed {
			continue
		}
		ok, err := ownedByRelay(ctx, reader, pod, target)
		if err != nil {
			return nil, err
		}
		if ok {
			owned = append(owned, *pod)
		}
	}
	return owned, nil
}

// D-DEP-13 (SRD MDL-17, PRL-02): the relay's identity and declaration outlive
// its Pods, which keep running after their Deployment is deleted, so the
// Deployment can no longer vouch for them.
//
// RelayPodsRemain reports whether any Pod of target's relay Deployment is left
// that is not in a terminal phase: one with the relay's labels whose controller
// is a ReplicaSet named `<deployment>-<pod template hash>`. Unlike
// OwnedRelayPods it does not read the Deployment, which retirement has deleted
// by then; a Pod forged with those labels and owner name can only delay the
// removal of the pool's identity objects, never make a pool look routable.
// reader must be the manager cache.
func RelayPodsRemain(ctx context.Context, reader client.Reader, target ObserverTarget) (bool, error) {
	podList := &corev1.PodList{}
	if err := reader.List(ctx, podList, client.InNamespace(target.Graph.Namespace), client.MatchingLabels(RelayPodSelector(target.Graph.Name))); err != nil {
		return false, fmt.Errorf("list the relay Pods of DGD %s: %w", target.Graph.Name, err)
	}
	for i := range podList.Items {
		pod := &podList.Items[i]
		ref := metav1.GetControllerOf(pod)
		hash := pod.Labels[appsv1.DefaultDeploymentUniqueLabelKey]
		if pod.Status.Phase != corev1.PodSucceeded && pod.Status.Phase != corev1.PodFailed &&
			ref != nil && ref.Kind == kindReplicaSet && hash != "" && ref.Name == RelayName(target.Graph.Name)+"-"+hash {
			return true, nil
		}
	}
	return false, nil
}

// ownedByRelay reports whether pod's controller is a ReplicaSet of the
// relay Deployment of target, and that Deployment is controlled by the DGD
// with target's UID. A missing link is false, not an error. The ReplicaSet
// step is matched by name, as in ownedByGraph.
func ownedByRelay(ctx context.Context, reader client.Reader, pod *corev1.Pod, target ObserverTarget) (bool, error) {
	ref := metav1.GetControllerOf(pod)
	if ref == nil || ref.Kind != kindReplicaSet {
		return false, nil
	}
	hash := pod.Labels[appsv1.DefaultDeploymentUniqueLabelKey]
	deploymentName := RelayName(target.Graph.Name)
	if hash == "" || ref.Name != deploymentName+"-"+hash {
		return false, nil
	}
	deployment := &appsv1.Deployment{}
	if found, err := getLink(ctx, reader, pod.Namespace, deploymentName, "", deployment); !found || err != nil {
		return false, err
	}
	return controlledBy(deployment, target.UID), nil
}

// D-DEP-13 (SRD MDL-17, PRL-02): the pool's wired frontends are found by the
// same chain of ownership, so a Pod that merely carries the component labels
// cannot hold the removal of the pool's identity.
//
// OwnedFrontendPods lists the frontend Pods of target that are not in a
// terminal phase and whose controller chain leads to the DGD: a ReplicaSet
// of a Deployment controlled by a DynamoComponentDeployment that the DGD
// controls (the component and DisaggregatedSet providers), or a PodClique,
// possibly in a PodCliqueScalingGroup, of a PodCliqueSet the DGD controls
// (Grove). reader must be the manager cache with the Pod component index.
//
// Design note: the ReplicaSet step is matched by name (`<deployment>-<pod
// template hash>`) instead of read, so the operator needs no ReplicaSet
// cache; an owner reference can be forged either way by whoever can create
// Pods in the namespace.
func OwnedFrontendPods(ctx context.Context, reader client.Reader, target ObserverTarget) ([]corev1.Pod, error) {
	var owned []corev1.Pod
	for _, frontend := range target.Frontends {
		pods, err := podcontroller.ListComponentPods(ctx, reader, target.Graph.Namespace, target.Graph.Name, frontend)
		if err != nil {
			return nil, err
		}
		for i := range pods {
			pod := &pods[i]
			if pod.Status.Phase == corev1.PodSucceeded || pod.Status.Phase == corev1.PodFailed {
				continue
			}
			ok, err := ownedByGraph(ctx, reader, pod, target.UID)
			if err != nil {
				return nil, err
			}
			if ok {
				owned = append(owned, *pod)
			}
		}
	}
	return owned, nil
}

// ownedByGraph reports whether pod's controller chain reaches the DGD with
// UID graph. A missing link is false, not an error.
func ownedByGraph(ctx context.Context, reader client.Reader, pod *corev1.Pod, graph types.UID) (bool, error) {
	ref := metav1.GetControllerOf(pod)
	if ref == nil {
		return false, nil
	}
	namespace := pod.Namespace
	switch ref.Kind {
	case kindReplicaSet:
		// A Deployment names its ReplicaSets `<deployment>-<pod template hash>`.
		hash := pod.Labels[appsv1.DefaultDeploymentUniqueLabelKey]
		if hash == "" || !strings.HasSuffix(ref.Name, "-"+hash) {
			return false, nil
		}
		deployment := &appsv1.Deployment{}
		if found, err := getLink(ctx, reader, namespace, strings.TrimSuffix(ref.Name, "-"+hash), "", deployment); !found || err != nil {
			return false, err
		}
		dcdRef := metav1.GetControllerOf(deployment)
		if dcdRef == nil || dcdRef.Kind != "DynamoComponentDeployment" {
			return false, nil
		}
		dcd := &v1beta1.DynamoComponentDeployment{}
		if found, err := getLink(ctx, reader, namespace, dcdRef.Name, dcdRef.UID, dcd); !found || err != nil {
			return false, err
		}
		return controlledBy(dcd, graph), nil
	case "PodClique":
		clique := &grovev1alpha1.PodClique{}
		if found, err := getLink(ctx, reader, namespace, ref.Name, ref.UID, clique); !found || err != nil {
			return false, err
		}
		parent := metav1.GetControllerOf(clique)
		if parent != nil && parent.Kind == "PodCliqueScalingGroup" {
			group := &grovev1alpha1.PodCliqueScalingGroup{}
			if found, err := getLink(ctx, reader, namespace, parent.Name, parent.UID, group); !found || err != nil {
				return false, err
			}
			parent = metav1.GetControllerOf(group)
		}
		if parent == nil || parent.Kind != "PodCliqueSet" {
			return false, nil
		}
		set := &grovev1alpha1.PodCliqueSet{}
		if found, err := getLink(ctx, reader, namespace, parent.Name, parent.UID, set); !found || err != nil {
			return false, err
		}
		return controlledBy(set, graph), nil
	}
	return false, nil
}

// getLink reads one link of a controller chain into object. It reports false
// when the object is gone or, with a non-empty uid, is another incarnation.
func getLink(ctx context.Context, reader client.Reader, namespace, name string, uid types.UID, object client.Object) (bool, error) {
	if err := reader.Get(ctx, client.ObjectKey{Namespace: namespace, Name: name}, object); err != nil {
		if apierrors.IsNotFound(err) {
			return false, nil
		}
		return false, fmt.Errorf("read %T %s/%s of an L2 relay Pod's controller chain: %w", object, namespace, name, err)
	}
	return uid == "" || object.GetUID() == uid, nil
}

// controlledBy reports whether object's controller has UID graph.
func controlledBy(object metav1.Object, graph types.UID) bool {
	ref := metav1.GetControllerOf(object)
	return ref != nil && ref.UID == graph
}

// snapshotDigest is what a reconcile reads from a pass: per Pod, whether it
// runs, is being deleted and when it started, how its membership is known,
// the counts, the refusal codes and the withdrawal. Pass times are left out, so an unchanged pass enqueues nothing.
func snapshotDigest(readings []PodReading) string {
	var digest strings.Builder
	for _, reading := range readings {
		membership := reading.Membership
		listed := int64(-1)
		if membership.Listed != nil {
			listed = *membership.Listed
		}
		withdrawal := "-"
		if membership.Withdrawal != nil {
			withdrawal = fmt.Sprintf("%s@%d", membership.Withdrawal.Cause, membership.Withdrawal.Generation)
		}
		fmt.Fprintf(&digest, "%s/%s:%t,%t,%t,%t,%d,%t,%d,%d,%d,%d,%d,%s,", reading.Pod, reading.UID, reading.Running, reading.Scraped, reading.Reused,
			reading.Terminating, reading.Started.Unix(), membership.Proxy, membership.Joining, membership.Member, membership.NotMember, membership.Unresponsive, listed, withdrawal)
		for _, code := range slices.Sorted(maps.Keys(membership.Refusals)) {
			fmt.Fprintf(&digest, "%s=%d,", code, membership.Refusals[code])
		}
		digest.WriteString(";")
	}
	return digest.String()
}
