// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

// The L2 pool of a DynamoGraphDeployment (SDD 5): declaration, identity,
// platform settings, status and removal. Implements D-DEP-03, D-DEP-08,
// D-DEP-10 to D-DEP-14 and D-DEP-16 on the reconcile side; rendering, the
// file format and the membership Observer live in
// internal/controller/components/l2. Every workload program runs this
// reconciler after its shared resources and before it renders the frontend,
// and the outer controller runs it for a deleting DGD. It never waits on a
// frontend's network: membership comes from the Observer's latest pass.

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"sort"
	"strings"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/l2"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
)

// Event reasons of the L2 removal flow, emitted on the DGD when pool.json is
// removed and when the finalizer is released.
const (
	// eventReasonPoolRedeclared: a pool withdrawn in place was declared again
	// with a raised generation (the Pylon Operator's reason).
	eventReasonPoolRedeclared = "PoolRedeclared"
	// eventReasonPoolWithdrawing: pool.json was removed from the declaration
	// ConfigMap; the frontends withdraw the pool (the Pylon Operator's reason).
	eventReasonPoolWithdrawing = "PoolWithdrawing"
	// eventReasonPoolWithdrawn: every relay replica has left the pool.
	eventReasonPoolWithdrawn = "PoolWithdrawn"
	// eventReasonPoolWithdrawalTimedOut: at the bound a replica was still a
	// member, or its membership could not be read.
	eventReasonPoolWithdrawalTimedOut = "PoolWithdrawalTimedOut"
	// eventReasonPoolDeclarationNotRemoved: pool.json could not be removed
	// until the bound.
	eventReasonPoolDeclarationNotRemoved = "PoolDeclarationNotRemoved"
	// eventReasonImplausibleGeneration: the declaration ConfigMap held a
	// generation the operator never writes (a tenant write), which was not
	// taken as the floor and was replaced.
	eventReasonImplausibleGeneration = "ImplausibleGeneration"
)

// maxRetentionRequeue caps the backoff of a retained, empty declaration
// ConfigMap: a wired Pod's replacement also reconciles the DGD, so the
// requeue is only a fallback.
const maxRetentionRequeue = 5 * time.Minute

// dgdL2Result is the L2 outcome a program publishes: the three conditions
// (nil removes a condition), status.l2 (nil leaves it unchanged), the
// status-transition events Status represents, emitted once it is persisted,
// and when to look again. KeepConditions leaves the conditions as they are,
// after an error that settled nothing new.
type dgdL2Result struct {
	Accepted       *metav1.Condition
	Routable       *metav1.Condition
	Coverage       *metav1.Condition
	KeepConditions bool
	Status         *nvidiacomv1beta1.L2Status
	Events         []workloadProgramEvent
	RequeueAfter   time.Duration
}

// dgdL2Reconciler owns the L2 pool objects of a DGD (ServiceAccount
// `<dgd>-l2`, ConfigMaps `<dgd>-l2` and `<dgd>-l2-platform`, and the discovery
// RoleBinding), the `l2.nvidia.com/pool` finalizer and status.l2.
type dgdL2Reconciler struct {
	dgdResourceSyncer
	config   *configv1alpha1.OperatorConfiguration
	observer *l2.Observer
}

// newDGDL2Reconciler builds the L2 reconciler. kubeClient must read through the
// manager cache; config and observer must not be nil.
func newDGDL2Reconciler(
	kubeClient client.Client,
	recorder events.EventRecorder,
	config *configv1alpha1.OperatorConfiguration,
	observer *l2.Observer,
) *dgdL2Reconciler {
	return &dgdL2Reconciler{dgdResourceSyncer: newDGDResourceSyncer(kubeClient, recorder), config: config, observer: observer}
}

// D-DEP-14 (SRD MDL-18, SVC-04): level-based and idempotent: every call derives
// the pool's state from the DGD, its status, its namespace, the owned objects
// and the Observer's latest pass.
//
// Reconcile converges the L2 pool of dgd: declares it (objects first, then the
// finalizer that wires the frontend), withdraws it (key removed, then the
// finalizer released once the frontends left L2 or the bound expired), or
// removes leftovers. It mutates only dgd's finalizers, which it persists. Its
// result is meaningful also with an error. A graph that neither sets spec.l2
// nor holds the finalizer returns at once and never uses the Observer. dgd
// must not be nil.
func (r *dgdL2Reconciler) Reconcile(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) (dgdL2Result, error) {
	platform := &r.config.L2
	key := client.ObjectKeyFromObject(dgd)

	// D-DEP-08 (SRD MDL-12, MDL-13): only a live DGD with spec.l2 asks for a
	// pool; the namespace's routing key is read only where L2 is configured.
	var resolution *l2.Resolution
	if dgd.DeletionTimestamp.IsZero() && dgd.Spec.L2 != nil {
		var namespaceLabels map[string]string
		if platform.Enabled() {
			namespace := &corev1.Namespace{}
			if err := r.Get(ctx, client.ObjectKey{Name: dgd.Namespace}, namespace); err != nil {
				return dgdL2Result{KeepConditions: true}, fmt.Errorf("read namespace %s for its L2 routing key: %w", dgd.Namespace, err)
			}
			namespaceLabels = namespace.Labels
		}
		current, err := r.currentDeclaration(ctx, dgd)
		if err != nil {
			return dgdL2Result{KeepConditions: true}, err
		}
		generation, ignored := l2.NextGeneration(dgd, dgd.Status.L2, current, time.Now())
		resolved := l2.ResolveDeclaration(dgd, namespaceLabels, servedModelNames(dgd), platform, generation)
		resolution = &resolved

		// D-PRL-09, D-DEP-10: a graph the relay cannot serve is refused, with no relay.
		var relay *l2.RelayInputs
		var feedMissing bool
		if resolved.Declaration != nil {
			var refusal *l2.Resolution
			relay, refusal, err = r.resolveRelay(dgd)
			if err != nil {
				return dgdL2Result{KeepConditions: true}, err
			}
			if refusal != nil {
				resolved = *refusal
			}
		}

		// D-PXY-15: the feed certificate is a prerequisite. A pool not wired yet
		// waits for it; one already wired reports it and keeps serving.
		if resolved.Declaration != nil {
			exists, err := r.feedCertificateExists(ctx, dgd)
			if err != nil {
				return dgdL2Result{KeepConditions: true}, err
			}
			feedMissing = !exists
			if feedMissing && !controllerutil.ContainsFinalizer(dgd, l2.Finalizer) {
				resolved = l2.Resolution{Reason: nvidiacomv1beta1.DGDL2ReasonFeedCertificateMissing, Message: "the frontends' accounting-feed certificate is missing: " + feedCertificateMissing(dgd)}
			}
		}

		// An accepted declaration is rendered and wires the frontend.
		if resolved.Declaration != nil {
			var implausible *uint64
			if ignored {
				implausible = current.Generation
			}
			if feedMissing {
				resolved.Message += "; " + feedCertificateMissing(dgd) + ": the frontends run without their accounting feed (degraded: the relay publishes no pool totals) until it exists"
			}
			return r.reconcileDeclared(ctx, dgd, resolution, relay, !feedMissing, implausible)
		}
	}

	// D-DEP-13 (SRD MDL-17, PRL-02): a wired frontend withdraws before it is unwired.
	if controllerutil.ContainsFinalizer(dgd, l2.Finalizer) {
		return r.reconcileWithdrawal(ctx, dgd, resolution)
	}

	// Neither declared nor wired: a graph that never declared a pool has no L2
	// state, unless its status was lost while the pool's objects remain.
	if resolution == nil && dgd.Status.L2 == nil {
		retained, err := r.controlsPoolIdentity(ctx, dgd)
		if err != nil {
			return dgdL2Result{KeepConditions: true}, err
		}
		if !retained {
			return dgdL2Result{}, nil
		}
	}

	// After an in-place withdrawal (or a refusal) remove what the pool left
	// once nothing uses it any more.
	r.observer.Untrack(key)
	pending, err := r.retirePool(ctx, dgd)
	if err != nil {
		return dgdL2Result{KeepConditions: true}, err
	}
	result := dgdL2Result{}
	if pending {
		result.RequeueAfter = retentionRequeue(dgd.Status.L2, platform.StatusInterval.Duration, time.Now())
	}
	if resolution != nil {
		accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionFalse, resolution.Reason, resolution.Message)
		routable, coverage := l2.NotAccepted(dgd.Generation)
		result.Accepted, result.Routable, result.Coverage = &accepted, &routable, &coverage
	}
	return result, nil
}

// D-DEP-13 (SRD MDL-17, PRL-02), D-DEP-10 (SRD MDL-14, PSA-08): the pool's
// objects outlive every Pod that uses them. A deleted ConfigMap leaves a
// mounted file in place, and a ServiceAccount created again under the same
// name has a new UID, so a wired Pod's token of the deleted one is refused
// (its Kubernetes discovery gets Unauthorized and it never becomes Ready).
//
// retirePool deletes the pool's objects that dgd controls (the relay
// Deployment at once; then the relay's and the pool's ServiceAccounts,
// the discovery and relay RoleBindings and Role, the feed NetworkPolicy, the
// platform ConfigMap and the declaration ConfigMap, and the feed's
// ClusterRoleBinding) once spec.l2 is gone and no owned frontend Pod runs as
// the pool identity (a wired Pod of the old template) and no relay Pod is
// left; it reports pending while such a Pod runs. While spec.l2 is set (and refused) it keeps them,
// so a declaration accepted again reuses the same ServiceAccount. While a
// wired Pod runs, a declaration ConfigMap that still holds `pool.json` is
// emptied; a failure to empty it (an immutable ConfigMap, say) is logged and
// does not keep it once the last wired Pod is gone. On the DGD's deletion
// garbage collection removes the objects instead. dgd must not be nil.
func (r *dgdL2Reconciler) retirePool(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) (pending bool, err error) {
	// A deleting DGD's namespaced objects go with it; the cluster-scoped feed
	// binding has no owner, so it is deleted here (the finalizer flow did already
	// when it ran; this covers a DGD deleted before it held the finalizer).
	if !dgd.DeletionTimestamp.IsZero() {
		return false, r.deleteFeedClusterRoleBinding(ctx, dgd)
	}

	// Which owned frontend Pods still run as the pool identity.
	pods, err := l2.OwnedFrontendPods(ctx, r, observerTarget(dgd))
	if err != nil {
		return false, err
	}
	wired := false
	for i := range pods {
		wired = wired || pods[i].Spec.ServiceAccountName == l2.ServiceAccountName(dgd.Name)
	}

	// D-DEP-13 (SRD MDL-17, PRL-02), D-PRL-09: the pool left L2 before this runs
	// (its finalizer is released, or it never was declared), so the relay stops
	// now; its Pods mount the declaration and run as its ServiceAccount, so
	// those stay until they are gone. A live DGD that declares the pool again
	// gets the Deployment back from writeRelay.
	if dgd.DeletionTimestamp.IsZero() {
		if err := r.deleteRelayWorkload(ctx, dgd); err != nil {
			return true, err
		}
	}
	relayRuns, err := l2.RelayPodsRemain(ctx, r, observerTarget(dgd))
	if err != nil {
		return true, err
	}
	wired = wired || relayRuns

	// A wired Pod still mounts the declaration: keep it, without the key.
	if wired {
		configMap := &corev1.ConfigMap{}
		err := r.Get(ctx, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.DeclarationConfigMapName(dgd.Name)}, configMap)
		if client.IgnoreNotFound(err) != nil {
			return true, fmt.Errorf("read the L2 declaration ConfigMap: %w", err)
		}
		if _, declared := configMap.Data[l2.DeclarationFileKey]; err == nil && declared && metav1.IsControlledBy(configMap, dgd) {
			if _, err := r.removeDeclaration(ctx, dgd, false); err != nil {
				log.FromContext(ctx).Error(err, "removing pool.json from the retained L2 declaration ConfigMap failed; it is deleted once no wired frontend Pod mounts it", "dgd", dgd.Name)
			}
		}
	}
	if wired || dgd.Spec.L2 != nil || !dgd.DeletionTimestamp.IsZero() {
		return wired, nil
	}

	// Nothing uses the pool any more.
	return false, r.deletePoolObjects(ctx, dgd)
}

// D-DEP-13 (SRD MDL-17): with status.l2 lost, the pool's retained objects
// are still found and retired.
//
// controlsPoolIdentity reports whether dgd controls the ServiceAccount
// `<dgd>-l2`, one cached read. deletePoolObjects deletes it last, so while
// any other pool object remains, it does too. dgd must not be nil.
func (r *dgdL2Reconciler) controlsPoolIdentity(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) (bool, error) {
	identity := &corev1.ServiceAccount{}
	err := r.Get(ctx, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.ServiceAccountName(dgd.Name)}, identity)
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("read the L2 pool ServiceAccount: %w", err)
	}
	return metav1.IsControlledBy(identity, dgd), nil
}

// D-DEP-13 (SRD MDL-17): the retained declaration waits on a rollout, so its
// requeue backs off with the time since the withdrawal started.
//
// retentionRequeue returns when to look again at a retained declaration
// ConfigMap: the time since status.withdrawnAt, at least interval and at
// most maxRetentionRequeue; interval without a recorded withdrawal (status nil
// or withdrawnAt unset).
func retentionRequeue(status *nvidiacomv1beta1.L2Status, interval time.Duration, now time.Time) time.Duration {
	if status == nil || status.WithdrawnAt == nil {
		return interval
	}
	return min(max(interval, now.Sub(status.WithdrawnAt.Time)), maxRetentionRequeue)
}

// currentDeclaration reads what dgd's declaration ConfigMap holds now, for
// the generation floor. A ConfigMap dgd does not control (for example one of
// an earlier DGD of the same name, not yet garbage-collected) counts as
// absent. dgd must not be nil.
func (r *dgdL2Reconciler) currentDeclaration(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) (*l2.CurrentDeclaration, error) {
	configMap := &corev1.ConfigMap{}
	err := r.Get(ctx, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.DeclarationConfigMapName(dgd.Name)}, configMap)
	if apierrors.IsNotFound(err) {
		return &l2.CurrentDeclaration{}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read the L2 declaration ConfigMap: %w", err)
	}
	if !metav1.IsControlledBy(configMap, dgd) {
		return &l2.CurrentDeclaration{}, nil
	}
	current := &l2.CurrentDeclaration{Exists: true}
	if file, found := configMap.Data[l2.DeclarationFileKey]; found {
		current.Declared = true
		current.Generation = l2.DeclaredGeneration(file)
	}
	return current, nil
}

// D-DEP-10 (SRD MDL-01, MDL-14, PSA-08), D-DEP-11 (SRD MDL-15): identity,
// platform settings and declaration exist before the finalizer wires the
// frontend, so a wired frontend always finds its files.
//
// reconcileDeclared writes the pool's objects for an accepted resolution,
// holds the finalizer, records the generation and the declaration time in
// status.l2 and reports the conditions from the Observer's latest pass. An
// object of the pool that dgd does not control is reported as L2Accepted
// False with reason ObjectConflict, not as an error, so the rest of the graph
// still reconciles. relay is the pool relay's resolved inputs, written with
// the pool's objects; feedCertificate is whether the feed's certificate Secret
// exists, recorded in status.l2.feedCertificate (and in dgd's status in memory,
// which the frontend rendered later in the same pass reads: the frontend is
// rendered with its feed settings only while the Secret exists). implausible is the tenant-written generation in the
// declaration ConfigMap that NextGeneration ignored, nil when there is none.
// dgd, relay and resolution.Declaration must not be nil.
func (r *dgdL2Reconciler) reconcileDeclared(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, resolution *l2.Resolution, relay *l2.RelayInputs, feedCertificate bool, implausible *uint64) (dgdL2Result, error) {
	declaration := resolution.Declaration
	now := time.Now()
	written, err := r.writeDeclared(ctx, dgd, declaration, relay)
	if conflict, ok := errors.AsType[*commoncontroller.OwnershipConflictError](err); ok {
		accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionFalse, nvidiacomv1beta1.DGDL2ReasonObjectConflict, conflict.Error())
		routable, coverage, _ := r.membershipConditions(dgd, l2.Declared{})
		return dgdL2Result{Accepted: &accepted, Routable: &routable, Coverage: &coverage, RequeueAfter: r.config.L2.StatusInterval.Duration}, nil
	}
	if err != nil {
		return dgdL2Result{KeepConditions: true}, err
	}

	// D-DEP-03 (SRD MDL-01): a tenant-written generation is never adopted. It is
	// reported when the declaration replaces it, so once per tenant write.
	if implausible != nil && written && r.recorder != nil {
		r.recorder.Eventf(dgd, nil, corev1.EventTypeWarning, eventReasonImplausibleGeneration, "Declare",
			"Ignored generation %d in ConfigMap %q: more than %s ahead of the clock or above %d, so not written by the operator; declared generation %d",
			*implausible, l2.DeclarationConfigMapName(dgd.Name), l2.MaxGenerationLead, int64(math.MaxInt64), declaration.Generation)
	}

	// D-DEP-03 (SRD MDL-01), D-PRL-02 (SRD PRL-02): the stamped generation is
	// kept and never lowered; NextGeneration never exceeds MaxInt64.
	status := &nvidiacomv1beta1.L2Status{
		PoolID:     l2.PoolID(dgd, &r.config.L2),
		RoutingKey: declaration.RoutingKey,
		Generation: int64(min(declaration.Generation, uint64(math.MaxInt64))),

		FeedCertificate: feedCertificate,
	}

	// D-DEP-13 (SRD MDL-17), D-DEP-12 (SRD MDL-16): declaredAt is when the
	// current generation was declared. It moves with a new generation, and with
	// a declaration whose earlier status write was lost, so a withdrawnAt from
	// before it is known as stale; a tuning change (models, features, weight)
	// keeps it, so it never restarts the DeclarationNotApplied clock.
	previous := dgd.Status.L2
	newGeneration := previous == nil || previous.Generation != status.Generation
	switch {
	case newGeneration, previous.DeclaredAt == nil, previous.WithdrawnAt != nil:
		status.DeclaredAt = &metav1.Time{Time: now}
	default:
		status.DeclaredAt = previous.DeclaredAt.DeepCopy()
	}

	// D-DEP-12 (SRD MDL-16, OBS-11): a new generation's frontends are judged
	// only by readings begun after it was declared, and a pool declared with a
	// new generation, the first time or again, is Pending, not unroutable,
	// until a read shows a member; a tuning change (same generation) does
	// neither. Decided from status, not from this reconcile's write, so a
	// declaration written by a reconcile that failed afterwards still counts.
	key := client.ObjectKeyFromObject(dgd)
	r.observer.Track(observerTarget(dgd))
	var transitions []workloadProgramEvent
	if newGeneration {
		r.observer.Invalidate(key, fmt.Sprintf("generation %d", status.Generation))
		r.observer.OpenRedeclaration(key, declaration.Generation)
		if previous != nil && previous.Generation > 0 {
			transitions = append(transitions, workloadProgramEvent{Type: corev1.EventTypeNormal, Reason: eventReasonPoolRedeclared, Message: fmt.Sprintf(
				"Declared the pool again in ConfigMap %q with generation %d, raised after the in-place withdrawal so that Stargate admits it at once",
				l2.DeclarationConfigMapName(dgd.Name), declaration.Generation)})
		}
	}

	// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): membership from the Observer, never
	// read here; a refused announcement names Stargate's refusal code.
	message := resolution.Message
	if snapshot, observed := r.observer.Snapshot(key); observed {
		if refusals := snapshot.RefusalMessage(); refusals != "" {
			message += "; " + refusals
		}
	}
	accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionTrue, resolution.Reason, message)
	routable, coverage, requeue := r.membershipConditions(dgd, l2.Declared{Generation: declaration.Generation, At: status.DeclaredAt.Time})
	dgd.Status.L2 = status.DeepCopy()
	return dgdL2Result{Accepted: &accepted, Routable: &routable, Coverage: &coverage, Status: status, Events: transitions, RequeueAfter: requeue}, nil
}

// writeDeclared writes the pool identity, its discovery grant, the platform
// settings, the declaration and the relay (writeRelay), then holds the
// finalizer. written reports that the declaration ConfigMap was created or
// changed. dgd, declaration and relay must not be nil.
func (r *dgdL2Reconciler) writeDeclared(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, declaration *l2.PoolDeclaration, relay *l2.RelayInputs) (written bool, err error) {
	// The pool identity keeps the pull secrets the frontend would otherwise have used.
	pullSecrets, err := r.frontendPullSecrets(ctx, dgd)
	if err != nil {
		return false, err
	}
	if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*corev1.ServiceAccount, bool, error) {
		return l2.RenderServiceAccount(dgd, pullSecrets), false, nil
	}); err != nil {
		return false, fmt.Errorf("sync the L2 pool ServiceAccount: %w", err)
	}
	if commoncontroller.IsK8sDiscoveryEnabled(r.config.Discovery.Backend, dgd.Annotations) {
		if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*rbacv1.RoleBinding, bool, error) {
			return l2.RenderDiscoveryRoleBinding(dgd), false, nil
		}); err != nil {
			return false, fmt.Errorf("sync the L2 pool discovery RoleBinding: %w", err)
		}
	} else if err := r.deleteIfControlledBy(ctx, dgd, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.DiscoveryRoleBindingName(dgd.Name)}, &rbacv1.RoleBinding{}, "RoleBinding"); err != nil {
		return false, err
	}

	// Platform settings, then the declaration file itself.
	if _, err := r.syncConfigMap(ctx, dgd, l2.RenderPlatformConfigMap(dgd, &r.config.L2)); err != nil {
		return false, err
	}
	file, err := l2.RenderDeclarationFile(declaration)
	if err != nil {
		return false, err
	}
	written, err = r.syncConfigMap(ctx, dgd, l2.RenderDeclarationConfigMap(dgd, file))
	if err != nil {
		return false, err
	}

	// The finalizer is the durable marker that the frontend is wired. It goes on
	// before the relay's objects, the cluster-scoped binding among them, so a DGD
	// deleted at any point after that write has the finalizer flow delete it.
	if !controllerutil.ContainsFinalizer(dgd, l2.Finalizer) {
		controllerutil.AddFinalizer(dgd, l2.Finalizer)
		if err := r.Update(ctx, dgd); err != nil {
			return written, fmt.Errorf("add the %s finalizer: %w", l2.Finalizer, err)
		}
	}

	// D-PRL-09, D-PXY-15: the relay and the feed's protection.
	return written, r.writeRelay(ctx, dgd, relay, pullSecrets)
}

// D-DEP-10 (SRD PSA-08): the frontend runs as the pool identity, so the pull
// secrets of the ServiceAccount it would otherwise run as move with it.
//
// frontendPullSecrets returns the imagePullSecrets of the ServiceAccount dgd's
// frontend would run as without L2: none with Kubernetes discovery (the
// operator's discovery ServiceAccount has none), else the namespace's Dynamo
// component ServiceAccount (first by name), else `default`. dgd must not be
// nil.
func (r *dgdL2Reconciler) frontendPullSecrets(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) ([]corev1.LocalObjectReference, error) {
	if commoncontroller.IsK8sDiscoveryEnabled(r.config.Discovery.Backend, dgd.Annotations) {
		return nil, nil
	}
	accounts := &corev1.ServiceAccountList{}
	if err := r.List(ctx, accounts, client.InNamespace(dgd.Namespace), client.MatchingLabels{commonconsts.KubeLabelDynamoComponentPod: commonconsts.KubeLabelValueTrue}); err != nil {
		return nil, fmt.Errorf("list the Dynamo component ServiceAccounts: %w", err)
	}
	if len(accounts.Items) > 0 {
		sort.Slice(accounts.Items, func(i, j int) bool { return accounts.Items[i].Name < accounts.Items[j].Name })
		return accounts.Items[0].ImagePullSecrets, nil
	}
	fallback := &corev1.ServiceAccount{}
	err := r.Get(ctx, types.NamespacedName{Namespace: dgd.Namespace, Name: DefaultServiceAccountName}, fallback)
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read the default ServiceAccount: %w", err)
	}
	return fallback.ImagePullSecrets, nil
}

// D-DEP-13 (SRD MDL-17, PRL-02), D-PRL-02 (SRD PRL-02): remove `pool.json`
// (never the ConfigMap), wait until every running relay replica was read in
// one pass and is a member of nothing, or the bound expires, then release the
// finalizer so the wiring and, on deletion, the owned objects go.
//
// The bound starts at the DGD's deletion, or at the in-place withdrawal
// recorded in status.l2.withdrawnAt, never at a write, and it is checked
// first: past it, nothing holds the finalizer, neither a member replica, nor
// unreadable metrics, nor a write that keeps failing. In a terminating
// namespace, or for a deleting DGD whose ConfigMap is gone, the key is
// already gone and nothing is recreated.
//
// reconcileWithdrawal withdraws a wired pool that is no longer declared.
// resolution is the refusal of a still-set spec.l2, or nil when spec.l2 is
// removed or dgd is deleting. dgd must not be nil.
func (r *dgdL2Reconciler) reconcileWithdrawal(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, resolution *l2.Resolution) (dgdL2Result, error) {
	platform := &r.config.L2
	deleting := !dgd.DeletionTimestamp.IsZero()
	now := time.Now()

	// D-DEP-12 (SRD MDL-16, OBS-11): no declaration is rendered, so a
	// re-declaration window ends.
	r.observer.CloseRedeclaration(client.ObjectKeyFromObject(dgd))

	// The bound comes from durable state, not from a write that may fail.
	status := &nvidiacomv1beta1.L2Status{}
	if dgd.Status.L2 != nil {
		status = dgd.Status.L2.DeepCopy()
	}

	// D-DEP-03 (SRD MDL-01): carry the declared generation into status before
	// the key goes, so the floor survives a lost status; a tenant-written value
	// is not carried. Best effort: a failed read must not hold the bound.
	current, err := r.currentDeclaration(ctx, dgd)
	if err != nil {
		log.FromContext(ctx).V(1).Info("reading the declared L2 generation failed", "dgd", dgd.Name, "error", err.Error())
		current = &l2.CurrentDeclaration{}
	}
	if declared, _ := current.TrustedGeneration(now); declared != nil && int64(*declared) > status.Generation {
		status.Generation = int64(*declared)
	}
	status.PoolID, status.RoutingKey = l2.PoolID(dgd, platform), ""

	// A withdrawnAt from before the last declaration belongs to an earlier
	// withdrawal (its status write was lost) and restarts now; a current one
	// stands, also while pool.json cannot be removed.
	start := now
	switch {
	case deleting:
		start = dgd.DeletionTimestamp.Time
	case status.WithdrawnAt != nil && (status.DeclaredAt == nil || !status.WithdrawnAt.Before(status.DeclaredAt)):
		start = status.WithdrawnAt.Time
	default:
		status.WithdrawnAt = &metav1.Time{Time: now}
	}
	deadline := start.Add(platform.WithdrawalTimeout.Duration)
	expired := !now.Before(deadline)
	withdrawing := func() *metav1.Condition {
		reason, message := nvidiacomv1beta1.DGDL2ReasonWithdrawing, "the pool declaration was removed"
		if resolution != nil {
			reason, message = resolution.Reason, resolution.Message
		}
		message = fmt.Sprintf("%s; withdrawing pool %s from L2 since %s; the finalizer %s is released when every running relay replica is read as having left the pool, at the latest at %s",
			message, l2.PoolID(dgd, platform), start.UTC().Format(time.RFC3339), l2.Finalizer, deadline.UTC().Format(time.RFC3339))
		condition := l2AcceptedCondition(dgd.Generation, metav1.ConditionFalse, reason, message)
		return &condition
	}

	// D-DEP-13 (SRD MDL-17, PRL-02): no reading begun before the key goes counts
	// as evidence. Invalidated before the write, so a removal the server applied
	// but the client saw fail is covered too, and once per withdrawal, so a
	// removal that keeps failing does not discard every later pass.
	if current.Declared {
		r.observer.Invalidate(client.ObjectKeyFromObject(dgd), "withdrawal from "+start.UTC().Format(time.RFC3339Nano))
	}

	// Remove the key; past the bound a failure no longer holds the finalizer.
	// The membership conditions stay through a failure, so an intermittent
	// one produces no repeated events.
	removed, removeErr := r.removeDeclaration(ctx, dgd, deleting)
	if removeErr != nil && !expired {
		routable, coverage, _ := r.membershipConditions(dgd, l2.Declared{})
		return dgdL2Result{Accepted: withdrawing(), Routable: &routable, Coverage: &coverage, Status: status,
			RequeueAfter: min(platform.StatusInterval.Duration, deadline.Sub(now))}, removeErr
	}
	if removed && current.Declared && r.recorder != nil {
		r.recorder.Eventf(dgd, nil, corev1.EventTypeNormal, eventReasonPoolWithdrawing, "Withdraw",
			"Removed %s from ConfigMap %q; waiting until every running relay replica has left pool %s, at the latest until %s",
			l2.DeclarationFileKey, l2.DeclarationConfigMapName(dgd.Name), l2.PoolID(dgd, platform), deadline.UTC().Format(time.RFC3339))
	}

	// Wait for positive evidence, of the withdrawal of the last declared
	// generation, from one pass that started after the withdrawal.
	r.observer.Track(observerTarget(dgd))
	snapshot, observed := r.observer.Snapshot(client.ObjectKeyFromObject(dgd))
	withdrawn := observed && snapshot.Withdrawn(start, uint64(max(status.Generation, 0)))
	if !expired && !withdrawn {
		routable, coverage, _ := r.membershipConditions(dgd, l2.Declared{})
		return dgdL2Result{Accepted: withdrawing(), Routable: &routable, Coverage: &coverage, Status: status,
			RequeueAfter: min(platform.StatusInterval.Duration, deadline.Sub(now))}, nil
	}

	// D-DEP-13: the feed's cluster-scoped grant has no owner reference to collect
	// it, so it goes before the finalizer does, and a failure retries.
	if err := r.deleteFeedClusterRoleBinding(ctx, dgd); err != nil {
		routable, coverage, _ := r.membershipConditions(dgd, l2.Declared{})
		return dgdL2Result{Accepted: withdrawing(), Routable: &routable, Coverage: &coverage, Status: status}, err
	}
	controllerutil.RemoveFinalizer(dgd, l2.Finalizer)
	if err := r.Update(ctx, dgd); err != nil {
		routable, coverage, _ := r.membershipConditions(dgd, l2.Declared{})
		return dgdL2Result{Accepted: withdrawing(), Routable: &routable, Coverage: &coverage, Status: status}, fmt.Errorf("release the %s finalizer: %w", l2.Finalizer, err)
	}
	r.observer.Untrack(client.ObjectKeyFromObject(dgd))
	r.recordReleaseEvent(dgd, withdrawn, removeErr, platform.WithdrawalTimeout.Duration)

	// The pool is gone: report a remaining refusal (L2Accepted False, L2Routable
	// NotAccepted, L2Coverage NotRoutable), else nothing, since spec.l2 is gone.
	// In place, its objects stay while spec.l2 is set or a wired Pod uses them;
	// on deletion garbage collection removes them.
	result := dgdL2Result{Status: status}
	if !deleting {
		pending, err := r.retirePool(ctx, dgd)
		if err != nil {
			log.FromContext(ctx).V(1).Info("retiring the L2 pool objects failed; retrying", "dgd", dgd.Name, "error", err.Error())
			pending = true
		}
		if pending {
			result.RequeueAfter = retentionRequeue(status, platform.StatusInterval.Duration, now)
		}
	}
	if resolution != nil {
		accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionFalse, resolution.Reason, resolution.Message)
		routable, coverage := l2.NotAccepted(dgd.Generation)
		result.Accepted, result.Routable, result.Coverage = &accepted, &routable, &coverage
	}
	return result, nil
}

// removeDeclaration removes `pool.json` from dgd's declaration ConfigMap;
// written reports that it created or changed the ConfigMap. A live DGD's
// missing ConfigMap is recreated without the key, since a deleted ConfigMap
// leaves the mounted file in place; for a deleting DGD a missing ConfigMap is
// already gone, and a namespace that is terminating refuses the create: both
// count as removed. dgd must not be nil.
func (r *dgdL2Reconciler) removeDeclaration(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, deleting bool) (written bool, err error) {
	if deleting {
		err := r.Get(ctx, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.DeclarationConfigMapName(dgd.Name)}, &corev1.ConfigMap{})
		if apierrors.IsNotFound(err) {
			return false, nil
		}
		if err != nil {
			return false, fmt.Errorf("read the L2 declaration ConfigMap: %w", err)
		}
	}
	written, err = r.syncConfigMap(ctx, dgd, l2.RenderWithdrawnDeclarationConfigMap(dgd))
	if apierrors.HasStatusCause(err, corev1.NamespaceTerminatingCause) {
		return false, nil
	}
	return written, err
}

// recordReleaseEvent emits the event of a released finalizer: Normal when the
// pool was seen withdrawn, else a Warning naming what the bound cut short.
func (r *dgdL2Reconciler) recordReleaseEvent(dgd *nvidiacomv1beta1.DynamoGraphDeployment, withdrawn bool, removeErr error, bound time.Duration) {
	if r.recorder == nil {
		return
	}
	switch {
	case removeErr != nil:
		r.recorder.Eventf(dgd, nil, corev1.EventTypeWarning, eventReasonPoolDeclarationNotRemoved, "Withdraw",
			"Could not remove %s from ConfigMap %q within %s: %v; released the finalizer %s, so the pool leaves L2 when its frontends stop and Stargate's lease expires",
			l2.DeclarationFileKey, l2.DeclarationConfigMapName(dgd.Name), bound, removeErr, l2.Finalizer)
	case !withdrawn:
		r.recorder.Eventf(dgd, nil, corev1.EventTypeWarning, eventReasonPoolWithdrawalTimedOut, "Withdraw",
			"After %s a relay replica was still a member of a Stargate replica, or its membership could not be read; released the finalizer %s, so the pool leaves L2 when its frontends stop and Stargate's lease expires",
			bound, l2.Finalizer)
	default:
		r.recorder.Eventf(dgd, nil, corev1.EventTypeNormal, eventReasonPoolWithdrawn, "Withdraw",
			"No relay replica is a member of a Stargate replica; released the finalizer %s", l2.Finalizer)
	}
}

// D-DEP-13 (SRD MDL-17): no pool component, identity or authorization is left
// behind when spec.l2 is removed while the DGD stays.
//
// deletePoolObjects deletes the L2 objects of dgd that it controls: the relay
// Deployment, the feed NetworkPolicy, the relay RoleBinding, Role and
// ServiceAccount, the discovery RoleBinding, the platform and declaration
// ConfigMaps and the pool ServiceAccount, then the feed's ClusterRoleBinding
// (cluster-scoped, so found by its labels). Only retirePool calls it, once
// nothing uses them. dgd must not be nil.
func (r *dgdL2Reconciler) deletePoolObjects(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) error {
	for _, leftover := range []struct {
		name   string
		object client.Object
		kind   string
	}{
		{l2.RelayName(dgd.Name), &appsv1.Deployment{}, "Deployment"},
		{l2.FeedNetworkPolicyName(dgd.Name), &networkingv1.NetworkPolicy{}, "NetworkPolicy"},
		{l2.RelayName(dgd.Name), &rbacv1.RoleBinding{}, "RoleBinding"},
		{l2.RelayName(dgd.Name), &rbacv1.Role{}, "Role"},
		{l2.RelayName(dgd.Name), &corev1.ServiceAccount{}, "ServiceAccount"},
		{l2.DiscoveryRoleBindingName(dgd.Name), &rbacv1.RoleBinding{}, "RoleBinding"},
		{l2.PlatformConfigMapName(dgd.Name), &corev1.ConfigMap{}, "ConfigMap"},
		{l2.DeclarationConfigMapName(dgd.Name), &corev1.ConfigMap{}, "ConfigMap"},
		{l2.ServiceAccountName(dgd.Name), &corev1.ServiceAccount{}, "ServiceAccount"},
	} {
		key := types.NamespacedName{Namespace: dgd.Namespace, Name: leftover.name}
		if err := r.deleteIfControlledBy(ctx, dgd, key, leftover.object, leftover.kind); err != nil {
			return err
		}
	}
	return r.deleteFeedClusterRoleBinding(ctx, dgd)
}

// D-DEP-11 (SRD MDL-15): data and labels are written exactly; SyncResource
// cannot remove a ConfigMap key.
//
// syncConfigMap creates desired, controlled by dgd, or updates an existing
// ConfigMap that dgd controls to desired's data and labels; written reports a
// create or an update. It refuses a ConfigMap dgd does not control (D-DEP-14)
// with an OwnershipConflictError. dgd and desired must not be nil; desired is
// mutated only when it is created.
func (r *dgdL2Reconciler) syncConfigMap(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, desired *corev1.ConfigMap) (written bool, err error) {
	existing := &corev1.ConfigMap{}
	err = r.Get(ctx, client.ObjectKeyFromObject(desired), existing)

	// Create it controlled by the DGD.
	if apierrors.IsNotFound(err) {
		if err := ctrl.SetControllerReference(dgd, desired, r.Scheme()); err != nil {
			return false, fmt.Errorf("own ConfigMap %s: %w", desired.Name, err)
		}
		if err := r.Create(ctx, desired); err != nil {
			return false, fmt.Errorf("create ConfigMap %s: %w", desired.Name, err)
		}
		r.recordEvent(dgd, "CreateConfigMap", "Created ConfigMap %s", desired.Name)
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("read ConfigMap %s: %w", desired.Name, err)
	}
	if err := commoncontroller.CheckControllerOwnership(existing, dgd, r.Scheme()); err != nil {
		return false, err
	}

	// Update only on a difference, so an unchanged declaration never rewrites the file.
	updated := existing.DeepCopy()
	updated.Data = desired.Data
	updated.BinaryData = nil
	if updated.Labels == nil {
		updated.Labels = map[string]string{}
	}
	maps.Copy(updated.Labels, desired.Labels)
	if maps.Equal(existing.Data, updated.Data) && len(existing.BinaryData) == 0 && maps.Equal(existing.Labels, updated.Labels) {
		return false, nil
	}
	if err := r.Update(ctx, updated); err != nil {
		return false, fmt.Errorf("update ConfigMap %s: %w", desired.Name, err)
	}
	r.recordEvent(dgd, "UpdateConfigMap", "Updated ConfigMap %s", desired.Name)
	return true, nil
}

// recordEvent emits a Normal event on dgd after a successful write.
func (r *dgdL2Reconciler) recordEvent(dgd *nvidiacomv1beta1.DynamoGraphDeployment, reason, messageFmt string, args ...any) {
	if r.recorder != nil {
		r.recorder.Eventf(dgd, nil, corev1.EventTypeNormal, reason, "Update", messageFmt, args...)
	}
}

// membershipConditions returns L2Routable and L2Coverage from the Observer's
// latest pass for dgd, for its declaration declared (zero while it is not
// declared), and when to look again. While the pool is not declared they
// are NotAccepted, whatever the frontends report. Inside a re-declaration
// window they follow Redeclaration.Conditions, which may end the window.
// Before the first pass they are Unknown. requeue is unknownRequeue's, 0 unless L2Routable is Unknown.
// dgd must not be nil.
func (r *dgdL2Reconciler) membershipConditions(dgd *nvidiacomv1beta1.DynamoGraphDeployment, declared l2.Declared) (routable, coverage metav1.Condition, requeue time.Duration) {
	key := client.ObjectKeyFromObject(dgd)
	now := time.Now()
	snapshot, observed := r.observer.Snapshot(key)

	// D-DEP-12 (SRD MDL-16, OBS-11): right after a re-declaration, Pending; its
	// window ends at a set time.
	var deadline time.Time
	window, open := r.observer.Redeclaration(key)
	switch {
	case declared.Generation == 0:
		routable, coverage = l2.NotAccepted(dgd.Generation)
	case open:
		var closed bool
		routable, coverage, closed = window.Conditions(snapshot, observed, dgd.Generation, declared, now)
		if closed {
			r.observer.CloseRedeclaration(key)
		} else {
			deadline = window.At.Add(l2.RedeclarationGrace)
		}
	case observed:
		routable, coverage = snapshot.Conditions(dgd.Generation, declared, now)
	default:
		message := "the frontends' L2 membership has not been read yet"
		routable = metav1.Condition{Type: nvidiacomv1beta1.DGDConditionL2Routable, Status: metav1.ConditionUnknown, ObservedGeneration: dgd.Generation,
			Reason: nvidiacomv1beta1.DGDL2ReasonMetricsUnavailable, Message: message}
		coverage = metav1.Condition{Type: nvidiacomv1beta1.DGDConditionL2Coverage, Status: metav1.ConditionUnknown, ObservedGeneration: dgd.Generation,
			Reason: nvidiacomv1beta1.DGDL2ReasonMetricsUnavailable, Message: message}
	}

	// Pending turns False at the end of a grace: from the declaration for a
	// replica that has not applied it, from the later of the declaration and
	// the earliest proxy start while no replica lists a Stargate replica.
	if routable.Reason == nvidiacomv1beta1.DGDL2ReasonPending && deadline.IsZero() && !declared.At.IsZero() {
		for _, end := range []time.Time{declared.At.Add(l2.DeclarationNotAppliedGrace), snapshot.ListingFrom(declared.At).Add(l2.DeclarationNotAppliedGrace)} {
			if end.After(now) && (deadline.IsZero() || end.Before(deadline)) {
				deadline = end
			}
		}
	}
	previous := meta.FindStatusCondition(dgd.Status.Conditions, nvidiacomv1beta1.DGDConditionL2Routable)
	return routable, coverage, unknownRequeue(previous, routable, r.config.L2.StatusInterval.Duration, deadline, now)
}

// maxUnknownRequeueIntervals caps the requeue of an Unknown L2Routable, in
// status intervals.
const maxUnknownRequeueIntervals = 4

// D-DEP-12 (SRD MDL-16, OBS-11): an Unknown condition changes when a pass
// reads differently, which wakes the reconcile, or at a set time; the
// requeue covers the set times and a first pass that reads the same.
//
// unknownRequeue returns when to look again at an L2Routable that is now
// current, previous being the persisted one (nil when absent): 0 unless
// current is Unknown; else the time it has been Unknown (since previous's
// transition when that was Unknown too), at least interval and at most
// maxUnknownRequeueIntervals intervals, so unreachable metrics do not rerun
// the DGD program every interval; and never later than deadline (the end of
// a re-declaration window or of the DeclarationNotApplied grace; zero when
// none), at least a second ahead.
func unknownRequeue(previous *metav1.Condition, current metav1.Condition, interval time.Duration, deadline, now time.Time) time.Duration {
	if current.Status != metav1.ConditionUnknown {
		return 0
	}
	since := now
	if previous != nil && previous.Status == metav1.ConditionUnknown {
		since = previous.LastTransitionTime.Time
	}
	requeue := min(max(interval, now.Sub(since)), maxUnknownRequeueIntervals*interval)
	if !deadline.IsZero() {
		requeue = min(requeue, max(deadline.Sub(now), time.Second))
	}
	return requeue
}

// observerTarget names dgd's frontend components for the Observer. dgd must
// not be nil.
func observerTarget(dgd *nvidiacomv1beta1.DynamoGraphDeployment) l2.ObserverTarget {
	target := l2.ObserverTarget{Graph: client.ObjectKeyFromObject(dgd), UID: dgd.UID}
	for i := range dgd.Spec.Components {
		if dgd.Spec.Components[i].ComponentType == nvidiacomv1beta1.ComponentTypeFrontend {
			target.Frontends = append(target.Frontends, dgd.Spec.Components[i].ComponentName)
		}
	}
	return target
}

// servedModelNames returns the graph's served model names, the default of
// spec.l2.models: each worker's `--served-model-name`, `--model-name`,
// `--model` or `--model-path`, else its modelRef.name, deduplicated in
// component order. dgd must not be nil.
func servedModelNames(dgd *nvidiacomv1beta1.DynamoGraphDeployment) []string {
	var names []string
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if !dynamo.IsWorkerComponent(string(component.ComponentType)) {
			continue
		}

		// Authored launch flags name the served model as the engine registers it.
		found := false
		for _, template := range dynamo.ComponentPodTemplates(component) {
			name := dynamo.ResolveComponentRuntimeStatus(&template.Spec, nil).ServedModelName
			if name == "" {
				continue
			}
			found = true
			if !slices.Contains(names, name) {
				names = append(names, name)
			}
		}
		if !found && component.ModelRef != nil && component.ModelRef.Name != "" && !slices.Contains(names, component.ModelRef.Name) {
			names = append(names, component.ModelRef.Name)
		}
	}
	return names
}

// l2AcceptedCondition builds the L2Accepted condition at generation.
func l2AcceptedCondition(generation int64, status metav1.ConditionStatus, reason, message string) metav1.Condition {
	return metav1.Condition{Type: nvidiacomv1beta1.DGDConditionL2Accepted, Status: status, ObservedGeneration: generation, Reason: reason, Message: message}
}

// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11), D-DEP-03 (SRD MDL-01): publish the
// L2 conditions and the kept generation.
//
// applyL2Status sets status.l2 when result carries one, sets or removes the
// three L2 conditions unless result keeps them, and asks for a requeue no
// later than result.RequeueAfter. It queues result.Events, and for every L2
// condition it sets whose status or reason changes an event of the
// condition's reason, all emitted once the status is persisted: Normal when
// it becomes True, Warning when it becomes False or changes reason while
// False, none for Unknown.
func (r *workloadProgramResult) applyL2Status(result dgdL2Result) {
	if result.Status != nil {
		r.Status.L2 = result.Status
	}
	r.Events = append(r.Events, result.Events...)
	if result.RequeueAfter > 0 && (r.RequeueAfter == 0 || result.RequeueAfter < r.RequeueAfter) {
		r.RequeueAfter = result.RequeueAfter
	}
	if result.KeepConditions {
		return
	}

	// D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): the Pylon Operator's condition
	// events: one per status or reason change, none for Unknown.
	for _, update := range []struct {
		conditionType string
		condition     *metav1.Condition
	}{
		{nvidiacomv1beta1.DGDConditionL2Accepted, result.Accepted},
		{nvidiacomv1beta1.DGDConditionL2Routable, result.Routable},
		{nvidiacomv1beta1.DGDConditionL2Coverage, result.Coverage},
	} {
		if update.condition == nil {
			meta.RemoveStatusCondition(&r.Status.Conditions, update.conditionType)
			continue
		}
		previous := meta.FindStatusCondition(r.Status.Conditions, update.conditionType)
		changed := previous == nil || previous.Status != update.condition.Status || previous.Reason != update.condition.Reason
		switch {
		case changed && update.condition.Status == metav1.ConditionTrue:
			r.Eventf(corev1.EventTypeNormal, update.condition.Reason, "%s is %s: %s", update.conditionType, update.condition.Status, update.condition.Message)
		case changed && update.condition.Status == metav1.ConditionFalse:
			r.Eventf(corev1.EventTypeWarning, update.condition.Reason, "%s is %s: %s", update.conditionType, update.condition.Status, update.condition.Message)
		}
		meta.SetStatusCondition(&r.Status.Conditions, *update.condition)
	}
}

// l2PoolObjectPredicate admits only the objects the L2 reconciler renders (the
// pool's and the relay's), so owning ConfigMaps, ServiceAccounts, Roles,
// RoleBindings, Deployments and NetworkPolicies wakes a DGD for its L2 objects alone.
func l2PoolObjectPredicate() predicate.Predicate {
	return predicate.NewPredicateFuncs(func(object client.Object) bool {
		component := object.GetLabels()["app.kubernetes.io/component"]
		return component == l2.ComponentLabelValue || component == l2.RelayComponentLabelValue
	})
}

// l2RoutingKeyChangedPredicate admits a namespace event only when it can change
// a pool's routing key: creation, deletion or a change of the label.
func l2RoutingKeyChangedPredicate() predicate.Predicate {
	return predicate.Funcs{
		CreateFunc: func(event.CreateEvent) bool { return true },
		DeleteFunc: func(event.DeleteEvent) bool { return false },
		UpdateFunc: func(update event.UpdateEvent) bool {
			return update.ObjectOld.GetLabels()[l2.RoutingKeyLabel] != update.ObjectNew.GetLabels()[l2.RoutingKeyLabel]
		},
		GenericFunc: func(event.GenericEvent) bool { return false },
	}
}

// mapNamespaceToL2DGDRequests enqueues the DGDs of a namespace that declare,
// or still hold, an L2 pool.
func (r *DynamoGraphDeploymentReconciler) mapNamespaceToL2DGDRequests(ctx context.Context, object client.Object) []ctrl.Request {
	graphs := &nvidiacomv1beta1.DynamoGraphDeploymentList{}
	if err := r.List(ctx, graphs, client.InNamespace(object.GetName())); err != nil {
		log.FromContext(ctx).Error(err, "list DynamoGraphDeployments for an L2 routing key change", "namespace", object.GetName())
		return nil
	}
	var requests []ctrl.Request
	for i := range graphs.Items {
		graph := &graphs.Items[i]
		if graph.Spec.L2 != nil || controllerutil.ContainsFinalizer(graph, l2.Finalizer) {
			requests = append(requests, ctrl.Request{NamespacedName: client.ObjectKeyFromObject(graph)})
		}
	}
	return requests
}

// l2FeedCertificatePredicate admits only the Secrets named `<dgd>-l2-feed-tls`.
func l2FeedCertificatePredicate() predicate.Predicate {
	return predicate.NewPredicateFuncs(func(object client.Object) bool {
		return strings.HasSuffix(object.GetName(), l2.FeedCertificateSecretSuffix)
	})
}

// mapFeedCertificateToL2DGDRequest enqueues the DGD a feed certificate
// Secret `<dgd>-l2-feed-tls` is named for; a name for no DGD enqueues a
// reconcile that finds none.
func mapFeedCertificateToL2DGDRequest(_ context.Context, object client.Object) []ctrl.Request {
	name := strings.TrimSuffix(object.GetName(), l2.FeedCertificateSecretSuffix)
	return []ctrl.Request{{Namespace: object.GetNamespace(), Name: name}}
}
