// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

// The L2 pool of a DynamoGraphDeployment (SDD 5): declaration, identity,
// platform settings, status and removal. Implements D-DEP-03, D-DEP-08,
// D-DEP-10 to D-DEP-14 and D-DEP-16 on the reconcile side; rendering and the
// file format live in internal/controller/components/l2. Every workload program
// runs this reconciler after its shared resources and before it renders the
// frontend, and the outer controller runs it for a deleting DGD.

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/l2"
	podcontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/pods"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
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

// dgdL2Result is the L2 outcome a program publishes: the three conditions
// (nil removes a condition from status) and when to look again.
type dgdL2Result struct {
	Accepted     *metav1.Condition
	Routable     *metav1.Condition
	Coverage     *metav1.Condition
	RequeueAfter time.Duration
}

// dgdL2Reconciler owns the L2 pool objects of a DGD (ServiceAccount
// `<dgd>-l2`, ConfigMaps `<dgd>-l2` and `<dgd>-l2-platform`, and the discovery
// RoleBinding) and the `l2.nvidia.com/pool` finalizer on the DGD.
type dgdL2Reconciler struct {
	dgdResourceSyncer
	config *configv1alpha1.OperatorConfiguration
	scrape l2.MembershipScraper
}

// newDGDL2Reconciler builds the L2 reconciler. kubeClient must read through the
// manager cache with the Pod component index registered; config and scrape
// must not be nil.
func newDGDL2Reconciler(
	kubeClient client.Client,
	recorder events.EventRecorder,
	config *configv1alpha1.OperatorConfiguration,
	scrape l2.MembershipScraper,
) *dgdL2Reconciler {
	return &dgdL2Reconciler{dgdResourceSyncer: newDGDResourceSyncer(kubeClient, recorder), config: config, scrape: scrape}
}

// D-DEP-14 (SRD MDL-17, SVC-04): level-based and idempotent: every call derives
// the pool's state from the DGD, its namespace, the owned objects and the
// frontends' metrics.
//
// Reconcile converges the L2 pool of dgd: declares it (objects first, then the
// finalizer that wires the frontend), withdraws it (key removed, then the
// finalizer released once the frontends left L2 or the bound expired), or
// removes leftovers. It mutates only dgd's finalizers, which it persists. dgd
// must not be nil.
func (r *dgdL2Reconciler) Reconcile(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) (dgdL2Result, error) {
	platform := &r.config.L2
	held := controllerutil.ContainsFinalizer(dgd, l2.Finalizer)

	// D-DEP-08 (SRD MDL-11, MDL-12): only a live DGD with spec.l2 asks for a
	// pool; the namespace's routing key is read only where L2 is configured.
	var resolution *l2.Resolution
	if dgd.DeletionTimestamp.IsZero() && dgd.Spec.L2 != nil {
		var namespaceLabels map[string]string
		if platform.Enabled() {
			namespace := &corev1.Namespace{}
			if err := r.Get(ctx, client.ObjectKey{Name: dgd.Namespace}, namespace); err != nil {
				return dgdL2Result{}, fmt.Errorf("read namespace %s for its L2 routing key: %w", dgd.Namespace, err)
			}
			namespaceLabels = namespace.Labels
		}
		resolved := l2.ResolveDeclaration(dgd, namespaceLabels, servedModelNames(dgd), platform)
		resolution = &resolved
	}

	// An accepted declaration is rendered and wires the frontend.
	if resolution != nil && resolution.Declaration != nil {
		if err := r.reconcileDeclared(ctx, dgd, resolution.Declaration); err != nil {
			return dgdL2Result{}, err
		}
		observation, err := r.observe(ctx, dgd)
		if err != nil {
			return dgdL2Result{}, err
		}
		accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionTrue, resolution.Reason, resolution.Message)
		routable, coverage := observation.Conditions(dgd.Generation)
		return dgdL2Result{Accepted: &accepted, Routable: &routable, Coverage: &coverage, RequeueAfter: platform.StatusInterval.Duration}, nil
	}

	// D-DEP-13 (SRD MDL-16, PRL-02): a wired frontend withdraws before it is unwired.
	if held {
		return r.reconcileWithdrawal(ctx, dgd, resolution)
	}

	// Neither declared nor wired: a graph without spec.l2 has no L2 state at all.
	if resolution == nil {
		return dgdL2Result{}, nil
	}

	// A refused declaration renders nothing; remove what an earlier one may have left.
	if err := r.deleteLeftovers(ctx, dgd); err != nil {
		return dgdL2Result{}, err
	}
	accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionFalse, resolution.Reason, resolution.Message)
	return dgdL2Result{Accepted: &accepted}, nil
}

// D-DEP-10 (SRD MDL-01, MDL-13, PSA-08), D-DEP-11 (SRD MDL-14): identity,
// platform settings and declaration exist before the finalizer wires the
// frontend, so a wired frontend always finds its files.
//
// reconcileDeclared writes the pool's objects for declaration and holds the
// finalizer. dgd and declaration must not be nil.
func (r *dgdL2Reconciler) reconcileDeclared(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, declaration *l2.PoolDeclaration) error {
	// The pool identity, and its discovery grant when the frontend uses Kubernetes discovery.
	if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*corev1.ServiceAccount, bool, error) {
		return l2.RenderServiceAccount(dgd), false, nil
	}); err != nil {
		return fmt.Errorf("sync the L2 pool ServiceAccount: %w", err)
	}
	if commoncontroller.IsK8sDiscoveryEnabled(r.config.Discovery.Backend, dgd.Annotations) {
		if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*rbacv1.RoleBinding, bool, error) {
			return l2.RenderDiscoveryRoleBinding(dgd), false, nil
		}); err != nil {
			return fmt.Errorf("sync the L2 pool discovery RoleBinding: %w", err)
		}
	} else if err := r.deleteIfControlledBy(ctx, dgd, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.DiscoveryRoleBindingName(dgd.Name)}, &rbacv1.RoleBinding{}, "RoleBinding"); err != nil {
		return err
	}

	// Platform settings, then the declaration file itself.
	if err := r.syncConfigMap(ctx, dgd, l2.RenderPlatformConfigMap(dgd, &r.config.L2)); err != nil {
		return err
	}
	file, err := l2.RenderDeclarationFile(declaration)
	if err != nil {
		return err
	}
	if err := r.syncConfigMap(ctx, dgd, l2.RenderDeclarationConfigMap(dgd, file)); err != nil {
		return err
	}

	// The finalizer is the durable marker that the frontend is wired.
	if controllerutil.ContainsFinalizer(dgd, l2.Finalizer) {
		return nil
	}
	controllerutil.AddFinalizer(dgd, l2.Finalizer)
	if err := r.Update(ctx, dgd); err != nil {
		return fmt.Errorf("add the %s finalizer: %w", l2.Finalizer, err)
	}
	return nil
}

// D-DEP-13 (SRD MDL-16, PRL-02), D-PRL-02 (SRD PRL-02): remove `pool.json`
// (never the ConfigMap), wait until no replica reports membership or the bound
// expires, then release the finalizer so the wiring and, on deletion, the
// owned objects go.
//
// reconcileWithdrawal withdraws a wired pool that is no longer declared.
// resolution is the refusal of a still-set spec.l2, or nil when spec.l2 is
// removed or dgd is deleting. dgd must not be nil.
func (r *dgdL2Reconciler) reconcileWithdrawal(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, resolution *l2.Resolution) (dgdL2Result, error) {
	platform := &r.config.L2

	// Start, or continue, the withdrawal from its durable start time.
	startedAt := time.Now()
	existing := &corev1.ConfigMap{}
	key := types.NamespacedName{Namespace: dgd.Namespace, Name: l2.DeclarationConfigMapName(dgd.Name)}
	if err := r.Get(ctx, key, existing); err != nil && !apierrors.IsNotFound(err) {
		return dgdL2Result{}, fmt.Errorf("read the L2 declaration ConfigMap: %w", err)
	} else if err == nil {
		if recorded, parseErr := time.Parse(time.RFC3339, existing.Annotations[l2.WithdrawalStartedAnnotation]); parseErr == nil {
			startedAt = recorded
		}
	}
	if err := r.syncConfigMap(ctx, dgd, l2.RenderWithdrawnDeclarationConfigMap(dgd, startedAt)); err != nil {
		return dgdL2Result{}, err
	}

	// Release once the frontends report the pool gone, or when the bound expires.
	observation, err := r.observe(ctx, dgd)
	if err != nil {
		return dgdL2Result{}, err
	}
	remaining := time.Until(startedAt.Add(platform.WithdrawalTimeout.Duration))
	if observation.Withdrawn() || remaining <= 0 {
		if !observation.Withdrawn() {
			log.FromContext(ctx).Info("L2 withdrawal bound expired; releasing the finalizer", "dgd", dgd.Name, "startedAt", startedAt)
		}

		// Remove the pool's objects before the marker, so a failed release retries the whole step.
		if err := r.deleteLeftovers(ctx, dgd); err != nil {
			return dgdL2Result{}, err
		}
		controllerutil.RemoveFinalizer(dgd, l2.Finalizer)
		if err := r.Update(ctx, dgd); err != nil {
			return dgdL2Result{}, fmt.Errorf("release the %s finalizer: %w", l2.Finalizer, err)
		}
		if resolution == nil {
			return dgdL2Result{}, nil
		}
		accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionFalse, resolution.Reason, resolution.Message)
		return dgdL2Result{Accepted: &accepted}, nil
	}

	// Still withdrawing: report why and look again before the bound.
	reason, message := nvidiacomv1beta1.DGDL2ReasonWithdrawing, "the pool declaration was removed"
	if resolution != nil {
		reason, message = resolution.Reason, resolution.Message
	}
	message = fmt.Sprintf("%s; withdrawing pool %s from L2 since %s (at most until %s)", message, l2.PoolID(dgd, platform),
		startedAt.UTC().Format(time.RFC3339), startedAt.Add(platform.WithdrawalTimeout.Duration).UTC().Format(time.RFC3339))
	accepted := l2AcceptedCondition(dgd.Generation, metav1.ConditionFalse, reason, message)
	routable, coverage := observation.Conditions(dgd.Generation)
	return dgdL2Result{Accepted: &accepted, Routable: &routable, Coverage: &coverage, RequeueAfter: min(platform.StatusInterval.Duration, remaining)}, nil
}

// D-DEP-13 (SRD MDL-16): no pool component, identity or authorization is left
// behind when spec.l2 is removed while the DGD stays.
//
// deleteLeftovers deletes the L2 objects of dgd that it controls: once its
// pool has withdrawn, or while spec.l2 is refused. A Pod still running with the
// old template keeps its mounted files and token until it is replaced. dgd
// must not be nil.
func (r *dgdL2Reconciler) deleteLeftovers(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) error {
	for _, leftover := range []struct {
		name   string
		object client.Object
		kind   string
	}{
		{l2.DiscoveryRoleBindingName(dgd.Name), &rbacv1.RoleBinding{}, "RoleBinding"},
		{l2.DeclarationConfigMapName(dgd.Name), &corev1.ConfigMap{}, "ConfigMap"},
		{l2.PlatformConfigMapName(dgd.Name), &corev1.ConfigMap{}, "ConfigMap"},
		{l2.ServiceAccountName(dgd.Name), &corev1.ServiceAccount{}, "ServiceAccount"},
	} {
		key := types.NamespacedName{Namespace: dgd.Namespace, Name: leftover.name}
		if err := r.deleteIfControlledBy(ctx, dgd, key, leftover.object, leftover.kind); err != nil {
			return err
		}
	}
	return nil
}

// D-DEP-11 (SRD MDL-14): data, labels and the withdrawal annotation are
// written exactly; SyncResource cannot remove a ConfigMap key.
//
// syncConfigMap creates desired, controlled by dgd, or updates an existing
// ConfigMap that dgd controls to desired's data, labels and L2 annotations. It
// refuses a ConfigMap dgd does not control (D-DEP-14). dgd and desired must not
// be nil; desired is mutated only when it is created.
func (r *dgdL2Reconciler) syncConfigMap(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, desired *corev1.ConfigMap) error {
	existing := &corev1.ConfigMap{}
	err := r.Get(ctx, client.ObjectKeyFromObject(desired), existing)

	// Create it controlled by the DGD.
	if apierrors.IsNotFound(err) {
		if err := ctrl.SetControllerReference(dgd, desired, r.Scheme()); err != nil {
			return fmt.Errorf("own ConfigMap %s: %w", desired.Name, err)
		}
		if err := r.Create(ctx, desired); err != nil {
			return fmt.Errorf("create ConfigMap %s: %w", desired.Name, err)
		}
		r.recordEvent(dgd, "CreateConfigMap", "Created ConfigMap %s", desired.Name)
		return nil
	}
	if err != nil {
		return fmt.Errorf("read ConfigMap %s: %w", desired.Name, err)
	}
	if err := commoncontroller.CheckControllerOwnership(existing, dgd, r.Scheme()); err != nil {
		return err
	}

	// Update only on a difference, so an unchanged declaration never rewrites the file.
	updated := existing.DeepCopy()
	updated.Data = desired.Data
	updated.BinaryData = nil
	if updated.Labels == nil {
		updated.Labels = map[string]string{}
	}
	maps.Copy(updated.Labels, desired.Labels)
	if value, found := desired.Annotations[l2.WithdrawalStartedAnnotation]; found {
		metav1.SetMetaDataAnnotation(&updated.ObjectMeta, l2.WithdrawalStartedAnnotation, value)
	} else {
		delete(updated.Annotations, l2.WithdrawalStartedAnnotation)
	}
	if maps.Equal(existing.Data, updated.Data) && len(existing.BinaryData) == 0 &&
		maps.Equal(existing.Labels, updated.Labels) && maps.Equal(existing.Annotations, updated.Annotations) {
		return nil
	}
	if err := r.Update(ctx, updated); err != nil {
		return fmt.Errorf("update ConfigMap %s: %w", desired.Name, err)
	}
	r.recordEvent(dgd, "UpdateConfigMap", "Updated ConfigMap %s", desired.Name)
	return nil
}

// recordEvent emits a Normal event on dgd after a successful write.
func (r *dgdL2Reconciler) recordEvent(dgd *nvidiacomv1beta1.DynamoGraphDeployment, reason, messageFmt string, args ...any) {
	if r.recorder != nil {
		r.recorder.Eventf(dgd, nil, corev1.EventTypeNormal, reason, "Update", messageFmt, args...)
	}
}

// D-DEP-12 (SRD MDL-15, OBS-11): membership of every running frontend replica,
// read from its metrics.
//
// observe reads the L2 membership of dgd's running frontend replicas. A
// replica whose metrics cannot be read is recorded as unreadable, not as an
// error. dgd must not be nil.
func (r *dgdL2Reconciler) observe(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) (l2.Observation, error) {
	var replicas []l2.ReplicaMembership
	var unreadable []string
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if component.ComponentType != nvidiacomv1beta1.ComponentTypeFrontend {
			continue
		}
		pods, err := podcontroller.ListComponentPods(ctx, r, dgd.Namespace, dgd.Name, component.ComponentName)
		if err != nil {
			return l2.Observation{}, err
		}
		for j := range pods {
			pod := &pods[j]
			if pod.Status.Phase != corev1.PodRunning || pod.Status.PodIP == "" {
				continue
			}
			membership, err := r.scrape(ctx, pod)
			if err != nil {
				log.FromContext(ctx).V(1).Info("L2 membership unreadable", "pod", pod.Name, "error", err.Error())
				unreadable = append(unreadable, pod.Name)
				continue
			}
			replicas = append(replicas, membership)
		}
	}
	return l2.NewObservation(replicas, unreadable), nil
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

// D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): publish the L2 conditions and keep
// re-reading membership while the pool exists.
//
// applyL2Status sets or removes the three L2 conditions from result and asks
// for a requeue no later than result.RequeueAfter.
func (r *workloadProgramResult) applyL2Status(result dgdL2Result) {
	for conditionType, condition := range map[string]*metav1.Condition{
		nvidiacomv1beta1.DGDConditionL2Accepted: result.Accepted,
		nvidiacomv1beta1.DGDConditionL2Routable: result.Routable,
		nvidiacomv1beta1.DGDConditionL2Coverage: result.Coverage,
	} {
		if condition == nil {
			meta.RemoveStatusCondition(&r.Status.Conditions, conditionType)
			continue
		}
		meta.SetStatusCondition(&r.Status.Conditions, *condition)
	}
	if result.RequeueAfter > 0 && (r.RequeueAfter == 0 || result.RequeueAfter < r.RequeueAfter) {
		r.RequeueAfter = result.RequeueAfter
	}
}

// l2PoolObjectPredicate admits only the objects the L2 reconciler renders, so
// owning ConfigMaps and ServiceAccounts wakes a DGD for its L2 objects alone.
func l2PoolObjectPredicate() predicate.Predicate {
	return predicate.NewPredicateFuncs(func(object client.Object) bool {
		return object.GetLabels()["app.kubernetes.io/component"] == l2.ComponentLabelValue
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
