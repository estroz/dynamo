// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

// The pool relay of a DynamoGraphDeployment's L2 pool (SDD 3.6, D-PRL-09; SDD
// 5, D-DEP-10): its resolution (what the relay watches, which image it runs,
// when the graph cannot have one), the feed certificate prerequisite, and the
// writing and removal of the relay's objects. Rendering is in
// internal/controller/components/l2 (relay_render.go); the declaration, the
// finalizer and the status stay in dgd_l2_reconciler.go.

import (
	"context"
	"fmt"
	"slices"
	"strings"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/components/l2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/controller/poolrelay"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// +kubebuilder:rbac:groups=networking.k8s.io,resources=networkpolicies,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=rbac.authorization.k8s.io,resources=roles,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=rbac.authorization.k8s.io,resources=clusterrolebindings,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=discovery.k8s.io,resources=endpointslices,verbs=get;list;watch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamoworkermetadatas,verbs=get;list;watch;create;patch;delete

// eventPlaneEnvNames are the graph settings the relay copies from the graph's
// workers: the relay reads the workers' `kv_metrics` on the same event plane
// they publish to (the default is ZMQ over discovery, which needs nothing).
var eventPlaneEnvNames = []string{"DYN_EVENT_PLANE", "NATS_SERVER"}

// frontendComponent returns dgd's one frontend component, or nil with none.
// ResolveDeclaration refuses a graph with another count first. dgd must not be nil.
func frontendComponent(dgd *nvidiacomv1beta1.DynamoGraphDeployment) *nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec {
	for i := range dgd.Spec.Components {
		if dgd.Spec.Components[i].ComponentType == nvidiacomv1beta1.ComponentTypeFrontend {
			return &dgd.Spec.Components[i]
		}
	}
	return nil
}

// D-PRL-09 (SRD PRL-01, PRL-03), D-DEP-10 (SRD MDL-01, MDL-14): the relay
// watches only the graph's own Dynamo namespaces and needs pod-mode Kubernetes
// discovery, so a graph that cannot give it that has no pool.
//
// resolveRelay resolves the relay's inputs for dgd, whose declaration was
// accepted: its source namespaces, computed by Pool Relay's rules
// (poolrelay.SourceNamespaces), the frontend Service the relay's roster comes
// from, the image (the operator's l2.relayImage, else the frontend's) and the
// event-plane environment of the graph's workers. A graph that uses
// `globalDynamoNamespace` or discovery other than Kubernetes pod mode, or has no
// worker, or names no image, is returned as a refusal, with no relay inputs.
// dgd must not be nil and must have exactly one frontend.
func (r *dgdL2Reconciler) resolveRelay(dgd *nvidiacomv1beta1.DynamoGraphDeployment) (*l2.RelayInputs, *l2.Resolution, error) {
	refuse := func(reason, message string) (*l2.RelayInputs, *l2.Resolution, error) {
		return nil, &l2.Resolution{Reason: reason, Message: message}, nil
	}

	// Discovery: the relay watches discovery cards and instances, per pod.
	supported, err := poolrelay.SupportsPodDiscovery(dgd, r.config.Discovery.Backend)
	if err != nil {
		return nil, nil, fmt.Errorf("resolve the DGD's discovery settings for the L2 relay: %w", err)
	}
	if !supported {
		return refuse(nvidiacomv1beta1.DGDL2ReasonUnsupportedDiscovery,
			"the L2 pool relay needs Kubernetes pod-mode discovery (DYN_DISCOVERY_BACKEND=kubernetes, DYN_KUBE_DISCOVERY_MODE=pod) in every worker and the frontend; no pool and no relay are rendered")
	}

	// Scope: the relay cannot isolate a graph that shares the global Dynamo namespace.
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if component.GlobalDynamoNamespace && (dynamo.IsWorkerComponent(string(component.ComponentType)) || component.ComponentType == nvidiacomv1beta1.ComponentTypeFrontend) {
			return refuse(nvidiacomv1beta1.DGDL2ReasonUnsupportedSourceScope,
				fmt.Sprintf("component %q uses globalDynamoNamespace, which the L2 pool relay cannot isolate to this graph; no pool and no relay are rendered", component.ComponentName))
		}
	}
	namespaces := poolrelay.SourceNamespaces(dgd)
	if len(namespaces) == 0 {
		return refuse(nvidiacomv1beta1.DGDL2ReasonNoWorkers, "the graph has no worker component, so the L2 pool relay has no Dynamo namespace to watch")
	}
	if slices.Contains(namespaces, nvidiacomv1beta1.ComputeDynamoNamespace(true, dgd.Namespace, dgd.Name)) {
		return refuse(nvidiacomv1beta1.DGDL2ReasonUnsupportedSourceScope,
			"a worker runs in the global Dynamo namespace, which the L2 pool relay cannot isolate to this graph; no pool and no relay are rendered")
	}

	// The frontend: its Service is the relay's roster, its image the default relay image.
	frontend := frontendComponent(dgd)
	templates, err := dynamo.EffectiveDGDComponentTemplates(dgd, frontend)
	if err != nil {
		return nil, nil, fmt.Errorf("read the frontend's pod template for the L2 relay: %w", err)
	}
	image, pullPolicy := r.config.L2.RelayImage, corev1.PullPolicy("")
	for _, template := range templates {
		if main := dynamo.GetMainContainerFromPodSpec(&template.Spec); main != nil {
			if image == "" {
				image = main.Image
			}
			pullPolicy = main.ImagePullPolicy
			break
		}
	}
	if image == "" {
		return refuse(nvidiacomv1beta1.DGDL2ReasonInvalid, "the L2 pool relay needs an image: set l2.relayImage in the operator's configuration, or the frontend's main container image")
	}
	return &l2.RelayInputs{
		Image:            image,
		ImagePullPolicy:  pullPolicy,
		ProxyService:     dynamo.NormalizeKubeResourceName(dynamo.GetDCDResourceName(dgd, frontend.ComponentName, "")),
		DynamoNamespace:  nvidiacomv1beta1.ComputeDynamoNamespace(false, dgd.Namespace, dgd.Name),
		SourceNamespaces: namespaces,
		Env:              r.eventPlaneEnvironment(dgd),
	}, nil, nil
}

// eventPlaneEnvironment returns the literal event-plane settings of dgd: for
// each of eventPlaneEnvNames, the graph's spec.env value, else the first
// worker's main container value. A value that comes from a reference is not
// copied, and `NATS_SERVER` falls back to the operator's NATS address when the
// graph selects the NATS event plane. dgd must not be nil.
func (r *dgdL2Reconciler) eventPlaneEnvironment(dgd *nvidiacomv1beta1.DynamoGraphDeployment) []corev1.EnvVar {
	var env []corev1.EnvVar
	for _, name := range eventPlaneEnvNames {
		if value, found := workerEnvValue(dgd, name); found {
			env = append(env, corev1.EnvVar{Name: name, Value: value})
		}
	}
	if plane, _ := workerEnvValue(dgd, "DYN_EVENT_PLANE"); strings.EqualFold(plane, "nats") && !slices.ContainsFunc(env, func(binding corev1.EnvVar) bool { return binding.Name == "NATS_SERVER" }) && r.config.Infrastructure.NATSAddress != "" {
		env = append(env, corev1.EnvVar{Name: "NATS_SERVER", Value: r.config.Infrastructure.NATSAddress})
	}
	return env
}

// workerEnvValue returns the literal value of the environment variable name
// in dgd's spec.env, else in the first worker component's main container.
func workerEnvValue(dgd *nvidiacomv1beta1.DynamoGraphDeployment, name string) (string, bool) {
	for _, binding := range dgd.Spec.Env {
		if binding.Name == name && binding.ValueFrom == nil {
			return binding.Value, true
		}
	}
	for i := range dgd.Spec.Components {
		component := &dgd.Spec.Components[i]
		if !dynamo.IsWorkerComponent(string(component.ComponentType)) {
			continue
		}
		for _, template := range dynamo.ComponentPodTemplates(component) {
			main := dynamo.GetMainContainerFromPodSpec(&template.Spec)
			if main == nil {
				continue
			}
			for _, binding := range main.Env {
				if binding.Name == name && binding.ValueFrom == nil {
					return binding.Value, true
				}
			}
		}
	}
	return "", false
}

// D-PXY-15 (SRD PXY-07), D-SEC-03 (SRD PSA-02): the frontend's feed
// certificate is a prerequisite the platform provides.
//
// feedCertificateExists reports whether the Secret `<dgd>-l2-feed-tls`
// exists, from a metadata-only read (the operator never reads the
// certificate). A Secret that appears later wakes the DGD through the
// metadata watch on Secrets. dgd must not be nil.
func (r *dgdL2Reconciler) feedCertificateExists(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) (bool, error) {
	secret := &metav1.PartialObjectMetadata{APIVersion: "v1", Kind: "Secret"}
	err := r.Get(ctx, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.FeedCertificateSecretName(dgd.Name)}, secret)
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("read the L2 feed certificate Secret: %w", err)
	}
	return true, nil
}

// feedCertificateMissing describes the missing prerequisite, for the owner.
func feedCertificateMissing(dgd *nvidiacomv1beta1.DynamoGraphDeployment) string {
	return fmt.Sprintf("the Secret %q (keys tls.crt and tls.key, a certificate for %s.%s.svc issued by the CA in the operator's l2.feed.caBundle) does not exist; the platform or cert-manager provides it",
		l2.FeedCertificateSecretName(dgd.Name), dynamo.NormalizeKubeResourceName(dynamo.GetDCDResourceName(dgd, frontendComponent(dgd).ComponentName, "")), dgd.Namespace)
}

// D-PRL-09 (SRD PRL-01), D-PXY-15 (SRD PXY-07), D-DEP-10 (SRD MDL-01, MDL-14),
// D-DEP-14 (SRD MDL-18): the relay's identity, its grants, its Deployment and the
// feed's protection exist before the finalizer wires the frontend. Everything
// carries an owner reference to the DGD, except the cluster-scoped binding.
//
// writeRelay writes the relay's ServiceAccount, Role, RoleBinding and
// Deployment, the feed's NetworkPolicy (when the platform asks for it) and, in cluster-wide mode, the feed's
// ClusterRoleBinding (namespace-restricted operators cannot write cluster
// objects: the platform then binds the pool ServiceAccount to
// `system:auth-delegator`). pullSecrets are the pool identity's. dgd and
// relay must not be nil.
func (r *dgdL2Reconciler) writeRelay(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, relay *l2.RelayInputs, pullSecrets []corev1.LocalObjectReference) error {
	if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*corev1.ServiceAccount, bool, error) {
		return l2.RenderRelayServiceAccount(dgd, pullSecrets), false, nil
	}); err != nil {
		return fmt.Errorf("sync the L2 relay ServiceAccount: %w", err)
	}
	if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*rbacv1.Role, bool, error) {
		return l2.RenderRelayRole(dgd), false, nil
	}); err != nil {
		return fmt.Errorf("sync the L2 relay Role: %w", err)
	}
	if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*rbacv1.RoleBinding, bool, error) {
		return l2.RenderRelayRoleBinding(dgd), false, nil
	}); err != nil {
		return fmt.Errorf("sync the L2 relay RoleBinding: %w", err)
	}
	if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*appsv1.Deployment, bool, error) {
		deployment, err := l2.RenderRelayDeployment(dgd, relay)
		return deployment, false, err
	}); err != nil {
		return fmt.Errorf("sync the L2 relay Deployment: %w", err)
	}
	// The feed's NetworkPolicy is the platform's choice: written when it asks
	// (l2.feed.networkPolicy), deleted when it does not.
	if r.config.L2.Feed.NetworkPolicy {
		if _, _, err := commoncontroller.SyncResource(ctx, r, dgd, func(context.Context) (*networkingv1.NetworkPolicy, bool, error) {
			return l2.RenderFeedNetworkPolicy(dgd, frontendComponent(dgd).ComponentName), false, nil
		}); err != nil {
			return fmt.Errorf("sync the L2 feed NetworkPolicy: %w", err)
		}
	} else if err := r.deleteIfControlledBy(ctx, dgd, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.FeedNetworkPolicyName(dgd.Name)}, &networkingv1.NetworkPolicy{}, "NetworkPolicy"); err != nil {
		return err
	}
	if r.config.Namespace.Restricted != "" {
		return nil
	}
	return r.syncFeedClusterRoleBinding(ctx, dgd)
}

// syncFeedClusterRoleBinding creates the feed's ClusterRoleBinding of dgd, or
// takes over one that an earlier DGD of the same name left behind (it carries
// the operator's managed-by label); a binding the operator did not write is an
// OwnershipConflictError. RoleRef is immutable, so a binding with another one
// is deleted and created again. dgd must not be nil.
func (r *dgdL2Reconciler) syncFeedClusterRoleBinding(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) error {
	desired := l2.RenderFeedClusterRoleBinding(dgd)
	existing := &rbacv1.ClusterRoleBinding{}
	err := r.Get(ctx, client.ObjectKey{Name: desired.Name}, existing)
	if apierrors.IsNotFound(err) {
		if err := r.Create(ctx, desired); err != nil {
			return fmt.Errorf("create the L2 feed ClusterRoleBinding: %w", err)
		}
		r.recordEvent(dgd, "CreateClusterRoleBinding", "Created ClusterRoleBinding %s", desired.Name)
		return nil
	}
	if err != nil {
		return fmt.Errorf("read the L2 feed ClusterRoleBinding: %w", err)
	}
	if existing.Labels["app.kubernetes.io/managed-by"] != l2.ManagedByLabelValue || existing.Labels[l2.LabelOwnerName] != dgd.Name || existing.Labels[l2.LabelOwnerNamespace] != dgd.Namespace {
		return &commoncontroller.OwnershipConflictError{Cause: fmt.Errorf("ClusterRoleBinding %s exists and was not written by the operator for DynamoGraphDeployment %s/%s", desired.Name, dgd.Namespace, dgd.Name)}
	}

	// Already as desired: nothing to write.
	if existing.RoleRef == desired.RoleRef && slices.Equal(existing.Subjects, desired.Subjects) && existing.Annotations[l2.AnnotationOwnerUID] == string(dgd.UID) {
		return nil
	}
	if existing.RoleRef != desired.RoleRef {
		if err := r.Delete(ctx, existing, client.Preconditions{UID: &existing.UID}); client.IgnoreNotFound(err) != nil {
			return fmt.Errorf("delete the L2 feed ClusterRoleBinding with another roleRef: %w", err)
		}
		if err := r.Create(ctx, desired); err != nil {
			return fmt.Errorf("create the L2 feed ClusterRoleBinding again: %w", err)
		}
		return nil
	}
	updated := existing.DeepCopy()
	updated.Subjects = desired.Subjects
	updated.Labels = desired.Labels
	updated.Annotations = desired.Annotations
	if err := r.Update(ctx, updated); err != nil {
		return fmt.Errorf("update the L2 feed ClusterRoleBinding: %w", err)
	}
	return nil
}

// D-DEP-13 (SRD MDL-17): the feed's cluster-scoped grant goes with the pool.
//
// deleteFeedClusterRoleBinding deletes the feed's ClusterRoleBinding of dgd
// when the operator wrote it for a DGD of this name and namespace; absent is
// success, and a namespace-restricted operator has none. dgd must not be nil.
func (r *dgdL2Reconciler) deleteFeedClusterRoleBinding(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) error {
	if r.config.Namespace.Restricted != "" {
		return nil
	}
	existing := &rbacv1.ClusterRoleBinding{}
	err := r.Get(ctx, client.ObjectKey{Name: l2.FeedClusterRoleBindingName(dgd.Namespace, dgd.Name)}, existing)
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("read the L2 feed ClusterRoleBinding: %w", err)
	}
	if existing.Labels["app.kubernetes.io/managed-by"] != l2.ManagedByLabelValue || existing.Labels[l2.LabelOwnerName] != dgd.Name || existing.Labels[l2.LabelOwnerNamespace] != dgd.Namespace {
		return nil
	}
	if err := r.Delete(ctx, existing, client.Preconditions{UID: &existing.UID}); client.IgnoreNotFound(err) != nil {
		return fmt.Errorf("delete the L2 feed ClusterRoleBinding: %w", err)
	}
	return nil
}

// D-DEP-13 (SRD MDL-17, PRL-02): the relay stops after its pool left L2, never
// before: it carries the withdrawal.
//
// deleteRelayWorkload deletes the relay Deployment of dgd when dgd controls
// it; its Pods end with it. Absent is success. dgd must not be nil.
func (r *dgdL2Reconciler) deleteRelayWorkload(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment) error {
	return r.deleteIfControlledBy(ctx, dgd, types.NamespacedName{Namespace: dgd.Namespace, Name: l2.RelayName(dgd.Name)}, &appsv1.Deployment{}, "Deployment")
}
