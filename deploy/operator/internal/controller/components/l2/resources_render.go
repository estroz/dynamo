// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package l2

import (
	"strconv"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/discovery"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

const (
	// ManagedByLabelValue is the `app.kubernetes.io/managed-by` value of every
	// object this package renders (D-DEP-14).
	ManagedByLabelValue = "dynamo-operator"
	// ComponentLabelValue is the `app.kubernetes.io/component` value of every
	// object this package renders; the DGD controller watches only these.
	ComponentLabelValue = "l2-pool"

	// WithdrawalStartedAnnotation records, on the declaration ConfigMap, when
	// the operator removed `pool.json` (RFC 3339). It is the durable start of
	// the withdrawal bound (D-DEP-13).
	WithdrawalStartedAnnotation = "l2.nvidia.com/withdrawal-started-at"
)

// objectMeta returns the metadata of an L2 object of dgd named name. The owner
// reference is added by the writer.
func objectMeta(dgd *v1beta1.DynamoGraphDeployment, name string) metav1.ObjectMeta {
	return metav1.ObjectMeta{
		Name:      name,
		Namespace: dgd.Namespace,
		Labels: map[string]string{
			"app.kubernetes.io/managed-by":                  ManagedByLabelValue,
			"app.kubernetes.io/component":                   ComponentLabelValue,
			commonconsts.KubeLabelDynamoGraphDeploymentName: dgd.Name,
		},
	}
}

// D-SEC-05 (SRD PSA-08, PSA-09): one ServiceAccount per pool; the pool ID is
// derived from it.
//
// RenderServiceAccount renders the pool ServiceAccount `<dgd>-l2`. dgd must not
// be nil.
func RenderServiceAccount(dgd *v1beta1.DynamoGraphDeployment) *corev1.ServiceAccount {
	return &corev1.ServiceAccount{ObjectMeta: objectMeta(dgd, ServiceAccountName(dgd.Name))}
}

// D-DEP-11 (SRD MDL-14, BKD-07): `pool.json` is the only key.
//
// RenderDeclarationConfigMap renders the declaration ConfigMap `<dgd>-l2`
// holding file, the encoded declaration (RenderDeclarationFile). dgd must not
// be nil.
func RenderDeclarationConfigMap(dgd *v1beta1.DynamoGraphDeployment, file string) *corev1.ConfigMap {
	return &corev1.ConfigMap{
		ObjectMeta: objectMeta(dgd, DeclarationConfigMapName(dgd.Name)),
		Data:       map[string]string{DeclarationFileKey: file},
	}
}

// D-DEP-13 (SRD MDL-16, PRL-02): withdrawal removes the key, never the
// ConfigMap: a deleted ConfigMap leaves the mounted file in place.
//
// RenderWithdrawnDeclarationConfigMap renders the declaration ConfigMap with no
// `pool.json`, stamped with the time startedAt the withdrawal began. dgd must
// not be nil.
func RenderWithdrawnDeclarationConfigMap(dgd *v1beta1.DynamoGraphDeployment, startedAt time.Time) *corev1.ConfigMap {
	configMap := &corev1.ConfigMap{ObjectMeta: objectMeta(dgd, DeclarationConfigMapName(dgd.Name))}
	configMap.Annotations = map[string]string{WithdrawalStartedAnnotation: startedAt.UTC().Format(time.RFC3339)}
	return configMap
}

// D-DEP-10 (SRD MDL-12, MDL-13, DSC-02), D-SEC-02 (SRD SEC-L2-02): the
// per-environment settings, never the owner's.
//
// RenderPlatformConfigMap renders `<dgd>-l2-platform`: one key per platform
// variable the frontend reads through a configMapKeyRef (keys named after the
// variables; an unset setting has no key) and the CA bundle file. dgd and
// platform must not be nil.
func RenderPlatformConfigMap(dgd *v1beta1.DynamoGraphDeployment, platform *configv1alpha1.L2Configuration) *corev1.ConfigMap {
	data := map[string]string{}
	if platform.DiscoverySeed != "" {
		data[EnvDiscoverySeed] = platform.DiscoverySeed
	}
	if platform.Seed != "" {
		data[EnvSeed] = platform.Seed
	}
	if platform.TLS.CABundle != "" {
		data[CAFileKey] = platform.TLS.CABundle
		data[EnvTLSCAPath] = platformMountPath + "/" + CAFileKey
	}
	if platform.TLS.ServerName != "" {
		data[EnvTLSServerName] = platform.TLS.ServerName
	}
	if platform.TLS.Insecure {
		data[EnvTLSInsecure] = "true"
	}
	if platform.DefaultInputTPSCapacity != nil {
		data[EnvInputTPSCapacity] = strconv.FormatFloat(*platform.DefaultInputTPSCapacity, 'g', -1, 64)
	}
	return &corev1.ConfigMap{
		ObjectMeta: objectMeta(dgd, PlatformConfigMapName(dgd.Name)),
		Data:       data,
	}
}

// DiscoveryRoleBindingName is the RoleBinding that gives the pool
// ServiceAccount the graph's Kubernetes discovery Role.
func DiscoveryRoleBindingName(dgdName string) string {
	return ServiceAccountName(dgdName) + "-k8s-service-discovery"
}

// D-DEP-10 (SRD MDL-13): the frontend runs as the pool identity instead of the
// discovery ServiceAccount, so with Kubernetes discovery the pool identity is
// bound to the same discovery Role.
//
// RenderDiscoveryRoleBinding renders the RoleBinding of the pool
// ServiceAccount to `<dgd>-k8s-service-discovery-role`. dgd must not be nil.
func RenderDiscoveryRoleBinding(dgd *v1beta1.DynamoGraphDeployment) *rbacv1.RoleBinding {
	return &rbacv1.RoleBinding{
		ObjectMeta: objectMeta(dgd, DiscoveryRoleBindingName(dgd.Name)),
		Subjects: []rbacv1.Subject{{
			Kind:      rbacv1.ServiceAccountKind,
			Name:      ServiceAccountName(dgd.Name),
			Namespace: dgd.Namespace,
		}},
		RoleRef: rbacv1.RoleRef{
			APIGroup: rbacv1.GroupName,
			Kind:     "Role",
			Name:     discovery.GetK8sDiscoveryRole(dgd.Name, dgd.Namespace).Name,
		},
	}
}
