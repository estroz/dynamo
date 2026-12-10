// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package v1alpha1

import metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

// D-DEP-10 (SRD MDL-01, MDL-14, PSA-08), D-DEP-16 (SRD BKD-05, BKD-07): the
// platform side of Dynamo L2 pools (SDD 5). Everything a DGD's spec.l2 must
// not name (SRD MDL-13) and that is the same for every pool on this cluster:
// the discovery seed, trust, cluster ID, default capacity and the feature
// allow-list. One per L2 environment, never per pool (SRD DSC-02).

// L2Configuration holds the platform settings the operator compiles into the
// frontend and the pool relay of every DynamoGraphDeployment that sets
// spec.l2. L2 is available
// to graphs only when DiscoverySeed or Seed is set; otherwise spec.l2 is
// reported as not accepted.
type L2Configuration struct {
	// DiscoverySeed is the `https://host[:port]` URL of the L2 environment's
	// Stargate replica list. L2 frontends receive it as DYN_L2_DISCOVERY_SEED
	// and dial every listed Stargate replica. Mutually exclusive with Seed.
	// +optional
	DiscoverySeed string `json:"discoverySeed,omitempty"`

	// Seed is the `host:port` of a single Stargate replica (or its regional
	// ingress), dialed without the replica list. L2 frontends receive it as
	// DYN_L2_SEED. For tests and single-replica environments such as a local
	// k3d harness. Mutually exclusive with DiscoverySeed.
	// +optional
	Seed string `json:"seed,omitempty"`

	// TLS configures how L2 frontends and pool relays verify Stargate's
	// certificate.
	// +optional
	TLS L2TLSConfiguration `json:"tls,omitempty"`

	// Feed configures how each pool relay verifies the certificates of its
	// frontends' accounting feed (D-PXY-15). The certificates themselves are a
	// prerequisite per pool: a Secret `<dgd>-l2-feed-tls` with `tls.crt` and
	// `tls.key` for the frontend Service's DNS name
	// (`<service>.<namespace>.svc`), issued by this CA.
	// +optional
	Feed L2FeedConfiguration `json:"feed,omitempty"`

	// ProductionConfigCheck makes every L2 frontend and relay refuse to start
	// with a development-only setting (an http seed, Stargate or feed
	// verification off, no token, a replica ID that is not the Pod UID),
	// through DYN_L2_PRODUCTION_CONFIG_CHECK and L2_RELAY_PRODUCTION_CONFIG_CHECK.
	// The operator then refuses a configuration that sets insecure or an http
	// discovery seed. Default off; the platform chart turns it on.
	// +optional
	ProductionConfigCheck bool `json:"productionConfigCheck,omitempty"`

	// RelayImage is the image of the pool relay Deployment, which runs the
	// command `dynamo-l2-relay`. Unset, the relay uses the main container
	// image of the graph's frontend, which must then contain the binary: the
	// frontend and runtime images built from container/templates do
	// (wheel_builder.Dockerfile builds it), an image from elsewhere may not.
	// +optional
	RelayImage string `json:"relayImage,omitempty"`

	// ClusterID names this cluster in the pool ID the operator reports in
	// status (`<clusterID>/<namespace>/<dgd>-l2`). Stargate takes the cluster
	// from the token issuer, so this value is informational and should equal
	// the cluster ID of this cluster's issuer registry entry.
	// +optional
	ClusterID string `json:"clusterID,omitempty"`

	// DefaultInputTPSCapacity is each L2 frontend replica's prefill capacity in
	// input tokens per second, published to L2 as the replica's maximum input
	// rate (DYN_L2_INPUT_TPS_CAPACITY). Unset, L2 weighs the pool by its
	// measured rate. Must be positive.
	// +optional
	DefaultInputTPSCapacity *float64 `json:"defaultInputTPSCapacity,omitempty"`

	// AllowedFeatures lists the L2 optimization features the platform allows
	// pools on this cluster to declare, by pool-link wire name (for example
	// `kv_aware_selection`). A pool declares a feature only when it is
	// supported by the Dynamo frontend, listed here and requested in the
	// graph's spec.l2.features. Empty allows none.
	// +optional
	// +listType=set
	AllowedFeatures []string `json:"allowedFeatures,omitempty"`

	// WithdrawalTimeout bounds how long the operator waits, after removing a
	// pool's declaration, for every frontend replica to report that it left
	// L2 before it releases the `l2.nvidia.com/pool` finalizer anyway.
	// +kubebuilder:default="2m"
	// +optional
	WithdrawalTimeout metav1.Duration `json:"withdrawalTimeout,omitempty"`

	// StatusInterval is how often the operator re-reads the frontends' L2
	// membership metrics while a graph has spec.l2 or is being withdrawn.
	// +kubebuilder:default="15s"
	// +optional
	StatusInterval metav1.Duration `json:"statusInterval,omitempty"`
}

// L2TLSConfiguration configures how L2 frontends verify Stargate's
// certificate. Exactly one of CABundle and Insecure must be set when L2 is
// available.
type L2TLSConfiguration struct {
	// CABundle is the PEM bundle of the L2 private CA that signs Stargate's
	// certificates. The operator copies it into each pool's platform ConfigMap
	// and points the frontend at it (DYN_L2_TLS_CA_PATH).
	// +optional
	CABundle string `json:"caBundle,omitempty"`

	// ServerName is the TLS server name of the Seed replica
	// (DYN_L2_TLS_SERVER_NAME). Valid only with Seed: listed replicas are
	// dialed with the server name the replica list names.
	// +optional
	ServerName string `json:"serverName,omitempty"`

	// Insecure skips verification of Stargate's certificate
	// (DYN_L2_TLS_INSECURE). For local development only; the pool token is
	// then presented to an unverified peer.
	// +optional
	Insecure bool `json:"insecure,omitempty"`
}

// L2FeedConfiguration configures how the pool relay verifies the frontends'
// accounting-feed certificates. Exactly one of CABundle and Insecure must be
// set when L2 is available.
type L2FeedConfiguration struct {
	// CABundle is the PEM bundle of the CA that signs the frontends' feed
	// certificates. The operator copies it into each pool's platform ConfigMap
	// and points the relay at it (L2_RELAY_FEED_CA).
	// +optional
	CABundle string `json:"caBundle,omitempty"`

	// Insecure skips verification of the frontends' feed certificates
	// (L2_RELAY_FEED_INSECURE). For local development only; the relay's feed
	// token is then presented to any peer at a roster address.
	// +optional
	Insecure bool `json:"insecure,omitempty"`

	// Listen is the frontends' feed bind (DYN_L2_FEED_LISTEN): a port, or a
	// socket address such as `[::]:4434` on an IPv6-only cluster, whose port is
	// FeedPort (4434). Unset binds 4434 on 0.0.0.0.
	// +optional
	Listen string `json:"listen,omitempty"`

	// NetworkPolicy renders a NetworkPolicy `<dgd>-l2-feed` that admits UDP 4434
	// to the frontends only from the relay Pods, as defence in depth. A policy
	// that selects Pods isolates them for ingress, so enable it only where the
	// platform already allows the frontends' other ingress (HTTP, metrics): the
	// operator does not widen access for the owner. The feed's protection is TLS,
	// the relay's token validated with TokenReview, and the relay-account check;
	// the policy adds nothing to those. Default off.
	// +optional
	NetworkPolicy bool `json:"networkPolicy,omitempty"`
}

// Enabled reports whether L2 is available to graphs: a discovery seed or a
// single-replica seed is configured.
func (c *L2Configuration) Enabled() bool {
	return c.DiscoverySeed != "" || c.Seed != ""
}
