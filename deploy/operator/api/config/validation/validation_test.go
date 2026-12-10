/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package validation

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

// validConfig returns a minimal valid OperatorConfiguration for cluster-wide mode.
func validConfig() *configv1alpha1.OperatorConfiguration {
	cfg := &configv1alpha1.OperatorConfiguration{}
	configv1alpha1.SetDefaultsOperatorConfiguration(cfg)
	cfg.MPI.SSHSecretName = "mpi-ssh"
	cfg.MPI.SSHSecretNamespace = "default"
	// Cluster-wide validation requires chart-provided RBAC names.
	cfg.RBAC.PlannerClusterRoleName = "planner-role"
	cfg.RBAC.DGDRProfilingClusterRoleName = "dgdr-profiling-role"
	cfg.RBAC.EPPClusterRoleName = "epp-role"
	return cfg
}

// validNamespaceScopedConfig returns a minimal valid OperatorConfiguration for namespace-restricted mode.
func validNamespaceScopedConfig() *configv1alpha1.OperatorConfiguration {
	cfg := validConfig()
	cfg.Namespace.Restricted = "my-namespace"
	// RBAC not required in namespace mode
	cfg.RBAC.PlannerClusterRoleName = ""
	cfg.RBAC.DGDRProfilingClusterRoleName = ""
	cfg.RBAC.EPPClusterRoleName = ""
	return cfg
}

func TestValidateOperatorConfiguration_Valid(t *testing.T) {
	errs := ValidateOperatorConfiguration(validConfig())
	if len(errs) != 0 {
		t.Errorf("expected no errors for valid config, got: %v", errs)
	}
}

func TestValidateOperatorConfiguration_ValidNamespaceScoped(t *testing.T) {
	errs := ValidateOperatorConfiguration(validNamespaceScopedConfig())
	if len(errs) != 0 {
		t.Errorf("expected no errors for valid namespace-scoped config, got: %v", errs)
	}
}

func TestValidateOperatorConfiguration_MissingMPISecret(t *testing.T) {
	cfg := validConfig()
	cfg.MPI.SSHSecretName = ""
	cfg.MPI.SSHSecretNamespace = ""

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 2 {
		t.Errorf("expected 2 errors for missing MPI secret, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_InvalidDiscoveryBackend(t *testing.T) {
	cfg := validConfig()
	cfg.Discovery.Backend = "consul"

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 1 {
		t.Errorf("expected 1 error for invalid discovery backend, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_MCSImplementation(t *testing.T) {
	for _, tc := range []struct {
		name           string
		implementation configv1alpha1.MCSImplementation
		wantErrors     int
	}{
		{name: "none", implementation: configv1alpha1.MCSImplementationNone},
		{name: "standard MCS", implementation: configv1alpha1.MCSImplementationStandard},
		{name: "Karmada", implementation: configv1alpha1.MCSImplementationKarmada},
		{name: "unknown", implementation: "gke", wantErrors: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Validate a configuration that exports Global Router pools through this implementation")
			cfg := validConfig()
			cfg.MultiCluster.MCSImplementation = tc.implementation
			errs := ValidateOperatorConfiguration(cfg)
			if len(errs) != tc.wantErrors {
				t.Errorf("expected %d errors, got %d: %v", tc.wantErrors, len(errs), errs)
			}
		})
	}
}

func TestValidateOperatorConfiguration_ClusterWideMissingPlannerRole(t *testing.T) {
	cfg := validConfig()
	cfg.RBAC.PlannerClusterRoleName = ""

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 1 {
		t.Errorf("expected 1 error for missing planner role in cluster-wide mode, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_NamespaceScopedNoRBACRequired(t *testing.T) {
	cfg := validNamespaceScopedConfig()
	// Verify that RBAC is not required in namespace mode
	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 0 {
		t.Errorf("expected no errors for namespace-scoped config without RBAC, got: %v", errs)
	}
}

func TestValidateOperatorConfiguration_NamespaceScopedInvalidLease(t *testing.T) {
	cfg := validNamespaceScopedConfig()
	cfg.Namespace.Scope.LeaseDuration = metav1.Duration{Duration: 0}
	cfg.Namespace.Scope.LeaseRenewInterval = metav1.Duration{Duration: 0}

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 2 {
		t.Errorf("expected 2 errors for zero lease values, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_NamespaceScopedLeaseRenewExceedsDuration(t *testing.T) {
	cfg := validNamespaceScopedConfig()
	cfg.Namespace.Scope.LeaseDuration = metav1.Duration{Duration: 10 * time.Second}
	cfg.Namespace.Scope.LeaseRenewInterval = metav1.Duration{Duration: 15 * time.Second}

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 1 {
		t.Errorf("expected 1 error for lease renew > duration, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_CheckpointEnabledRequiresNoStorageConfig(t *testing.T) {
	cfg := validConfig()
	cfg.Checkpoint.Enabled = true

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 0 {
		t.Errorf("expected no errors for checkpoint config without storage settings, got: %v", errs)
	}
}

func TestValidateOperatorConfiguration_CheckpointDeprecatedStorageConfigIsAccepted(t *testing.T) {
	cfg := validConfig()
	rawConfig := []byte(`{
		"checkpoint": {
			"enabled": true,
			"storage": {
				"type": "s3",
				"s3": {
					"uri": "s3://legacy-bucket/checkpoints"
				}
			}
		}
	}`)
	if err := json.Unmarshal(rawConfig, cfg); err != nil {
		t.Fatalf("failed to unmarshal compatibility config: %v", err)
	}

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 0 {
		t.Errorf("expected no errors for deprecated checkpoint storage config, got: %v", errs)
	}
}

func TestValidateOperatorConfiguration_CheckpointDisabledSkipsValidation(t *testing.T) {
	cfg := validConfig()
	cfg.Checkpoint.Enabled = false

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 0 {
		t.Errorf("expected no errors when checkpoint is disabled, got: %v", errs)
	}
}

func TestValidateOperatorConfiguration_InvalidModelExpressURL(t *testing.T) {
	cfg := validConfig()
	cfg.Infrastructure.ModelExpressURL = "://bad-url"

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 1 {
		t.Errorf("expected 1 error for invalid model express URL, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_InvalidPort(t *testing.T) {
	cfg := validConfig()
	cfg.Server.Metrics.Port = 99999

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 1 {
		t.Errorf("expected 1 error for invalid port, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_LeaderElectionEnabledMissingID(t *testing.T) {
	cfg := validConfig()
	cfg.LeaderElection.Enabled = true
	cfg.LeaderElection.ID = ""

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 1 {
		t.Errorf("expected 1 error for missing leader election ID, got %d: %v", len(errs), errs)
	}
}

func TestValidateOperatorConfiguration_NegativeTerminationDelay(t *testing.T) {
	cfg := validConfig()
	cfg.Orchestrators.Grove.TerminationDelay = metav1.Duration{Duration: -1 * time.Second}

	errs := ValidateOperatorConfiguration(cfg)
	if len(errs) != 1 {
		t.Errorf("expected 1 error for negative termination delay, got %d: %v", len(errs), errs)
	}
}

// hasFieldError reports whether errs contains an entry whose field path ends with
// the given suffix, making the test resilient to the parent "infrastructure." prefix.
func hasFieldError(t *testing.T, errs field.ErrorList, fieldSuffix string) bool {
	t.Helper()
	for _, e := range errs {
		if e.Field == fieldSuffix || e.Field == "infrastructure."+fieldSuffix {
			return true
		}
	}
	return false
}

func TestValidateInfrastructure_TLS(t *testing.T) {
	// Valid: no TLS fields set → no TLS errors.
	t.Run("empty config has no TLS errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{}, field.NewPath("infrastructure"))
		if len(errs) != 0 {
			t.Fatalf("expected no errors, got %v", errs)
		}
	})

	// Valid: TCP server cert+key together, with CA.
	t.Run("TCP server cert+key+CA is valid", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSCertPath: "/c.pem",
			TCPTLSKeyPath:  "/k.pem",
			TCPTLSCAPath:   "/ca.pem",
		}, field.NewPath("infrastructure"))
		if len(errs) != 0 {
			t.Fatalf("expected no errors, got %v", errs)
		}
	})

	// Invalid: TCP server cert without key.
	t.Run("TCP server cert without key errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSCertPath: "/c.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "tcpTLSCertPath") {
			t.Fatalf("expected tcpTLSCertPath error, got %v", errs)
		}
	})

	// Invalid: TCP server cert+key without CA (client stays plaintext, server is TLS).
	t.Run("TCP server cert+key without CA errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSCertPath: "/c.pem",
			TCPTLSKeyPath:  "/k.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "tcpTLSCAPath") {
			t.Fatalf("expected tcpTLSCAPath error, got %v", errs)
		}
	})

	// Invalid: TCP client-CA without server cert/key.
	t.Run("TCP client-CA without server cert errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSClientCAPath: "/client-ca.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "tcpTLSClientCAPath") {
			t.Fatalf("expected tcpTLSClientCAPath error, got %v", errs)
		}
	})

	// Invalid: TCP client cert without CA.
	t.Run("TCP client cert without CA errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSClientCertPath: "/client.pem",
			TCPTLSClientKeyPath:  "/client-key.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "tcpTLSClientCertPath") {
			t.Fatalf("expected tcpTLSClientCertPath error, got %v", errs)
		}
	})

	// Invalid: TCP CA without server cert/key (client-side TLS without server-side TLS).
	t.Run("TCP CA without server cert errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSCAPath: "/ca.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "tcpTLSCertPath") {
			t.Fatalf("expected tcpTLSCertPath error, got %v", errs)
		}
	})

	// Invalid: TCP client cert/key without server cert/key.
	t.Run("TCP client cert without server cert errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSClientCertPath: "/client.pem",
			TCPTLSClientKeyPath:  "/client-key.pem",
			TCPTLSCAPath:         "/ca.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "tcpTLSCertPath") {
			t.Fatalf("expected tcpTLSCertPath error, got %v", errs)
		}
	})

	// Invalid: NATS client cert without CA.
	t.Run("NATS client cert without CA errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			NATSAddress:           "tls://nats:4222",
			NATSTLSClientCertPath: "/client.pem",
			NATSTLSClientKeyPath:  "/client-key.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "natsTLSClientCertPath") {
			t.Fatalf("expected natsTLSClientCertPath error, got %v", errs)
		}
	})

	// Invalid: NATS TLS with nats:// address.
	t.Run("NATS TLS with nats:// address errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			NATSAddress:   "nats://nats:4222",
			NATSTLSCAPath: "/ca.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "natsAddress") {
			t.Fatalf("expected natsAddress error, got %v", errs)
		}
	})

	// Invalid: NATS TLS without natsAddress (runtime would default to nats:// and fail).
	t.Run("NATS TLS without natsAddress errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			NATSTLSCAPath: "/ca.pem",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "natsAddress") {
			t.Fatalf("expected natsAddress error, got %v", errs)
		}
	})

	// Valid: NATS TLS with tls:// address and CA.
	t.Run("NATS TLS with tls:// address and CA is valid", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			NATSAddress:   "tls://nats:4222",
			NATSTLSCAPath: "/ca.pem",
		}, field.NewPath("infrastructure"))
		if len(errs) != 0 {
			t.Fatalf("expected no errors, got %v", errs)
		}
	})

	// Invalid: tcpTLSServerName without tcpTLSCAPath (SNI override is inert without a TLS connector).
	t.Run("TCP server name without CA errors", func(t *testing.T) {
		errs := validateInfrastructure(&configv1alpha1.InfrastructureConfiguration{
			TCPTLSServerName: "dynamo-worker.dynamo-system.svc.cluster.local",
		}, field.NewPath("infrastructure"))
		if !hasFieldError(t, errs, "tcpTLSServerName") {
			t.Fatalf("expected tcpTLSServerName error, got %v", errs)
		}
	})
}

func TestValidateKaiSchedulerName(t *testing.T) {
	for _, tc := range []struct {
		name  string
		valid bool
	}{
		{name: "", valid: true},
		{name: "kai-scheduler", valid: true},
		{name: "runai-scheduler", valid: true},
		{name: "scheduler.example.com", valid: true},
		{name: "Runai-Scheduler"},
		{name: " runai-scheduler "},
		{name: "runai_scheduler"},
		{name: strings.Repeat("a", 254)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Validate the configured KAI scheduler name")
			cfg := validConfig()
			cfg.Orchestrators.KaiScheduler.SchedulerName = tc.name
			errs := ValidateOperatorConfiguration(cfg)

			t.Log("Verify scheduler validation reports the configuration field")
			if tc.valid {
				if len(errs) != 0 {
					t.Fatalf("unexpected validation errors: %v", errs)
				}
			} else if len(errs) == 0 || errs[0].Field != "orchestrators.kaiScheduler.schedulerName" {
				t.Fatalf("expected schedulerName error, got %v", errs)
			}
		})
	}
}

// D-DEP-10 (SRD MDL-14), D-DSC-02 (SRD DSC-02), D-SEC-02 (SRD SEC-L2-02): the platform L2
// settings form a configuration the frontend accepts.
func TestValidateOperatorConfiguration_L2(t *testing.T) {
	const pemBundle = "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n"
	for _, test := range []struct {
		name     string
		l2       configv1alpha1.L2Configuration
		wantErrs []string
	}{
		{name: "absent leaves L2 unavailable"},
		{name: "discovery seed with CA, features and capacity", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
			DiscoverySeed: "https://stargate.l2.example:443", TLS: configv1alpha1.L2TLSConfiguration{CABundle: pemBundle},
			AllowedFeatures: []string{"kv_aware_selection", "token_input"}, DefaultInputTPSCapacity: new(1000.0)}},
		{name: "single seed insecure with server name", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
			Seed: "stargate.l2.svc:4433", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true, ServerName: "stargate"}}},
		{name: "both seeds", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
			DiscoverySeed: "https://a", Seed: "b:1", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}},
			wantErrs: []string{"l2.seed: Forbidden: discoverySeed and seed are mutually exclusive"}},
		{name: "malformed seeds", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true}, DiscoverySeed: "stargate:443", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}},
			wantErrs: []string{`l2.discoverySeed: Invalid value: "stargate:443": must be an https:// (or, for development, http://) URL with a host`}},
		{name: "seed without port", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true}, Seed: "stargate", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}},
			wantErrs: []string{`l2.seed: Invalid value: "stargate": must be host:port`}},
		{name: "no trust", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true}, Seed: "s:1"},
			wantErrs: []string{"l2.tls.caBundle: Required value: L2 needs a CA bundle, or insecure for local development"}},
		{name: "both trusts and a bad bundle", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true}, Seed: "s:1", TLS: configv1alpha1.L2TLSConfiguration{CABundle: "not pem", Insecure: true}},
			wantErrs: []string{
				"l2.tls.insecure: Forbidden: caBundle and insecure are mutually exclusive",
				`l2.tls.caBundle: Invalid value: "<PEM>": must be a PEM bundle starting with a CERTIFICATE block`,
			}},
		{name: "server name with the replica list", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true}, DiscoverySeed: "https://a", TLS: configv1alpha1.L2TLSConfiguration{CABundle: pemBundle, ServerName: "x"}},
			wantErrs: []string{"l2.tls.serverName: Forbidden: applies to seed only: listed replicas are dialed with the server name the list names"}},
		{name: "no feed trust", l2: configv1alpha1.L2Configuration{Seed: "s:1", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}},
			wantErrs: []string{"l2.feed.caBundle: Required value: L2 needs the CA of the frontends' accounting-feed certificates (new setting; Helm value dynamo-operator.l2.feed.caBundle), or l2.feed.insecure for local development"}},
		{name: "both feed trusts and a bad bundle", l2: configv1alpha1.L2Configuration{Seed: "s:1", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
			Feed: configv1alpha1.L2FeedConfiguration{CABundle: "not pem", Insecure: true}},
			wantErrs: []string{
				"l2.feed.insecure: Forbidden: caBundle and insecure are mutually exclusive",
				`l2.feed.caBundle: Invalid value: "<PEM>": must be a PEM bundle starting with a CERTIFICATE block`,
			}},
		{name: "production check refuses development settings", l2: configv1alpha1.L2Configuration{DiscoverySeed: "http://a", ProductionConfigCheck: true,
			TLS: configv1alpha1.L2TLSConfiguration{Insecure: true}, Feed: configv1alpha1.L2FeedConfiguration{Insecure: true}},
			wantErrs: []string{
				"l2.tls.insecure: Forbidden: not allowed with productionConfigCheck",
				"l2.feed.insecure: Forbidden: not allowed with productionConfigCheck",
				"l2.discoverySeed: Forbidden: an http:// seed is not allowed with productionConfigCheck",
			}},
		{name: "production check with verified trust", l2: configv1alpha1.L2Configuration{DiscoverySeed: "https://a", ProductionConfigCheck: true,
			TLS: configv1alpha1.L2TLSConfiguration{CABundle: pemBundle}, Feed: configv1alpha1.L2FeedConfiguration{CABundle: pemBundle, Listen: "[::]:4434"}}},
		{name: "feed listen on another port", l2: configv1alpha1.L2Configuration{Seed: "s:1", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
			Feed: configv1alpha1.L2FeedConfiguration{Insecure: true, Listen: "0.0.0.0:9000"}},
			wantErrs: []string{`l2.feed.listen: Invalid value: "0.0.0.0:9000": must be 4434 or a socket address whose port is 4434, such as [::]:4434`}},
		{name: "feed CA", l2: configv1alpha1.L2Configuration{Seed: "s:1", TLS: configv1alpha1.L2TLSConfiguration{Insecure: true},
			Feed: configv1alpha1.L2FeedConfiguration{CABundle: pemBundle}, RelayImage: "example/dynamo:1"}},
		{name: "unknown and duplicate features, bad capacity", l2: configv1alpha1.L2Configuration{Feed: configv1alpha1.L2FeedConfiguration{Insecure: true},
			AllowedFeatures: []string{"token_input", "warp_drive", "token_input"}, DefaultInputTPSCapacity: new(0.0)},
			wantErrs: []string{
				"l2.defaultInputTPSCapacity: Invalid value: 0: must be a positive, finite number of input tokens per second",
				`l2.allowedFeatures[1]: Unsupported value: "warp_drive": supported values: "kv_aware_selection", "token_input", "mid_stream_migration", "stateful_responses", "rendered_requests"`,
				`l2.allowedFeatures[2]: Duplicate value: "token_input"`,
			}},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Validate a defaulted configuration with the L2 section under test")
			cfg := validConfig()
			cfg.L2 = test.l2
			configv1alpha1.SetDefaultsOperatorConfiguration(cfg)
			errs := ValidateOperatorConfiguration(cfg)
			got := make([]string, 0, len(errs))
			for _, err := range errs {
				got = append(got, err.Error())
			}
			if len(test.wantErrs) == 0 && len(got) == 0 {
				return
			}
			if strings.Join(got, "\n") != strings.Join(test.wantErrs, "\n") {
				t.Fatalf("errors:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(test.wantErrs, "\n"))
			}
		})
	}

	t.Log("Defaults bound the withdrawal and pace the status reads")
	cfg := &configv1alpha1.OperatorConfiguration{}
	configv1alpha1.SetDefaultsOperatorConfiguration(cfg)
	if cfg.L2.WithdrawalTimeout.Duration != 2*time.Minute || cfg.L2.StatusInterval.Duration != 15*time.Second {
		t.Fatalf("L2 defaults = %v, %v", cfg.L2.WithdrawalTimeout, cfg.L2.StatusInterval)
	}
}
