// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package l2 compiles a DynamoGraphDeployment's spec.l2 into an L2 pool: the
// declaration file pool-link reads, the operator-owned objects that carry it,
// and the wiring of the graph's frontend as the pool's proxy.
//
// SDD 5 items implemented here:
//   - D-DEP-03 (SRD MDL-01, SVC-06, MDL-06): the operator, not the owner,
//     produces every pool component. The first declaration's generation is
//     the current time in Unix milliseconds (never below the DGD's creation
//     time, never metadata.generation); a declaration after an in-place
//     withdrawal rises to the current time, at least one above the last. It
//     is kept in status.l2.generation and never lowered: its floor is the
//     higher of that and the generation in the declaration ConfigMap's
//     `pool.json`, which is ignored when a tenant wrote it (more than
//     MaxGenerationLead ahead, or above MaxInt64); the arithmetic saturates.
//     With both lost the next declaration is a first declaration again.
//     D-PRL-02 (SRD PRL-02, DSC-07) fences withdrawals with it.
//   - D-DEP-08 (SRD MDL-12, MDL-13, UC-2, UC-4): the owner writes only models,
//     features, weight and sessionAffinity; the routing key comes from the
//     namespace label `l2.nvidia.com/routing-key`; D-SEC-05 (SRD PSA-08, PSA-09, PSA-10)
//     binds the same namespace to the same key.
//   - D-DEP-10 (SRD MDL-01, MDL-14, PSA-08), D-PRL-09 (SRD PRL-01, PRL-03,
//     PRL-07, PRL-10, PSA-10), D-PXY-15 (SRD PXY-07, PRL-07, PRL-10): the
//     frontend gets operator-owned DYN_L2_* environment, placed first, its
//     replica ID from the Pod UID, the ServiceAccount `<dgd>-l2` and a
//     projected token with audience `stargate`, and the feed: DYN_L2_FEED_*
//     environment, container port 4434/UDP and the certificate Secret
//     `<dgd>-l2-feed-tls` (a prerequisite the platform or cert-manager
//     provides; the operator renders no Certificate, as it has no
//     cert-manager dependency, and refuses a pool that is not wired yet
//     while the Secret is missing, FeedCertificateMissing). The feed settings
//     are rendered only while the Secret exists (status.l2.feedCertificate,
//     read from the Secret at each reconcile): a wired pool whose Secret goes
//     missing keeps serving, its frontends are rendered without a feed
//     (degraded: the relay publishes no pool totals) so no Pod waits in
//     ContainerCreating, and they roll again once it exists; the L2Accepted
//     message names the Secret. The pool's separate
//     relay (relay_render.go, dgd_l2_relay.go) is the Deployment
//     `<dgd>-l2-relay` (2 replicas, RollingUpdate maxUnavailable 0 maxSurge 1,
//     command `dynamo-l2-relay`, probes on 8080), its ServiceAccount
//     `<dgd>-l2-relay` (the publish right only, registered by the platform
//     with `publishes_for: <dgd>-l2`), a Role and RoleBinding
//     (endpointslices get/list/watch; dynamoworkermetadatas
//     get/list/watch/create/patch/delete), projected tokens for audiences
//     `stargate` and `l2-feed`, the declaration ConfigMap and the CA bundles,
//     (optionally, l2.feed.networkPolicy, default off) a NetworkPolicy
//     admitting UDP 4434 to the frontends only from the relay Pods, and a
//     ClusterRoleBinding of `<dgd>-l2` to `system:auth-delegator`
//     (TokenReview). `L2_RELAY_DYNAMO_NAMESPACES` is computed by Pool Relay's
//     `sourceNamespaces`; a graph with `globalDynamoNamespace`, with discovery
//     other than Kubernetes pod mode, or with no worker is refused
//     (UnsupportedSourceScope, UnsupportedDiscovery, NoWorkers) and gets no
//     relay. The frontend's readiness reports `waiting_for: l2_tunnel` until
//     its first tunnel connects; membership is the relay's.
//   - D-DEP-11 (SRD MDL-15, BKD-07): the declaration lives in the ConfigMap
//     `<dgd>-l2` as its only key `pool.json`, mounted as a directory without
//     subPath; the Pod template names the ConfigMap only, so a declaration
//     change never changes the template or restarts a Pod.
//   - D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): L2Accepted, L2Routable and
//     L2Coverage, read from the relays' `l2_relay_stargate_replicas`
//     metric (summed per state, so both of its shapes read alike) and the
//     withdrawal gauges `l2_relay_withdrawn{cause}` and
//     `l2_relay_withdrawn_generation`, by the Observer, off the
//     reconcile path, from the graph's own relay Pods only (OwnedRelayPods). A failed
//     scrape is Unknown, never "not a member": a Pod's last good reading
//     stands in for ReuseIntervals intervals. A refused announcement surfaces
//     with Stargate's refusal code (the `refusal` label) on L2Routable and
//     L2Accepted, and a replica withdrawn because Stargate refused the
//     declared generation as withdrawn sets L2Routable False with reason
//     PoolWithdrawnByStargate and one Warning event. After a new generation
//     is declared the Observer's readings are discarded (Observer.Invalidate).
//     A declaration of a new generation, after an in-place withdrawal and
//     also the first one, opens the Pylon Operator's re-declaration window
//     (Redeclaration, RedeclarationGrace), so a new DGD raises no Warning
//     while its first frontends start:
//     L2Routable and L2Coverage are Unknown with reason Pending, with no
//     event, until a read shows a member, PoolWithdrawnByStargate or a
//     configuration refusal code, at most one minute. A replica whose gauges
//     show it has not applied the current declaration reads Pending for
//     DeclarationNotAppliedGrace (3 minutes) after status.l2.declaredAt (when
//     the current generation was declared; tuning does not move it), then
//     L2Routable is False with reason DeclarationNotApplied; a configuration
//     refusal ranks above both, Pods being deleted are not counted, and the
//     Member message names such replicas. A replica with an empty Stargate
//     replica list covers nothing (its one tracked entry may be the list
//     seed's refusal), and with no listed replica L2Coverage is Unknown with
//     reason Pending; so is L2Routable while the replicas whose pool proxy
//     runs report no Stargate replica, or every replica they track is still
//     joining, for 3 minutes from the later of
//     status.l2.declaredAt and the earliest start among those running relay Pods
//     (a routine restart is a fresh start), then False with reason NotMember
//     naming the seed and ingress to check (Pending is always Unknown). A
//     replica without L2 metrics is reported from readiness (ProxyNotRunning,
//     this operator's equivalent of the Pylon Operator's WaitingForUpstream,
//     or NoReplicas), never as NotMember, and without that bound. The
//     NotAccepted message is neutral (the pool is not declared, or is being
//     withdrawn). The relay's metrics count Stargate replicas without
//     naming them, so the Partial message gives the best count and says the
//     missing replicas cannot be named. The Pod cache
//     keeps the containers' start for it. While the declaration is refused or
//     removed, during the withdrawal and, with spec.l2 still set, after its
//     release, L2Routable is False with reason NotAccepted, ranked first
//     whatever the replicas report, and L2Coverage False with reason
//     NotRoutable; they are removed only with spec.l2. An Unknown L2Routable is requeued with a backoff of one to
//     four status intervals, and at the end of a window or grace. The
//     L2Routable reasons follow the order both operators share
//     (Snapshot.Conditions). The names follow the Pylon
//     Operator's: coverage AllStargates or Partial, L2Accepted
//     FeaturesDropped, status.l2.withdrawnAt, the PoolRedeclared event, and
//     one event per L2 condition status or reason change (Normal to True,
//     Warning to False, none to Unknown). status.l2 carries the pool ID and,
//     while declared, the routing key.
//   - D-DEP-13 (SRD MDL-17, PRL-02): withdrawal removes the `pool.json` key,
//     never the ConfigMap, and the finalizer `l2.nvidia.com/pool` is the
//     durable marker that the frontend carries L2 wiring. The finalizer is
//     held until every running relay Pod was read in one pass and has
//     left (ReplicaMembership.Left: with the withdrawal gauges, withdrawn at
//     the last declared generation, or never declared; from an older
//     relay, a member of none, and neither joining nor unresponsive), or
//     until the bound, measured from the DGD's deletion or status.l2.withdrawnAt
//     (restarted only when it predates status.l2.declaredAt), never from a
//     write. Only readings begun after pool.json was removed count: the
//     Observer's readings are invalidated before the removal is written, so a
//     removal the server applied but the client saw fail is covered too, once
//     per withdrawal; Invalidate only discards readings (no wake, no event),
//     so a removal that keeps failing cannot spin the Observer. A
//     removal is reported with a Normal PoolWithdrawing event. After an
//     in-place release the pool's objects (ServiceAccount, discovery
//     RoleBinding, platform ConfigMap and the emptied declaration ConfigMap)
//     stay while spec.l2 is set or a Pod runs as the pool identity: a
//     deleted ConfigMap leaves the mounted file in place, and a
//     ServiceAccount created again has a new UID, which refuses a wired Pod's
//     token. Garbage collection removes them with the DGD.
//   - D-DEP-16 (SRD BKD-05, BKD-07, UC-7): declared features are the
//     intersection of what the Dynamo frontend supports, what the platform
//     allows and what the owner requested.
//   - D-PXY-14 (SRD PXY-16), D-DEP-10: every L2 frontend gets
//     DYN_ENABLE_ANTHROPIC_API=true, operator-owned like the other DYN_L2_*
//     settings (admission refuses the variable and the flags
//     `--enable-anthropic-api` and `--no-enable-anthropic-api` on the
//     frontend), so the pool serves the Anthropic Messages format and not a
//     404 on `/v1/messages`.
//   - D-SG-32 (SRD SEL-05, SEL-06, PXY-14, ING-17, UC-1): L2 frontends run
//     Dynamo session affinity in soft mode.
//
// The file format is pool-link's (`lib/global/pool-link/src/control/declaration.rs`,
// `PoolDeclaration::parse`): field for field and rule for rule, so the frontends,
// the relay and Pylon read what this package writes. The declaration carries no desired
// state: drains are managed top-down by Stargate (SDD D-SG-23), so the operator
// does not write the deprecated `desired_state` and `drain_*` keys.
//
// Design note (D-DEP-10): platform settings (seed, trust, capacity) reach the
// frontend and the relay through `configMapKeyRef` environment entries on a
// second operator-owned ConfigMap, `<dgd>-l2-platform`, which also carries the
// CA bundle files (Stargate's and the feed's). The Pod template then depends only on the DGD, so every
// workload provider renders it without operator configuration, as it renders
// Retune, and an operator configuration change does not roll any frontend.
// The declaration ConfigMap keeps `pool.json` as its only key, as the shared
// operator contract requires. A changed seed or CA reaches a frontend or relay only when
// its Pod next starts (both read it once, at startup).
//
// Rotation procedure for a seed or CA change: (1) change the operator's
// `l2` configuration; for a CA, ship a bundle that holds both the old and the
// new CA. (2) The operator rewrites every `<dgd>-l2-platform`; no Pod
// restarts. (3) Restart the relay and the frontends, for example by deleting their Pods a
// few at a time (`kubectl delete pod -l
// nvidia.com/dynamo-graph-deployment-name=<dgd>,nvidia.com/dynamo-component=<frontend>`);
// the engines are not touched. (4) For a CA, once Stargate serves
// certificates of the new CA, drop the old CA from the bundle and restart them
// again.
//
// Design note (D-DEP-10): the frontend runs as `<dgd>-l2` instead of the
// ServiceAccount it would otherwise use (the discovery ServiceAccount, the
// namespace's Dynamo component ServiceAccount, or `default`). The operator
// copies that ServiceAccount's imagePullSecrets into `<dgd>-l2` and binds the
// discovery Role to it; its other grants (RBAC bindings, workload-identity
// annotations) do not apply to an L2 frontend.
//
// Design note (D-DEP-10): the feed's ClusterRoleBinding `dynamo-l2-feed-<hash of
// namespace/dgd>` is cluster-scoped, so
// it carries no owner reference (a namespaced owner cannot own it): it holds
// the DGD's name and namespace as labels and its UID as an annotation, the
// operator replaces one an earlier DGD of the same name left and refuses one it
// did not write, and the finalizer flow deletes it before releasing the
// finalizer (D-DEP-13). The finalizer is written before the binding, so a DGD
// deleted at any point has the finalizer flow delete it. A namespace-restricted
// operator cannot write cluster objects, so it renders none and the platform
// binds `<dgd>-l2` to `system:auth-delegator`; nothing then surfaces a missing
// binding except a feed that fails TokenReview and pool totals that stay
// absent.
//
// Design note (D-PXY-15): the feed is protected by TLS (the frontend serves the
// certificate of `<dgd>-l2-feed-tls`, the relay verifies it against
// l2.feed.caBundle), the relay's projected token (audience `l2-feed`) validated
// with the TokenReview API, and the check that its account is the configured
// relay account. The NetworkPolicy `<dgd>-l2-feed` is defence in depth and the
// platform's choice (l2.feed.networkPolicy, default off): a policy that selects
// the frontend Pods isolates them for ingress, and an allow-only API cannot say
// "deny just UDP 4434", so the operator never adds an allow for the frontends'
// other ingress; where it is enabled, the platform must already allow HTTP and
// metrics to the frontends. Egress policies (relay to frontends on 4434 and to
// Stargate) are the platform's too. Adding the feed to the frontend's Pod
// template rolls the frontends of a pool declared before this operator version
// once, when its feed certificate Secret exists.
//
// Design note (D-SEC-02): l2.productionConfigCheck (the chart turns it on)
// renders DYN_L2_PRODUCTION_CONFIG_CHECK on the frontends and
// L2_RELAY_PRODUCTION_CONFIG_CHECK on the relay, through the platform ConfigMap,
// so they refuse development-only settings; the operator itself refuses an
// insecure trust or an http seed in that configuration. Owners cannot set
// either variable: admission refuses DYN_L2_* on the frontend, and the relay's
// environment drops owner copies of L2_RELAY_* names.
//
// Design note (D-PXY-15): l2.feed.listen is the frontends' feed bind, `4434` or
// `[::]:4434` (the port must stay 4434): an IPv6-only cluster needs the latter,
// since the relay dials the roster's IPv6 addresses. The relay's TLS server
// name for the frontends is `<service>.<namespace>.svc`.
//
// Design note (D-PRL-09): the relay copies the graph's event-plane choice
// (DYN_EVENT_PLANE, NATS_SERVER) from literal values only. A graph on NATS with
// TLS or secret-sourced settings (NATS_TLS_*, valueFrom) is not supported by
// the relay in this slice: its kv_metrics are then absent, so pool totals that
// need them are absent too. ZMQ, the default, needs nothing.
//
// Design note (D-DEP-13): the relay stops after its pool left L2: the Deployment
// is deleted by retirePool once the finalizer is released (withdrawn, or past
// the bound), and the relay's ServiceAccount, the platform and declaration
// ConfigMaps stay until its Pods are gone (RelayPodsRemain, which does not
// read the Deployment retirement has deleted).
//
// Design note (D-DEP-13): a frontend Pod created while a pool is withdrawing
// (the key is removed but the wiring is still rendered) finds no
// declaration file. A frontend that exports the withdrawal gauges starts
// withdrawn (`cause="undeclared"`), announces nothing and counts as left. An
// older frontend refuses to start until the finalizer is released and the
// wiring removed, at most withdrawalTimeout later; such a Pod is running but
// cannot be read, so the withdrawal then waits for the full bound.
//
// Design note for the coordinator (D-DEP-03, D-DEP-12): the SDD names "a
// refusal cleared" as a trigger for raising the generation, and D-DEP-12 has
// the operator detect replicas withdrawn by a refusal. The operator detects
// them (a replica's `withdrawn{cause="refused"}` at the declared generation)
// and reports them as L2Routable False with reason PoolWithdrawnByStargate
// and a Warning event, but it does not raise the generation on its own:
// Stargate refuses the generation because it holds a withdrawal of it, and a
// raise without a withdrawal of the operator's own would fight Stargate's
// fence (for example after a transient loss of the mounted file made a
// replica withdraw). The owner, or a later slice with a rule for when the
// fence may be overridden, declares a higher generation by removing spec.l2
// and restoring it once the withdrawal finished; the operator raises the
// generation on that re-declaration.
package l2
