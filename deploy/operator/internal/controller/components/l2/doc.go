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
//   - D-DEP-10 (SRD MDL-01, MDL-14, PSA-08): the frontend gets operator-owned
//     DYN_L2_* environment, placed first, its replica ID from the Pod UID, the
//     ServiceAccount `<dgd>-l2` and a projected token with audience `stargate`.
//   - D-DEP-11 (SRD MDL-15, BKD-07): the declaration lives in the ConfigMap
//     `<dgd>-l2` as its only key `pool.json`, mounted as a directory without
//     subPath; the Pod template names the ConfigMap only, so a declaration
//     change never changes the template or restarts a Pod.
//   - D-DEP-12 (SRD MDL-16, MDL-02, OBS-11): L2Accepted, L2Routable and
//     L2Coverage, read from the frontends' `dynamo_frontend_l2_stargate_replicas`
//     metric (summed per state, so both of its shapes read alike) and the
//     withdrawal gauges `dynamo_frontend_l2_withdrawn{cause}` and
//     `dynamo_frontend_l2_withdrawn_generation`, by the Observer, off the
//     reconcile path, from the graph's own frontend Pods only. A failed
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
//     status.l2.declaredAt and the earliest start among those running Pods
//     (a routine restart is a fresh start), then False with reason NotMember
//     naming the seed and ingress to check (Pending is always Unknown). A
//     replica without L2 metrics is reported from readiness (ProxyNotRunning,
//     this operator's equivalent of the Pylon Operator's WaitingForUpstream,
//     or NoReplicas), never as NotMember, and without that bound. The
//     NotAccepted message is neutral (the pool is not declared, or is being
//     withdrawn). The frontend's metrics count Stargate replicas without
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
//     held until every running frontend Pod was read in one pass and has
//     left (ReplicaMembership.Left: with the withdrawal gauges, withdrawn at
//     the last declared generation, or never declared; from an older
//     frontend, a member of none, and neither joining nor unresponsive), or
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
//   - D-SG-32 (SRD SEL-05, SEL-06, PXY-14, ING-17, UC-1): L2 frontends run
//     Dynamo session affinity in soft mode.
//
// The file format is pool-link's (`lib/global/pool-link/src/control/declaration.rs`,
// `PoolDeclaration::parse`): field for field and rule for rule, so the frontend
// and Pylon read what this package writes. The declaration carries no desired
// state: drains are managed top-down by Stargate (SDD D-SG-23), so the operator
// does not write the deprecated `desired_state` and `drain_*` keys.
//
// Design note (D-DEP-10): platform settings (seed, trust, capacity) reach the
// frontend through `configMapKeyRef` environment entries on a second
// operator-owned ConfigMap, `<dgd>-l2-platform`, which also carries the CA
// bundle file. The Pod template then depends only on the DGD, so every
// workload provider renders it without operator configuration, as it renders
// Retune, and an operator configuration change does not roll any frontend.
// The declaration ConfigMap keeps `pool.json` as its only key, as the shared
// operator contract requires. A changed seed or CA reaches a frontend only when
// its Pod next starts (the frontend reads both once, at startup).
//
// Rotation procedure for a seed or CA change: (1) change the operator's
// `l2` configuration; for a CA, ship a bundle that holds both the old and the
// new CA. (2) The operator rewrites every `<dgd>-l2-platform`; no Pod
// restarts. (3) Restart the frontends, for example by deleting their Pods a
// few at a time (`kubectl delete pod -l
// nvidia.com/dynamo-graph-deployment-name=<dgd>,nvidia.com/dynamo-component=<frontend>`);
// the engines are not touched. (4) For a CA, once Stargate serves
// certificates of the new CA, drop the old CA from the bundle and restart the
// frontends again.
//
// Design note (D-DEP-10): the frontend runs as `<dgd>-l2` instead of the
// ServiceAccount it would otherwise use (the discovery ServiceAccount, the
// namespace's Dynamo component ServiceAccount, or `default`). The operator
// copies that ServiceAccount's imagePullSecrets into `<dgd>-l2` and binds the
// discovery Role to it; its other grants (RBAC bindings, workload-identity
// annotations) do not apply to an L2 frontend.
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
