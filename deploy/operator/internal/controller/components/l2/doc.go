// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package l2 compiles a DynamoGraphDeployment's spec.l2 into an L2 pool: the
// declaration file pool-link reads, the operator-owned objects that carry it,
// and the wiring of the graph's frontend as the pool's proxy.
//
// SDD 5 items implemented here:
//   - D-DEP-03 (SRD MDL-01, SVC-06, MDL-06): the operator, not the owner,
//     produces every pool component; the declaration is stamped with a
//     generation, the owning DGD's creation time in Unix milliseconds
//     (D-PRL-02, SRD PRL-02, DSC-07), never metadata.generation.
//   - D-DEP-08 (SRD MDL-11, MDL-12, UC-2, UC-4): the owner writes only models,
//     features, weight and sessionAffinity; the routing key comes from the
//     namespace label `l2.nvidia.com/routing-key` (D-SEC-05, SRD PSA-08..10).
//   - D-DEP-10 (SRD MDL-01, MDL-13, PSA-08): the frontend gets operator-owned
//     DYN_L2_* environment, placed first, its replica ID from the Pod UID, the
//     ServiceAccount `<dgd>-l2` and a projected token with audience `stargate`.
//   - D-DEP-11 (SRD MDL-14, BKD-07): the declaration lives in the ConfigMap
//     `<dgd>-l2` as its only key `pool.json`, mounted as a directory without
//     subPath; the Pod template names the ConfigMap only, so a declaration
//     change never changes the template or restarts a Pod.
//   - D-DEP-12 (SRD MDL-15, MDL-02, OBS-11): L2Accepted, L2Routable and
//     L2Coverage, read from the frontends' `dynamo_frontend_l2_stargate_replicas`
//     metric.
//   - D-DEP-13 (SRD MDL-16, PRL-02): withdrawal removes the `pool.json` key,
//     never the ConfigMap, and the finalizer `l2.nvidia.com/pool` is the
//     durable marker that the frontend carries L2 wiring.
//   - D-DEP-16 (SRD BKD-05, BKD-07, UC-7): declared features are the
//     intersection of what the Dynamo frontend supports, what the platform
//     allows and what the owner requested.
//   - D-SG-32 (SRD SEL-05, SEL-06, PXY-14, ING-17, UC-1): L2 frontends run
//     Dynamo session affinity in soft mode.
//
// The file format is pool-link's (`lib/global/pool-link/src/control/declaration.rs`,
// `PoolDeclaration::parse`): field for field and rule for rule, so the frontend
// and Pylon read what this package writes. Desired state is always `active`:
// platform drain (D-DEP-15) is out of scope for this slice.
//
// Design note (D-DEP-10): platform settings (seed, trust, capacity) reach the
// frontend through `configMapKeyRef` environment entries on a second
// operator-owned ConfigMap, `<dgd>-l2-platform`, which also carries the CA
// bundle file. The Pod template then depends only on the DGD, so every
// workload provider renders it without operator configuration, as it renders
// Retune, and an operator configuration change does not roll any frontend.
// The declaration ConfigMap keeps `pool.json` as its only key, as the shared
// operator contract requires. A changed seed or CA reaches a frontend when its
// Pod next starts.
//
// Design note (D-DEP-13): the frontend refuses to start when DYN_L2_POOL_CONFIG
// names a missing file. A frontend Pod created while a pool is withdrawing (the
// key is removed but the wiring is still rendered) therefore fails to start
// until the finalizer is released and the wiring removed, at most
// withdrawalTimeout later; running Pods are unaffected.
package l2
