<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-l2-relay: the Dynamo pool relay of L2

The separate pool relay for Dynamo pools (L2 SDD 3.6, D-PRL-09): one Deployment per
DynamoGraphDeployment with `spec.l2`, at least two replicas, active-active. Each replica
announces the pool to every Stargate replica, holds its lease, reads every frontend replica's
accounting feed, gathers the pool-wide state once (readiness from the discovery cards and
instance watches, KV capacity and concurrency from the cards, KV in use from the `kv_metrics`
collector; the `scheduler_load` router load is gathered but has no wire field yet), and
publishes the pool keyed by frontend replica. The frontends keep admission,
accounting, drain handling and the serving tunnel, and open no control stream.

The crate is pool-link's relay core (`dynamo-pool-link`, module `relay`) plus the Dynamo inputs:
the proxy roster from the frontend Service's EndpointSlices (`src/roster.rs`) and the pool-wide
state from `dynamo-pool-relay`'s serving state, used as a library (`src/state.rs`). Main's Pool
Relay host, CKF actor and gRPC listener do not run.

`src/lib.rs` is the reference: every flag and variable, the ports and probes, the mounts and the
RBAC the Dynamo operator renders for the relay and for the frontends (D-DEP-10). In short:

- Binary: `dynamo-l2-relay` (`cargo build --release -p dynamo-l2-relay`); flags fall back to
  `L2_RELAY_*` variables (`dynamo-l2-relay --help`).
- Required: `L2_RELAY_DECLARATION`, `L2_RELAY_SEED`, `L2_RELAY_STARGATE_CA`,
  `L2_RELAY_STARGATE_TOKEN` (audience `stargate`), `L2_RELAY_FEED_TOKEN` (audience `l2-feed`),
  `L2_RELAY_FEED_CA`, `L2_RELAY_PROXY_SERVICE`, `L2_RELAY_FEED_PORT`,
  `L2_RELAY_DYNAMO_NAMESPACES`, `DYN_DISCOVERY_BACKEND=kubernetes` (pod mode), `POD_UID`,
  `POD_NAME`, `POD_NAMESPACE`.
- HTTP port 8080: `/health` (readiness: a declaration read and a member of a Stargate replica),
  `/live`, `/metrics` (`l2_relay_*`).
- RBAC: `endpointslices.discovery.k8s.io` get/list/watch; `dynamoworkermetadatas.nvidia.com`
  get/list/watch/create/patch/delete.

Tests:

```bash
cargo test -p dynamo-l2-relay
```
