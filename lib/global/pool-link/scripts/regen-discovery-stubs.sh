#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Regenerates the checked-in WatchStargates stubs (src/discovery/pb/) from
# schema/watch_stargates.proto (D-DSC-06). Needs protoc (PROTOC, else on the PATH). The same test
# compares them in CI: cargo test -p dynamo-pool-link --test discovery_stubs
set -euo pipefail
cd "$(dirname "$0")/.."
command -v "${PROTOC:-protoc}" >/dev/null || { echo "protoc not found; set PROTOC" >&2; exit 1; }
POOL_LINK_REGENERATE_STUBS=1 cargo test -p dynamo-pool-link --test discovery_stubs -- --nocapture
