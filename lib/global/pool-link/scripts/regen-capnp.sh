#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Regenerates pool-link's checked-in Cap'n Proto code (src/wire/generated/) from the schemas
# (schema/pool_link.capnp, schema/released/v0_19_2_quic.capnp). Run it after changing a schema or
# the pinned `capnpc` version (Cargo.toml [dev-dependencies]), then commit the result.
#
# The generator is the `capnpc` crate at its pinned version, driven by the ignored test
# `regenerate` in tests/capnp_generated.rs, so every machine writes the same bytes. It needs the
# Cap'n Proto compiler (`capnp`) on PATH, as `capnpc` runs `capnp compile`.
#
# Usage: lib/global/pool-link/scripts/regen-capnp.sh [extra cargo args]

set -euo pipefail

if ! command -v capnp >/dev/null 2>&1; then
    echo "error: the Cap'n Proto compiler (capnp) is not on PATH" >&2
    echo "       install it (for example: apt-get install capnproto, brew install capnp)" >&2
    exit 1
fi

crate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${crate_dir}"
cargo test -p dynamo-pool-link --test capnp_generated "$@" -- --ignored --exact regenerate
cargo test -p dynamo-pool-link --test capnp_generated "$@" -- --exact generated_code_is_current
git -C "${crate_dir}" status --short -- src/wire/generated
