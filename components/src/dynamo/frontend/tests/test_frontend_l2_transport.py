# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The frontend passes its parsed L2 settings to the Rust entrypoint explicitly
(SDD 3.5, D-PXY-13): as ``L2Args`` on ``run_input``, never through os.environ."""

import argparse
import asyncio
import os
from unittest.mock import AsyncMock, Mock

import pytest

from dynamo.frontend import main as frontend
from dynamo.frontend.frontend_args import L2_ENV_VARS, FrontendArgGroup, FrontendConfig
from dynamo.llm import L2Args

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def test_native_binding_accepts_l2_args() -> None:
    assert isinstance(L2Args(), L2Args)
    assert isinstance(
        L2Args(
            seed="stargate:4433",
            pool_config="/pool.json",
            token_file="/token",
            replica_id="pod-1",
            tls_ca_path="/ca.pem",
            tls_server_name="stargate-0",
            tls_insecure=False,
        ),
        L2Args,
    )
    assert isinstance(
        L2Args(
            discovery_seed="https://stargate.l2.example",
            pool_config="/pool.json",
            tls_ca_path="/ca.pem",
            input_tps_capacity=8000.0,
            production_config_check=True,
        ),
        L2Args,
    )


@pytest.mark.parametrize(
    "argv",
    [
        [],
        [
            "--l2-seed",
            "stargate:4433",
            "--l2-pool-config",
            "/pool.json",
            "--l2-tls-insecure",
        ],
        [
            "--l2-discovery-seed",
            "http://127.0.0.1:50051",
            "--l2-pool-config",
            "/pool.json",
            "--l2-tls-insecure",
        ],
    ],
)
def test_frontend_passes_l2_settings_explicitly(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    for name in (
        *L2_ENV_VARS.values(),
        "DYN_BATCH_GATEWAY_URL",
        "DYN_INTERACTIVE",
        "DYN_KSERVE_GRPC_SERVER",
        "DYN_FRONTEND_ROUTE_EXTENSIONS",
        "DYN_SYSTEM_PORT",
        "DYN_ROUTER_MIN_INITIAL_WORKERS",
        "NATS_TLS_INSECURE",
    ):
        monkeypatch.delenv(name, raising=False)
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    config = FrontendConfig.from_cli_args(parser.parse_args(argv))
    config.validate()

    # Change the environment AFTER parsing: the binding must receive the parsed values.
    monkeypatch.setenv("DYN_L2_SEED", "later-environment:4433")
    monkeypatch.setattr(frontend, "parse_args", lambda: (config, None, None, None))
    monkeypatch.setattr(frontend, "_export_transport_tls_env", Mock())
    monkeypatch.setattr(frontend, "dump_config", Mock())
    monkeypatch.setattr(
        frontend, "warn_if_frontend_cpu_affinity_spans_numa_nodes", Mock()
    )
    monkeypatch.setattr(frontend, "DistributedRuntime", Mock())
    monkeypatch.setattr(frontend, "build_router_config", Mock(return_value=None))
    monkeypatch.setattr(frontend, "EntrypointArgs", Mock())
    monkeypatch.setattr(frontend, "make_engine", AsyncMock())
    l2_args = Mock()
    monkeypatch.setattr(frontend, "L2Args", l2_args)
    run_input = AsyncMock()
    monkeypatch.setattr(frontend, "run_input", run_input)

    async def run_frontend() -> None:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", Mock())
        await frontend.async_main()

    asyncio.run(run_frontend())

    assert l2_args.call_args.kwargs == config.l2_args()
    assert run_input.call_args.args[1] == "http"
    assert run_input.call_args.kwargs["l2"] is l2_args.return_value
    assert os.environ["DYN_L2_SEED"] == "later-environment:4433"
    for name in L2_ENV_VARS.values():
        if name != "DYN_L2_SEED":
            assert name not in os.environ
