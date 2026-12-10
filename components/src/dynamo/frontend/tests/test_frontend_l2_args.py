# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""L2 pool proxy flags (SDD 3.5, D-PXY-13; SRD PXY-12, PRC-03).

The flags default to the DYN_L2_* variables and reach the Rust entrypoint
explicitly, as ``dynamo.llm.L2Args`` (``FrontendConfig.l2_args``); with none set
every value is unset and the frontend starts nothing L2.
"""

import argparse

import pytest

from dynamo.frontend.frontend_args import L2_ENV_VARS, FrontendArgGroup, FrontendConfig

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.fixture(autouse=True)
def clear_l2_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        *L2_ENV_VARS.values(),
        "DYN_INTERACTIVE",
        "DYN_KSERVE_GRPC_SERVER",
    ):
        monkeypatch.delenv(name, raising=False)


def parse_frontend_config(argv: list[str]) -> FrontendConfig:
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    config = FrontendConfig.from_cli_args(parser.parse_args(argv))
    config.validate()
    return config


L2_ARGS = [
    "--l2-seed",
    "stargate.us-east.l2.example:4433",
    "--l2-pool-config",
    "/etc/dynamo/l2/pool.json",
]


DISCOVERY_ARGS = [
    "--l2-discovery-seed",
    "https://stargate.l2.example:443",
    "--l2-pool-config",
    "/etc/dynamo/l2/pool.json",
]


NO_L2 = {
    "discovery_seed": None,
    "seed": None,
    "pool_config": None,
    "token_file": None,
    "replica_id": None,
    "tls_ca_path": None,
    "tls_server_name": None,
    "tls_insecure": False,
    "input_tps_capacity": None,
    "feed_listen": None,
    "feed_cert_path": None,
    "feed_key_path": None,
    "feed_relay_account": None,
    "production_config_check": False,
}


# D-PXY-13 (SRD PXY-12, PRC-03): no L2 flag, nothing L2 passed to Rust.
def test_l2_is_off_without_flags() -> None:
    config = parse_frontend_config([])
    assert not config.l2_requested()
    assert config.l2_args() == NO_L2


def test_l2_cli_flags_become_binding_args() -> None:
    config = parse_frontend_config(
        [
            *L2_ARGS,
            "--l2-token-file",
            "/var/run/secrets/stargate/token",
            "--l2-replica-id",
            "pod-uid-1",
            "--l2-tls-ca-path",
            "/etc/dynamo/l2/ca.pem",
            "--l2-tls-server-name",
            "stargate-0.us-east.l2.example",
        ]
    )
    assert config.l2_requested()
    assert config.l2_args() == {
        "discovery_seed": None,
        "seed": "stargate.us-east.l2.example:4433",
        "pool_config": "/etc/dynamo/l2/pool.json",
        "token_file": "/var/run/secrets/stargate/token",
        "replica_id": "pod-uid-1",
        "tls_ca_path": "/etc/dynamo/l2/ca.pem",
        "tls_server_name": "stargate-0.us-east.l2.example",
        "tls_insecure": False,
        "input_tps_capacity": None,
        "feed_listen": None,
        "feed_cert_path": None,
        "feed_key_path": None,
        "feed_relay_account": None,
        "production_config_check": False,
    }


# D-DSC-02 (SRD DSC-02): the environment's replica list, one seed per environment.
def test_l2_discovery_seed_becomes_a_binding_arg() -> None:
    config = parse_frontend_config(
        [*DISCOVERY_ARGS, "--l2-tls-ca-path", "/etc/dynamo/l2/ca.pem"]
    )
    assert config.l2_requested()
    assert config.l2_args() == {
        **NO_L2,
        "discovery_seed": "https://stargate.l2.example:443",
        "pool_config": "/etc/dynamo/l2/pool.json",
        "tls_ca_path": "/etc/dynamo/l2/ca.pem",
    }


def test_l2_discovery_seed_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DYN_L2_DISCOVERY_SEED", "http://127.0.0.1:50051")
    monkeypatch.setenv("DYN_L2_POOL_CONFIG", "/pool.json")
    monkeypatch.setenv("DYN_L2_TLS_INSECURE", "1")
    config = parse_frontend_config([])
    assert config.l2_args()["discovery_seed"] == "http://127.0.0.1:50051"
    assert config.l2_args()["seed"] is None


def test_l2_discovery_seed_excludes_the_single_seed() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_frontend_config(
            [*DISCOVERY_ARGS, "--l2-seed", "stargate:4433", "--l2-tls-insecure"]
        )
    with pytest.raises(ValueError, match="applies to --l2-seed only"):
        parse_frontend_config(
            [
                *DISCOVERY_ARGS,
                "--l2-tls-insecure",
                "--l2-tls-server-name",
                "stargate-0.l2.example",
            ]
        )


def test_l2_environment_variables_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DYN_L2_SEED", "127.0.0.1:4433")
    monkeypatch.setenv("DYN_L2_POOL_CONFIG", "/pool.json")
    monkeypatch.setenv("DYN_L2_TLS_INSECURE", "true")
    config = parse_frontend_config([])
    assert config.l2_seed == "127.0.0.1:4433"
    assert config.l2_pool_config == "/pool.json"
    assert config.l2_tls_insecure is True
    assert config.l2_args()["tls_insecure"] is True


def test_cli_overrides_inherited_insecure_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DYN_L2_TLS_INSECURE", "1")
    config = parse_frontend_config(
        [*L2_ARGS, "--no-l2-tls-insecure", "--l2-tls-ca-path", "/ca.pem"]
    )
    assert config.l2_tls_insecure is False
    assert config.l2_args()["tls_insecure"] is False


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--l2-seed", "stargate:4433", "--l2-tls-insecure"], "needs --l2-pool-config"),
        (
            ["--l2-discovery-seed", "https://stargate", "--l2-tls-insecure"],
            "needs --l2-pool-config",
        ),
        (
            ["--l2-pool-config", "/pool.json", "--l2-tls-insecure"],
            "needs --l2-discovery-seed or --l2-seed",
        ),
    ],
)
def test_a_seed_and_pool_config_go_together(argv: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_frontend_config(argv)


def test_l2_trust_must_be_explicit() -> None:
    with pytest.raises(ValueError, match="--l2-tls-ca-path"):
        parse_frontend_config(L2_ARGS)
    with pytest.raises(ValueError, match="mutually exclusive"):
        parse_frontend_config(
            [*L2_ARGS, "--l2-tls-ca-path", "/ca.pem", "--l2-tls-insecure"]
        )


@pytest.mark.parametrize("mode", ["-i", "--kserve-grpc-server"])
@pytest.mark.parametrize("l2_args", [L2_ARGS, DISCOVERY_ARGS])
def test_l2_rejects_non_http_input(mode: str, l2_args: list[str]) -> None:
    with pytest.raises(ValueError, match="L2 pool proxy.*HTTP frontend"):
        parse_frontend_config([mode, *l2_args, "--l2-tls-insecure"])


# D-PXY-13: auxiliary flags alone do not turn L2 on (the Rust side ignores them with a
# warning).
def test_auxiliary_flags_alone_keep_l2_off() -> None:
    config = parse_frontend_config(
        ["--l2-token-file", "/token", "--l2-tls-ca-path", "/ca.pem"]
    )
    assert not config.l2_requested()


# Blank values count as unset, as the Rust entrypoint reads them.
def test_blank_l2_values_are_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DYN_L2_SEED", "   ")
    monkeypatch.setenv("DYN_L2_DISCOVERY_SEED", "")
    config = parse_frontend_config([])
    assert not config.l2_requested()
    with pytest.raises(ValueError, match="needs --l2-discovery-seed or --l2-seed"):
        parse_frontend_config(["--l2-pool-config", "/pool.json", "--l2-tls-insecure"])


# D-SG-12 (SRD SEL-06): the configured prefill capacity, positive and finite.
def test_l2_input_tps_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    config = parse_frontend_config(
        [*L2_ARGS, "--l2-tls-insecure", "--l2-input-tps-capacity", "12500.5"]
    )
    assert config.l2_args()["input_tps_capacity"] == 12500.5
    monkeypatch.setenv("DYN_L2_INPUT_TPS_CAPACITY", "8000")
    config = parse_frontend_config([*L2_ARGS, "--l2-tls-insecure"])
    assert config.l2_args()["input_tps_capacity"] == 8000.0
    for invalid in ["0", "-1", "nan", "inf"]:
        with pytest.raises(ValueError, match="--l2-input-tps-capacity"):
            parse_frontend_config(
                [*L2_ARGS, "--l2-tls-insecure", "--l2-input-tps-capacity", invalid]
            )


FEED_ARGS = [
    "--l2-feed-listen",
    "4434",
    "--l2-feed-cert-path",
    "/etc/dynamo/l2-feed/tls.crt",
    "--l2-feed-key-path",
    "/etc/dynamo/l2-feed/tls.key",
    "--l2-feed-relay-account",
    "team-a/pool-a-l2-relay",
]


# D-PXY-15 (SRD PXY-07, PRL-07): the accounting feed's flags reach Rust together.
def test_l2_feed_flags_become_binding_args(monkeypatch: pytest.MonkeyPatch) -> None:
    config = parse_frontend_config([*L2_ARGS, "--l2-tls-insecure", *FEED_ARGS])
    assert config.l2_args() == {
        **NO_L2,
        "seed": "stargate.us-east.l2.example:4433",
        "pool_config": "/etc/dynamo/l2/pool.json",
        "tls_insecure": True,
        "feed_listen": "4434",
        "feed_cert_path": "/etc/dynamo/l2-feed/tls.crt",
        "feed_key_path": "/etc/dynamo/l2-feed/tls.key",
        "feed_relay_account": "team-a/pool-a-l2-relay",
    }
    monkeypatch.setenv("DYN_L2_FEED_LISTEN", "[::]:4434")
    monkeypatch.setenv("DYN_L2_FEED_CERT_PATH", "/cert.pem")
    monkeypatch.setenv("DYN_L2_FEED_KEY_PATH", "/key.pem")
    monkeypatch.setenv("DYN_L2_FEED_RELAY_ACCOUNT", "team-a/relay")
    config = parse_frontend_config([*L2_ARGS, "--l2-tls-insecure"])
    assert config.l2_args()["feed_listen"] == "[::]:4434"
    assert config.l2_args()["feed_relay_account"] == "team-a/relay"


# D-SEC-02 (SRD SEC-L2-02, PSA-01): the production check reaches Rust from the flag or
# DYN_L2_PRODUCTION_CONFIG_CHECK. The check itself runs in Rust, so an insecure setting
# still parses here.
def test_l2_production_config_check_becomes_a_binding_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = parse_frontend_config(
        [*DISCOVERY_ARGS, "--l2-tls-ca-path", "/ca.pem", "--l2-production-config-check"]
    )
    assert config.l2_args()["production_config_check"] is True
    monkeypatch.setenv("DYN_L2_PRODUCTION_CONFIG_CHECK", "1")
    config = parse_frontend_config([*L2_ARGS, "--l2-tls-insecure"])
    assert config.l2_production_config_check is True
    assert config.l2_args()["production_config_check"] is True
    monkeypatch.setenv("DYN_L2_PRODUCTION_CONFIG_CHECK", "off")
    config = parse_frontend_config([*L2_ARGS, "--l2-tls-insecure"])
    assert config.l2_args()["production_config_check"] is False


# D-SEC-02 (SRD SEC-L2-02, PSA-01): a truthy variable cannot be cancelled by a flag (there
# is no negation, as with Stargate's and the relay's checks), and a malformed variable is an
# error naming it, never a silent "off".
def test_l2_production_config_check_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DYN_L2_PRODUCTION_CONFIG_CHECK", "true")
    with pytest.raises(SystemExit):
        parse_frontend_config(
            [*L2_ARGS, "--l2-tls-insecure", "--no-l2-production-config-check"]
        )
    for typo in ["enabled", "ture"]:
        monkeypatch.setenv("DYN_L2_PRODUCTION_CONFIG_CHECK", typo)
        with pytest.raises(
            argparse.ArgumentTypeError, match="DYN_L2_PRODUCTION_CONFIG_CHECK"
        ):
            parse_frontend_config([*L2_ARGS, "--l2-tls-insecure"])


# D-PXY-15 (SRD PXY-07): some of the feed flags without the others is a flag error.
def test_l2_feed_flags_go_together() -> None:
    with pytest.raises(ValueError, match="or none"):
        parse_frontend_config(
            [*L2_ARGS, "--l2-tls-insecure", "--l2-feed-listen", "4434"]
        )
