from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch

from flexkv.common.config import (
    CacheConfig,
    GLOBAL_CONFIG_FROM_ENV,
    ModelConfig,
    SWAPoolConfig,
)
from flexkv.integration.sglang.comm import FlexKVComm
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.kvmanager import KVManager
from flexkv.server.client import KVDPClient
from flexkv.server.request import IsReadyRequest, RegisterDPClientRequest
from flexkv.server.server import KVServer


@pytest.mark.parametrize(
    "pool", [None, NS(kv_buffer=[torch.zeros(1, 256, dtype=torch.uint8)])]
)
@pytest.mark.parametrize("swa_config", [None, SWAPoolConfig(enabled=True)])
def test_disabled_swa_registration_has_no_handles_or_sidecars(pool, swa_config):
    connector = object.__new__(FlexKVConnector)
    connector._swa_kv_pool = pool
    connector.cache_config = NS(swa=swa_config, enable_swa_transfer=False)
    assert connector._build_dsv4_swa_registration() == (None, None, None, None, None)


@pytest.mark.parametrize(
    "lengths,expected", [((256, 256), (256, 512, 512)), ((128, 256), (0, None, 0))]
)
def test_cp_prefix_and_repair_vote_is_one_collective(lengths, expected):
    connector = object.__new__(FlexKVConnector)
    sync = connector._sync_ctx = NS(
        needs_sync=True, all_reduce_minmax_values=MagicMock()
    )
    sync.all_reduce_minmax_values.return_value = (
        [min(lengths), 512, 512],
        [max(lengths), 512, 1024],
    )
    assert (
        connector.agree_device_prefix_match(lengths[0], 512, 1024, rid="image-req")
        == expected
    )
    sync.all_reduce_minmax_values.assert_called_once_with((lengths[0], 512, 1024))


def test_minmax_vector_keeps_cp_and_pp_shapes():
    comm = object.__new__(FlexKVComm)
    comm.attn_tp_size = 1
    comm.attn_cp_size = 2
    comm.attn_cp_cpu_group = "cp"
    comm.pp_size = 1

    def reduce(tensor, **kwargs):
        assert tensor.shape == (2, 3)
        torch.minimum(
            tensor, torch.tensor([[128, 512, 256], [-256, -512, -1024]]), out=tensor
        )

    with patch(
        "flexkv.integration.sglang.comm.dist.all_reduce", side_effect=reduce
    ) as collective:
        assert comm.all_reduce_minmax_values((256, 512, 512)) == (
            [128, 512, 256],
            [256, 512, 1024],
        )
    collective.assert_called_once()


def test_dp_registration_declares_full_only_mode():
    client = object.__new__(KVDPClient)
    client.dp_client_id = 0
    client.swa_enabled = False
    client.send_to_server = MagicMock()
    client.register_to_server(ModelConfig(), "ipc:///tmp/test-client")
    assert client.send_to_server.send_pyobj.call_args.args[0].swa_enabled is False


@pytest.mark.parametrize(
    "server_swa,client_swa",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_external_server_rejects_swa_capability_mismatch(server_swa, client_swa):
    server = object.__new__(KVServer)
    server.context = object()
    server._verify_model_config = MagicMock()
    server.client_manager = MagicMock()
    server.kv_task_engine = NS(
        cache_config=NS(swa=SWAPoolConfig(enabled=True) if server_swa else None),
        is_ready=MagicMock(return_value=True),
    )
    req = RegisterDPClientRequest(
        0, ModelConfig(), "ipc:///tmp/test-client", swa_enabled=client_swa
    )
    server._handle_register_dp_client_request(req)
    server._handle_is_ready_request(IsReadyRequest(0))
    response = server.client_manager.get_zmq.return_value.send_pyobj.call_args.args[0]
    assert response.is_ready == (server_swa == client_swa)
    assert bool(response.error_msg) == (server_swa != client_swa)
    if server_swa != client_swa:
        assert "SWA capability mismatch" in response.error_msg
        server.kv_task_engine.is_ready.assert_not_called()


def test_embedded_server_client_receives_no_swa_config(monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_client_mode", True)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_launch_mode", "embedded")
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_mps", False)
    config = CacheConfig()
    config.swa = None
    config.enable_swa_transfer = False
    with patch("flexkv.kvmanager.KVServer.create_server") as create_server, patch(
        "flexkv.kvmanager.KVDPClient"
    ) as client:
        manager = KVManager(ModelConfig(), config, dp_client_id=0)
    assert manager.kv_task_engine is None
    assert create_server.call_args.kwargs["cache_config"].swa is None
    assert client.call_args.kwargs["swa_enabled"] is False


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("full_only_source", ["encoder", "mode0"])
def test_encoder_flag_removes_swa_before_server_client_config_creation(
    cp_size, full_only_source
):
    from flexkv.integration.config import FlexKVConfig

    config = FlexKVConfig()
    config.cache_config.swa = SWAPoolConfig(enabled=True)
    config.cache_config.enable_swa_transfer = True
    if full_only_source == "mode0":
        config.user_config.swa_multi_group = 0
    args = NS(
        tp_size=cp_size,
        pp_size=1,
        dp_size=1,
        dcp_size=1,
        attn_cp_size=cp_size,
        nnodes=1,
        node_rank=0,
        kv_cache_dtype="auto",
        enable_encoder_swa_bounded_replay=full_only_source == "encoder",
    )
    model = NS(
        num_hidden_layers=28,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        num_attention_heads=8,
        is_deepseek_v4_arch=True,
        dtype=torch.bfloat16,
    )
    with patch.object(
        config, "resolve_sglang_dp", return_value=(1, False)
    ), patch.object(config, "get_sglang_node_local_dp_size", return_value=None), patch(
        "flexkv.integration.config.torch.cuda.current_device", return_value=0
    ), patch(
        "flexkv.integration.config.update_default_config_from_user_config"
    ):
        rank = config.post_init_from_sglang_config(model, args, page_size=256)
    assert config.cache_config.swa is None
    assert config.cache_config.enable_swa_transfer is False
    assert config.model_config.cp_size == cp_size
    assert config.model_config.tp_size == 1
    assert rank.cp_rank == 0


@pytest.mark.parametrize(
    "mode,expected", [(None, None), (0, 0), (1, 1), (2, 2), (False, 1), (True, 2)]
)
def test_swa_modes_and_legacy_boolean_compatibility(mode, expected):
    from flexkv.common.config import UserConfig

    assert UserConfig(swa_multi_group=mode).swa_multi_group == expected


@pytest.mark.parametrize("mode", [-1, 3, "0", 0.0])
def test_invalid_swa_modes_are_rejected(mode):
    from flexkv.common.config import UserConfig

    with pytest.raises(ValueError, match="0, 1 or 2"):
        UserConfig(swa_multi_group=mode)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_swa_environment_keeps_integer_mode(monkeypatch, mode):
    from flexkv.common.config import load_user_config_from_env

    monkeypatch.setenv("FLEXKV_SWA_MULTI_GROUP", str(mode))
    assert load_user_config_from_env().swa_multi_group == mode
