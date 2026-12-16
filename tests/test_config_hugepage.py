from __future__ import annotations

import pytest

from flexkv.common.config import (
    CacheConfig,
    ModelConfig,
    RankInfo,
    UserConfig,
    load_user_config_from_file,
    load_user_config_from_env,
    update_default_config_from_user_config,
)


def test_load_user_config_from_env_reads_hugepage_flags(monkeypatch) -> None:
    monkeypatch.setenv("FLEXKV_USE_HUGEPAGE_CPU_BUFFER", "1")
    monkeypatch.setenv("FLEXKV_USE_HUGEPAGE_TMP_BUFFER", "1")
    monkeypatch.setenv("FLEXKV_HUGEPAGE_SIZE_BYTES", str(1 << 30))
    monkeypatch.setenv("FLEXKV_MOONCAKE_MAX_MR_SIZE_BYTES", str(2 << 30))
    monkeypatch.setenv("FLEXKV_MOONCAKE_MR_SPLIT_POLICY", "block_boundary")

    user_config = load_user_config_from_env()

    assert user_config.use_hugepage_cpu_buffer is True
    assert user_config.use_hugepage_tmp_buffer is True
    assert user_config.hugepage_size_bytes == 1 << 30
    assert user_config.mooncake_max_mr_size_bytes == 2 << 30
    assert user_config.mooncake_mr_split_policy == "block_boundary"


def test_update_default_config_from_user_config_applies_hugepage_flags() -> None:
    model_config = ModelConfig(
        num_layers=1,
        num_kv_heads=1,
        head_size=128,
        kv_dim=2,
    )
    cache_config = CacheConfig()
    user_config = UserConfig(
        cpu_cache_gb=16,
        ssd_cache_gb=0,
        use_hugepage_cpu_buffer=True,
        use_hugepage_tmp_buffer=True,
        hugepage_size_bytes=1 << 30,
        mooncake_max_mr_size_bytes=2 << 30,
        mooncake_mr_split_policy="block_boundary",
    )

    update_default_config_from_user_config(RankInfo(model_config=model_config), cache_config, user_config)

    assert cache_config.use_hugepage_cpu_buffer is True
    assert cache_config.use_hugepage_tmp_buffer is True
    assert cache_config.hugepage_size_bytes == 1 << 30
    assert cache_config.mooncake_max_mr_size_bytes == 2 << 30
    assert cache_config.mooncake_mr_split_policy == "block_boundary"


def test_mooncake_max_mr_size_rejects_non_positive_values() -> None:
    import pytest

    with pytest.raises(ValueError, match="must be positive"):
        UserConfig(mooncake_max_mr_size_bytes=0)


def test_mooncake_mr_split_policy_defaults_to_strict() -> None:
    assert UserConfig().mooncake_mr_split_policy == "strict"
    assert CacheConfig().mooncake_mr_split_policy == "strict"


def test_mooncake_mr_split_policy_rejects_unknown_value() -> None:
    import pytest

    with pytest.raises(ValueError, match="mooncake_mr_split_policy"):
        UserConfig(mooncake_mr_split_policy="registration_aligned")


def test_load_user_config_from_yaml_reads_mooncake_max_mr_size(tmp_path) -> None:
    config_path = tmp_path / "flexkv.yaml"
    config_path.write_text(
        "cpu_cache_gb: 16\nmooncake_max_mr_size_bytes: 2147483648\nmooncake_mr_split_policy: block_boundary\n",
        encoding="utf-8",
    )

    user_config = load_user_config_from_file(str(config_path))

    assert user_config.mooncake_max_mr_size_bytes == 2 << 30
    assert user_config.mooncake_mr_split_policy == "block_boundary"


def test_decode_l3_hugepage_policy_is_independent(monkeypatch):
    from flexkv.transfer.host_buffer import DecodeL3HostPolicy

    use = "FLEXKV_DECODE_L3_USE_HUGEPAGE_HOST_BUFFER"
    require = "FLEXKV_DECODE_L3_REQUIRE_HUGEPAGE_HOST_BUFFER"
    monkeypatch.delenv(use, raising=False)
    monkeypatch.delenv(require, raising=False)
    monkeypatch.setenv("FLEXKV_USE_HUGEPAGE_CPU_BUFFER", "1")
    monkeypatch.setenv("FLEXKV_USE_HUGEPAGE_TMP_BUFFER", "1")
    monkeypatch.setenv("FLEXKV_HUGEPAGE_SIZE_BYTES", str(1 << 30))
    assert DecodeL3HostPolicy.from_env() == DecodeL3HostPolicy()
    monkeypatch.setenv(require, "1")
    with pytest.raises(ValueError, match="needs HugePage enabled"):
        DecodeL3HostPolicy.from_env()
    monkeypatch.setenv(use, "1")
    assert DecodeL3HostPolicy.from_env() == DecodeL3HostPolicy(1 << 30, True)
    monkeypatch.setenv("FLEXKV_HUGEPAGE_SIZE_BYTES", "2097153")
    with pytest.raises(ValueError, match="power of two"):
        DecodeL3HostPolicy.from_env()
