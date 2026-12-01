from __future__ import annotations

import pytest

from flexkv.common.config import UserConfig, load_user_config_from_env


def test_swa_multi_group_defaults_to_auto_enabled(monkeypatch) -> None:
    monkeypatch.delenv("FLEXKV_SWA_MULTI_GROUP", raising=False)

    config = load_user_config_from_env()

    assert config.swa_multi_group is None
    assert config.swa_multi_group is not False


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [("0", 0), ("1", 1), ("2", 2)],
)
def test_swa_multi_group_env_override(
    monkeypatch, raw_value: str, expected: int
) -> None:
    monkeypatch.setenv("FLEXKV_SWA_MULTI_GROUP", raw_value)

    config = load_user_config_from_env()

    assert type(config.swa_multi_group) is int
    assert config.swa_multi_group == expected


@pytest.mark.parametrize(("value", "expected"), [(False, 1), (True, 2)])
def test_swa_multi_group_preserves_legacy_boolean_modes(value: bool, expected: int) -> None:
    assert UserConfig(swa_multi_group=value).swa_multi_group == expected


@pytest.mark.parametrize("value", ["false", "0", -1, 3, 0.0])
def test_swa_multi_group_rejects_invalid_config_value(value) -> None:
    with pytest.raises(ValueError, match="swa_multi_group must be 0, 1 or 2"):
        UserConfig(swa_multi_group=value)
