"""Тесты runtime-настроек групповых чатов huefy_bot."""

from __future__ import annotations

from pathlib import Path

import pytest

from huefy_bot.config import BotSettings
from huefy_bot.handlers import SETTINGS_INFO
from huefy_bot.settings import (
    SETTING_KEYS,
    ChatSettings,
    SettingsError,
    chat_settings,
    get_chat_settings,
    parse_setting_value,
    reset_chat_settings,
    resolve_setting_key,
    set_chat_setting,
    update_chat_setting,
    validate_chat_settings,
)


def make_settings(**overrides: object) -> BotSettings:
    values: dict[str, object] = {
        "bot_token": "123:abc",
        "group_reply_prob": 0.15,
        "group_cooldown_sec": 60,
        "group_min_text_len": 5,
        "group_max_text_len": 120,
        "group_min_word_len": 6,
    }
    values.update(overrides)
    return BotSettings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _clear_chat_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huefy_bot.settings as settings_module

    monkeypatch.setattr(settings_module, "state_path", tmp_path / "state.json")
    chat_settings.clear()


def test_chat_settings_from_bot_settings() -> None:
    defaults = make_settings(
        group_reply_prob=0.5,
        group_cooldown_sec=10,
        group_min_text_len=3,
        group_max_text_len=50,
        group_min_word_len=4,
    )

    settings = ChatSettings.from_bot_settings(defaults)

    assert settings == ChatSettings(
        group_reply_prob=0.5,
        group_cooldown_sec=10,
        group_min_text_len=3,
        group_max_text_len=50,
        group_min_word_len=4,
    )
    assert settings.as_dict() == {
        "group_reply_prob": 0.5,
        "group_cooldown_sec": 10,
        "group_min_text_len": 3,
        "group_max_text_len": 50,
        "group_min_word_len": 4,
    }


def test_get_chat_settings_returns_defaults_without_storing() -> None:
    defaults = make_settings()

    settings = get_chat_settings(-100, defaults)

    assert settings == ChatSettings.from_bot_settings(defaults)
    assert chat_settings == {}


def test_get_chat_settings_returns_stored_override() -> None:
    override = ChatSettings(group_cooldown_sec=5)
    chat_settings[-100] = override

    assert get_chat_settings(-100, make_settings()) is override


def test_set_chat_setting_updates_only_one_value() -> None:
    defaults = make_settings()

    updated = update_chat_setting(-100, "group_cooldown_sec", "30", defaults)

    assert updated == ChatSettings(
        group_reply_prob=0.15,
        group_cooldown_sec=30,
        group_min_text_len=5,
        group_max_text_len=120,
        group_min_word_len=6,
    )
    assert chat_settings[-100] is updated
    assert set_chat_setting is update_chat_setting


def test_set_chat_setting_is_per_chat() -> None:
    defaults = make_settings()

    update_chat_setting(-100, "group_cooldown_sec", "30", defaults)
    update_chat_setting(-200, "group_cooldown_sec", "70", defaults)

    assert chat_settings[-100].group_cooldown_sec == 30
    assert chat_settings[-200].group_cooldown_sec == 70


@pytest.mark.parametrize(
    ("key", "raw", "canonical", "expected"),
    [
        ("group_reply_prob", "0.25", "group_reply_prob", 0.25),
        ("reply_prob", "0.25", "group_reply_prob", 0.25),
        ("chance", "25", "group_reply_prob", 0.25),
        ("chance", "25%", "group_reply_prob", 0.25),
        ("group_reply_prob", "25%", "group_reply_prob", 0.25),
        ("group_cooldown_sec", "30", "group_cooldown_sec", 30),
        ("cooldown", "0", "group_cooldown_sec", 0),
        ("group_min_text_len", "1", "group_min_text_len", 1),
        ("group_max_text_len", "500", "group_max_text_len", 500),
        ("group_min_word_len", "2", "group_min_word_len", 2),
    ],
)
def test_parse_setting_value(
    key: str, raw: str, canonical: str, expected: float | int
) -> None:
    assert parse_setting_value(key, raw) == (canonical, expected)


@pytest.mark.parametrize(
    "key",
    ["group_reply_prob", "group_cooldown_sec", "group_min_text_len",
     "group_max_text_len", "group_min_word_len"],
)
def test_resolve_setting_key_accepts_canonical_keys(key: str) -> None:
    assert resolve_setting_key(key) == key


def test_resolve_setting_key_rejects_unknown_key() -> None:
    with pytest.raises(SettingsError, match="Неизвестная настройка"):
        resolve_setting_key("unknown")


@pytest.mark.parametrize(
    ("key", "raw", "fragment"),
    [
        ("group_reply_prob", "1.5", "от 0 до 1"),
        ("group_reply_prob", "-0.1", "от 0 до 1"),
        ("group_reply_prob", "nan", "от 0 до 1"),
        ("chance", "101", "от 0 до 100"),
        ("chance", "-1", "от 0 до 100"),
        ("group_cooldown_sec", "-1", "не меньше 0"),
        ("group_cooldown_sec", "abc", "целое число"),
        ("group_min_text_len", "1.5", "целое число"),
        ("group_max_text_len", "", "целое число"),
    ],
)
def test_parse_setting_value_rejects_invalid_values(
    key: str, raw: str, fragment: str
) -> None:
    with pytest.raises(SettingsError, match=fragment):
        parse_setting_value(key, raw)


def test_update_rejects_min_greater_than_max() -> None:
    defaults = make_settings()

    with pytest.raises(SettingsError, match="не может быть больше максимальной"):
        update_chat_setting(-100, "group_min_text_len", "121", defaults)

    assert chat_settings == {}


def test_update_rejects_max_less_than_min() -> None:
    defaults = make_settings()

    with pytest.raises(SettingsError, match="не может быть больше максимальной"):
        update_chat_setting(-100, "group_max_text_len", "4", defaults)

    assert chat_settings == {}


def test_update_keeps_previous_value_on_validation_error() -> None:
    defaults = make_settings()
    update_chat_setting(-100, "group_cooldown_sec", "30", defaults)

    with pytest.raises(SettingsError):
        update_chat_setting(-100, "group_min_text_len", "999", defaults)

    assert chat_settings[-100].group_cooldown_sec == 30
    assert chat_settings[-100].group_min_text_len == 5


def test_validate_chat_settings_accepts_equal_min_and_max() -> None:
    validate_chat_settings(
        ChatSettings(group_min_text_len=5, group_max_text_len=5)
    )


def test_reset_chat_settings_removes_override() -> None:
    update_chat_setting(-100, "group_cooldown_sec", "30", make_settings())
    assert chat_settings == {-100: chat_settings[-100]}

    reset_chat_settings(-100)

    assert chat_settings == {}
    assert get_chat_settings(-100, make_settings()).group_cooldown_sec == 60


def test_reset_chat_settings_without_override_is_harmless() -> None:
    reset_chat_settings(-100)

    assert chat_settings == {}


def test_setting_keys_are_stable() -> None:
    assert SETTING_KEYS == (
        "group_reply_prob",
        "group_cooldown_sec",
        "group_min_text_len",
        "group_max_text_len",
        "group_min_word_len",
    )


def test_setting_keys_match_dataclass_and_info() -> None:
    assert set(SETTING_KEYS) == set(SETTINGS_INFO) == set(ChatSettings.__dataclass_fields__)
