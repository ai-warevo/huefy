"""Тесты персистентности состояния huefy_bot."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.types import Message

from huefy_bot.config import BotSettings
from huefy_bot.handlers import (
    cmd_settings,
    handle_text,
    muted_until,
)
from huefy_bot.settings import (
    ChatSettings,
    chat_settings,
    load_state,
    save_state,
    state_lock,
)


@pytest.fixture(autouse=True)
def _clean_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huefy_bot.handlers as handlers_module
    import huefy_bot.settings as settings_module

    monkeypatch.setattr(settings_module, "state_path", tmp_path / "state.json")
    chat_settings.clear()
    handlers_module.muted_until.clear()
    handlers_module.last_reply_at.clear()


def make_settings(**overrides: object) -> BotSettings:
    values: dict[str, object] = {
        "bot_token": "123:abc",
        "group_reply_prob": 1.0,
        "group_cooldown_sec": 60,
        "group_min_text_len": 5,
        "group_max_text_len": 120,
        "group_min_word_len": 6,
    }
    values.update(overrides)
    return BotSettings(_env_file=None, **values)  # type: ignore[arg-type]


def test_state_path_default() -> None:
    settings = BotSettings(_env_file=None, bot_token="123:abc")  # type: ignore[call-arg]
    assert settings.state_path == "outputs/state.json"


def test_save_then_load_restores_chat_settings_and_mute(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "state.json"
    now = time.time()
    override = ChatSettings(
        group_reply_prob=0.5,
        group_cooldown_sec=30,
        group_min_text_len=5,
        group_max_text_len=120,
        group_min_word_len=6,
    )
    chat_settings[-100] = override
    muted_until[-100] = now + 3600

    save_state(path)
    chat_settings.clear()
    muted_until.clear()
    load_state(path, make_settings())

    assert chat_settings == {-100: override}
    assert muted_until == {-100: pytest.approx(now + 3600)}


def test_load_drops_expired_mute_and_last_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huefy_bot.handlers as handlers_module

    path = tmp_path / "state.json"
    now = 1_000_000.0
    monkeypatch.setattr("time.time", lambda: now)
    chat_settings[-100] = ChatSettings(group_cooldown_sec=60)
    handlers_module.last_reply_at[-100] = now - 10
    handlers_module.last_reply_at[-200] = now - 1000
    muted_until[-100] = now - 1
    muted_until[-200] = now + 60
    save_state(path)

    chat_settings.clear()
    muted_until.clear()
    handlers_module.last_reply_at.clear()
    load_state(path)

    assert muted_until == {-200: now + 60}
    assert handlers_module.last_reply_at == {-100: now - 10}


def test_load_missing_file_uses_defaults(tmp_path: Path) -> None:
    chat_settings[-100] = ChatSettings()
    muted_until[-100] = time.time() + 60

    load_state(tmp_path / "missing.json")

    assert chat_settings == {}
    assert muted_until == {}


@pytest.mark.parametrize(
    "content",
    [
        "{broken json",
        "[]",
        json.dumps({"foo": "bar"}),
        json.dumps({"version": 999, "chat_settings": {}}),
        json.dumps({
            "version": 1,
            "chat_settings": {"-100": {"group_reply_prob": 2.0}},
        }),
    ],
)
def test_load_corrupted_or_foreign_file_falls_back_to_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str
) -> None:
    path = tmp_path / "state.json"
    path.write_text(content, encoding="utf-8")
    chat_settings[-100] = ChatSettings()
    muted_until[-100] = time.time() + 60

    with caplog.at_level("WARNING", logger="huefy_bot.settings"):
        load_state(path)

    assert chat_settings == {}
    assert muted_until == {}
    assert any("состояние" in record.message for record in caplog.records)


async def test_settings_commands_persist_and_reload(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    settings = make_settings(group_reply_prob=0.15)
    bot = MagicMock()
    bot.get_chat_member = AsyncMock(return_value=MagicMock(status="administrator"))

    message = MagicMock(spec=Message)
    message.text = "/settings group_reply_prob 0.5"
    message.chat = MagicMock(id=-100, type="group")
    message.from_user = MagicMock(id=1)
    message.answer = AsyncMock()

    await cmd_settings(message, settings, bot)
    chat_settings.clear()
    load_state(path, settings)
    assert chat_settings[-100].group_reply_prob == 0.5

    message.text = "/settings reset"
    await cmd_settings(message, settings, bot)
    assert chat_settings == {}
    chat_settings[-999] = ChatSettings()
    load_state(path, settings)
    assert chat_settings == {}


async def test_mute_persists_with_absolute_wall_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huefy_bot.handlers as handlers_module

    now = 2_000_000.0
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: now)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    handlers_module.muted_until.clear()
    chat_settings.clear()

    message = MagicMock(spec=Message)
    message.text = "/mute 1440"
    message.chat = MagicMock(id=-100, type="group")
    message.from_user = MagicMock(id=1)
    message.answer = AsyncMock()
    bot = MagicMock()
    bot.get_chat_member = AsyncMock(return_value=MagicMock(status="administrator"))

    await handlers_module.cmd_mute(message, bot)
    assert muted_until[-100] == now + 1440 * 60

    muted_until.clear()
    load_state()
    assert muted_until[-100] == now + 1440 * 60


async def test_mute_survives_restart_for_regular_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 3_000_000.0
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: now)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    chat_settings[-100] = ChatSettings(group_reply_prob=1.0, group_cooldown_sec=0)
    muted_until[-100] = now + 3600
    save_state()
    muted_until.clear()
    load_state()

    message = MagicMock(spec=Message)
    message.text = "молоко"
    message.chat = MagicMock(id=-100, type="group")
    message.answer = AsyncMock()
    llm = MagicMock()
    llm.chat = AsyncMock(return_value="хуёлоко")

    await handle_text(message, llm, make_settings(group_cooldown_sec=0), MagicMock())
    llm.chat.assert_not_awaited()


def test_load_uses_private_cooldown_for_positive_chat_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huefy_bot.handlers as handlers_module

    path = tmp_path / "state.json"
    now = 4_000_000.0
    monkeypatch.setattr("time.time", lambda: now)
    settings = make_settings(group_cooldown_sec=10, private_cooldown_sec=300)
    handlers_module.last_reply_at[123] = now - 100
    handlers_module.last_reply_at[-100] = now - 100
    save_state(path)

    handlers_module.last_reply_at.clear()
    load_state(path, settings)

    assert handlers_module.last_reply_at == {123: now - 100}
    assert -100 not in handlers_module.last_reply_at


def test_load_rewrites_file_after_pruning_expired_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.json"
    now = 5_000_000.0
    monkeypatch.setattr("time.time", lambda: now)
    muted_until[-100] = now - 1
    save_state(path)
    muted_until.clear()

    load_state(path, make_settings())

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["muted_until"] == {}


async def test_unmute_persists_after_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huefy_bot.handlers as handlers_module

    now = 6_000_000.0
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: now)
    message = MagicMock(spec=Message)
    message.text = "/unmute"
    message.chat = MagicMock(id=-100, type="group")
    message.from_user = MagicMock(id=1)
    message.answer = AsyncMock()
    bot = MagicMock()
    bot.get_chat_member = AsyncMock(return_value=MagicMock(status="administrator"))
    muted_until[-100] = now + 3600
    save_state()

    await handlers_module.cmd_unmute(message, bot)
    muted_until.clear()
    load_state()

    assert muted_until == {}


async def test_handle_text_persists_and_restores_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huefy_bot.handlers as handlers_module

    now = [7_000_000.0]
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: now[0])
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(group_reply_prob=1.0, group_cooldown_sec=60)
    llm = MagicMock()
    llm.chat = AsyncMock(return_value="хуёлоко")
    message = MagicMock(spec=Message)
    message.text = "молоко"
    message.message_id = 1
    message.chat = MagicMock(id=-100, type="group")
    message.answer = AsyncMock()
    message.reply = AsyncMock()

    await handle_text(message, llm, settings)
    assert handlers_module.last_reply_at[-100] == now[0]

    handlers_module.last_reply_at.clear()
    load_state(defaults=settings)
    assert handlers_module.last_reply_at[-100] == now[0]

    now[0] = 7_000_030.0
    blocked = MagicMock(spec=Message)
    blocked.text = "молоко"
    blocked.chat = MagicMock(id=-100, type="group")
    blocked.answer = AsyncMock()
    blocked.reply = AsyncMock()
    await handle_text(blocked, llm, settings)
    assert llm.chat.await_count == 1


def test_load_overflows_from_huge_numbers_fall_back_to_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    huge = 10**400
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps({
            "version": 1,
            "chat_settings": {},
            "muted_until": {"-100": huge},
            "last_reply_at": {},
        }),
        encoding="utf-8",
    )
    chat_settings[-100] = ChatSettings()
    muted_until[-100] = time.time() + 60

    with caplog.at_level("WARNING", logger="huefy_bot.settings"):
        load_state(path)

    assert chat_settings == {}
    assert muted_until == {}
    assert any("Не удалось разобрать" in record.message for record in caplog.records)


def test_load_huge_probability_falls_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps({
            "version": 1,
            "chat_settings": {
                "-100": {
                    "group_reply_prob": 10**400,
                    "group_cooldown_sec": 60,
                    "group_min_text_len": 5,
                    "group_max_text_len": 120,
                    "group_min_word_len": 6,
                }
            },
            "muted_until": {},
            "last_reply_at": {},
        }),
        encoding="utf-8",
    )

    load_state(path)

    assert chat_settings == {}


def test_load_deeply_nested_json_falls_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("[" * 10000 + "]" * 10000, encoding="utf-8")

    load_state(path)

    assert chat_settings == {}
    assert muted_until == {}


def test_load_rewrites_corrupted_file_with_defaults(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("{broken", encoding="utf-8")

    load_state(path)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == {
        "version": 1,
        "chat_settings": {},
        "muted_until": {},
        "last_reply_at": {},
    }


def test_concurrent_saves_do_not_corrupt_or_lose_file(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    errors: list[BaseException] = []

    def worker(chat_id: int) -> None:
        try:
            for _ in range(20):
                with state_lock:
                    chat_settings[chat_id] = ChatSettings(group_reply_prob=1.0)
                save_state(path)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(-100 - i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["chat_settings"]) == 8
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []
