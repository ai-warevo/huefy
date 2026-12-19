"""Тесты хендлеров huefy_bot и фильтра текстовых сообщений."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import Bot
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Chat, Message, ReplyParameters, User

from huefy_bot.config import BotSettings
from huefy_bot.handlers import (
    HELP_TEXT,
    MUTE_PRIVATE_TEXT,
    MUTE_SET_TEXT,
    MUTE_USAGE_TEXT,
    NO_RIGHTS_TEXT,
    SETTINGS_INFO,
    SETTINGS_PRIVATE_TEXT,
    SETTINGS_RESET_TEXT,
    SETTINGS_SET_TEXT,
    SETTINGS_USAGE_TEXT,
    START_TEXT,
    TELEGRAM_MAX_TEXT,
    UNMUTE_PRIVATE_TEXT,
    UNMUTE_TEXT,
    chat_settings,
    cmd_help,
    cmd_mute,
    cmd_settings,
    cmd_start,
    cmd_unmute,
    handle_text,
    muted_until,
    router,
)
from huefy_bot.llm_client import LLMClient, LLMError
from huefy_bot.settings import SETTING_KEYS, ChatSettings


def make_message(text: str) -> MagicMock:
    message = MagicMock(spec=Message)
    message.text = text
    message.answer = AsyncMock()
    return message


def make_llm(answer: str) -> MagicMock:
    llm = MagicMock(spec=LLMClient)
    llm.chat = AsyncMock(return_value=answer)
    return llm


def quote_reply(quote: str, message_id: int = 1) -> ReplyParameters:
    return ReplyParameters(message_id=message_id, quote=quote)


def make_real_message(text: str, chat_type: str) -> Message:
    return Message(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=-100, type=chat_type),  # type: ignore[arg-type]
        text=text,
    )


def text_handler() -> object:
    return next(h for h in router.message.handlers if h.callback is handle_text)


async def test_start_and_help_answer() -> None:
    start_message = make_message("/start")
    help_message = make_message("/help")

    await cmd_start(start_message)
    await cmd_help(help_message)

    start_message.answer.assert_awaited_once_with(START_TEXT)
    help_message.answer.assert_awaited_once_with(HELP_TEXT)


async def test_handle_text_returns_llm_answer() -> None:
    message = make_message("вкусная горячая пицца")
    llm = make_llm("хуицца")

    await handle_text(message, llm)

    llm.chat.assert_awaited_once_with("вкусная горячая пицца")
    message.answer.assert_awaited_once_with("хуицца")


async def test_handle_text_falls_back_to_local_huefy() -> None:
    message = make_message("вкусная горячая пицца")
    llm = MagicMock(spec=LLMClient)
    llm.chat = AsyncMock(side_effect=LLMError("down"))

    await handle_text(message, llm)

    message.answer.assert_awaited_once_with("хуюсная")


async def test_handle_text_ignores_empty_text() -> None:
    message = make_message("   ")
    llm = make_llm("хуицца")

    await handle_text(message, llm)

    llm.chat.assert_not_awaited()
    message.answer.assert_not_awaited()


async def test_text_filter_accepts_text_in_all_supported_chats() -> None:
    handler = text_handler()
    for chat_type in ("private", "group", "supergroup"):
        message = make_real_message("пицца", chat_type)
        results = [await filter_object.call(message) for filter_object in handler.filters]  # type: ignore[attr-defined]
        assert results == [True, True]


async def test_text_filter_rejects_commands() -> None:
    handler = text_handler()
    message = make_real_message("/start", "group")

    first_filter = handler.filters[0]  # type: ignore[attr-defined]
    assert await first_filter.call(message) is False


@pytest.fixture(autouse=True)
def _clear_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huefy_bot.handlers as handlers_module
    import huefy_bot.settings as settings_module

    monkeypatch.setattr(settings_module, "state_path", tmp_path / "state.json")
    handlers_module.last_reply_at.clear()
    handlers_module.chat_settings.clear()
    handlers_module.muted_until.clear()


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


def make_group_message(
    text: str,
    chat_type: str = "group",
    chat_id: int = -100,
    reply_to_user_id: int | None = None,
    message_id: int = 1,
) -> MagicMock:
    message = MagicMock(spec=Message)
    message.message_id = message_id
    message.text = text
    message.answer = AsyncMock()
    message.reply = AsyncMock()
    message.chat = MagicMock()
    message.chat.type = chat_type
    message.chat.id = chat_id
    message.from_user = MagicMock()
    message.from_user.id = 100
    if reply_to_user_id is None:
        message.reply_to_message = None
    else:
        message.reply_to_message = MagicMock()
        message.reply_to_message.from_user = MagicMock()
        message.reply_to_message.from_user.id = reply_to_user_id
    return message


def make_bot(bot_id: int = 42, username: str = "huefy_bot") -> MagicMock:
    bot = MagicMock(spec=Bot)
    bot.id = bot_id
    me = MagicMock()
    me.username = username
    bot.me = AsyncMock(return_value=me)
    return bot


def make_real_bot(bot_id: int = 42, username: str = "huefy_bot") -> Bot:
    bot = Bot(token="42:TEST_TOKEN")
    bot._me = User(id=bot_id, is_bot=True, first_name="Huefy", username=username)
    return bot


def make_rights_bot(
    status: str | None = "administrator",
    error: TelegramAPIError | None = None,
) -> MagicMock:
    bot = MagicMock(spec=Bot)
    if error is not None:
        bot.get_chat_member = AsyncMock(side_effect=error)
    else:
        member = MagicMock()
        member.status = status
        bot.get_chat_member = AsyncMock(return_value=member)
    return bot


async def test_private_chat_answers_ignoring_group_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.99)
    message = make_group_message("ок", chat_type="private")
    llm = make_llm("хуёк")
    settings = make_settings(
        group_reply_prob=0.0,
        group_min_text_len=50,
        group_max_text_len=60,
    )

    await handle_text(message, llm, settings, make_bot())

    llm.chat.assert_awaited_once_with("ок")
    message.answer.assert_awaited_once_with("хуёк")


async def test_private_cooldown_limits_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    settings = make_settings(private_cooldown_sec=60)
    bot = make_bot()
    llm = make_llm("хуёлоко")

    for _ in range(10):
        await handle_text(
            make_group_message("молоко", chat_type="private"), llm, settings, bot
        )

    assert llm.chat.await_count == 1


async def test_private_zero_cooldown_allows_repeated_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    settings = make_settings()
    bot = make_bot()
    llm = make_llm("хуёлоко")

    for _ in range(10):
        await handle_text(
            make_group_message("молоко", chat_type="private"), llm, settings, bot
        )

    assert llm.chat.await_count == 10


async def test_handle_text_sends_typing_action() -> None:
    message = make_group_message("молоко", chat_type="private")
    llm = make_llm("хуёлоко")
    bot = make_bot()

    await handle_text(message, llm, make_settings(), bot)

    bot.send_chat_action.assert_awaited_once_with(
        message.chat.id, ChatAction.TYPING
    )


async def test_group_reply_to_bot_answers_directly_even_with_zero_probability() -> None:
    message = make_group_message("какая-то ерунда", reply_to_user_id=42)
    llm = make_llm("хуёрунда")
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=10_000)

    await handle_text(message, llm, settings, make_bot(bot_id=42))

    llm.chat.assert_awaited_once_with("какая-то ерунда")
    message.answer.assert_awaited_once_with(
        "хуёрунда", reply_parameters=quote_reply("ерунда")
    )


async def test_group_mention_answers_directly_and_strips_mention() -> None:
    message = make_group_message("@huefy_bot молоко")
    llm = make_llm("хуёлоко")
    settings = make_settings(group_reply_prob=0.0, group_min_text_len=100)

    await handle_text(message, llm, settings, make_bot(username="huefy_bot"))

    llm.chat.assert_awaited_once_with("молоко")
    message.answer.assert_awaited_once_with(
        "хуёлоко", reply_parameters=quote_reply("молоко")
    )


async def test_group_mention_works_with_real_aiogram_bot() -> None:
    message = make_group_message("@huefy_bot молоко")
    llm = make_llm("хуёлоко")
    settings = make_settings(group_reply_prob=0.0, group_min_text_len=100)

    await handle_text(message, llm, settings, make_real_bot(username="huefy_bot"))

    llm.chat.assert_awaited_once_with("молоко")
    message.answer.assert_awaited_once_with(
        "хуёлоко", reply_parameters=quote_reply("молоко")
    )


async def test_group_reply_works_with_real_aiogram_bot() -> None:
    message = make_group_message("молоко", reply_to_user_id=42)
    llm = make_llm("хуёлоко")
    settings = make_settings(group_reply_prob=0.0, group_min_text_len=100)

    await handle_text(message, llm, settings, make_real_bot(bot_id=42))

    llm.chat.assert_awaited_once_with("молоко")


async def test_group_quote_reply_uses_message_id_and_source_casing() -> None:
    message = make_group_message("Молоко вкусное", reply_to_user_id=42, message_id=77)
    llm = make_llm("хуёлоко")
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=10_000)

    await handle_text(message, llm, settings, make_bot(bot_id=42))

    message.reply.assert_not_awaited()
    message.answer.assert_awaited_once_with(
        "хуёлоко", reply_parameters=quote_reply("Молоко", message_id=77)
    )


async def test_group_quote_reply_prefers_exact_transformation_match() -> None:
    # Хвост «т» есть и у «ест», но huefy(«ест») = «хуест», а huefy(«кот») = «хуёт».
    message = make_group_message("ест кот", reply_to_user_id=42)
    llm = make_llm("хуёт")
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=10_000)

    await handle_text(message, llm, settings, make_bot(bot_id=42))

    message.answer.assert_awaited_once_with(
        "хуёт", reply_parameters=quote_reply("кот")
    )


async def test_group_quote_reply_from_local_fallback() -> None:
    message = make_group_message("вкусная горячая пицца", reply_to_user_id=42)
    llm = MagicMock(spec=LLMClient)
    llm.chat = AsyncMock(side_effect=LLMError("down"))
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=10_000)

    await handle_text(message, llm, settings, make_bot(bot_id=42))

    message.answer.assert_awaited_once_with(
        "хуюсная", reply_parameters=quote_reply("вкусная")
    )


async def test_local_fallback_uses_longest_word_not_last() -> None:
    # Последнее слово «очень» — наречие, не «сочное»; самое длинное — «вкусная».
    message = make_group_message("вкусная горячая пицца очень", reply_to_user_id=42)
    llm = MagicMock(spec=LLMClient)
    llm.chat = AsyncMock(side_effect=LLMError("down"))
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=10_000)

    await handle_text(message, llm, settings, make_bot(bot_id=42))

    message.answer.assert_awaited_once_with(
        "хуюсная", reply_parameters=quote_reply("вкусная")
    )
    # Убеждаемся, что хвостовое «очень» не превратилось в «хуёчень».
    sent = message.answer.await_args.args[0]
    assert sent != "хуёчень"


async def test_handle_text_truncates_long_answer() -> None:
    long_answer = "а" * 5000
    message = make_group_message("молоко", chat_type="private")
    llm = make_llm(long_answer)
    settings = make_settings()

    await handle_text(message, llm, settings, make_bot())

    sent = message.answer.await_args.args[0]
    assert len(sent) == TELEGRAM_MAX_TEXT
    assert sent == long_answer[:TELEGRAM_MAX_TEXT]


async def test_group_quote_matches_only_sent_truncated_text() -> None:
    # Совпадающее слово «хуицца» находится за пределами лимита и не отправится,
    # поэтому цитату подобрать нельзя — откатываемся к обычному reply.
    long_answer = "a" * 5000 + " хуицца"
    message = make_group_message("вкусная горячая пицца", reply_to_user_id=42)
    llm = make_llm(long_answer)
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=10_000)

    await handle_text(message, llm, settings, make_bot(bot_id=42))

    message.answer.assert_not_awaited()
    message.reply.assert_awaited_once_with(long_answer[:TELEGRAM_MAX_TEXT])


async def test_send_error_is_logged_not_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    message = make_group_message("молоко", chat_type="private")
    message.answer = AsyncMock(side_effect=OSError("network down"))
    llm = make_llm("хуёлоко")
    settings = make_settings()

    with caplog.at_level("ERROR", logger="huefy_bot.handlers"):
        await handle_text(message, llm, settings, make_bot())

    assert any("Не удалось отправить ответ" in record.message for record in caplog.records)


async def test_group_falls_back_to_plain_reply_without_substring_match() -> None:
    message = make_group_message("привет мир", reply_to_user_id=42)
    llm = make_llm("хуицца")
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=10_000)

    await handle_text(message, llm, settings, make_bot(bot_id=42))

    message.answer.assert_not_awaited()
    message.reply.assert_awaited_once_with("хуицца")


async def test_private_chat_never_quotes_and_never_replies() -> None:
    message = make_group_message("вкусная горячая пицца", chat_type="private")
    llm = make_llm("хуицца")
    settings = make_settings(group_reply_prob=0.0)

    await handle_text(message, llm, settings, make_bot())

    message.reply.assert_not_awaited()
    message.answer.assert_awaited_once_with("хуицца")


async def test_group_mention_is_case_insensitive() -> None:
    message = make_group_message("@Huefy_Bot молоко")
    llm = make_llm("хуёлоко")
    settings = make_settings(group_reply_prob=0.0)

    await handle_text(message, llm, settings, make_bot(username="huefy_bot"))

    llm.chat.assert_awaited_once_with("молоко")


@pytest.mark.parametrize(
    "text",
    [
        "ок",
        "молоко " + "очень длинное сообщение " * 10,
        "смотри https://example.com/молоко",
        "зайди http://example.com/молоко",
        "канал t.me/huefy/молоко",
        "12345",
        "Владимир",
    ],
)
async def test_group_filters_skip_message_before_llm(text: str) -> None:
    message = make_group_message(text)
    llm = make_llm("ответ")
    settings = make_settings()

    await handle_text(message, llm, settings, make_bot())

    llm.chat.assert_not_awaited()
    message.answer.assert_not_awaited()


async def test_group_cooldown_blocks_repeated_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: now[0])
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(group_cooldown_sec=60)
    bot = make_bot()
    llm = make_llm("хуёлоко")

    first = make_group_message("молоко")
    await handle_text(first, llm, settings, bot)
    llm.chat.assert_awaited_once_with("молоко")

    now[0] = 130.0
    blocked = make_group_message("молоко")
    await handle_text(blocked, llm, settings, bot)
    assert llm.chat.await_count == 1
    blocked.answer.assert_not_awaited()

    now[0] = 161.0
    second = make_group_message("молоко")
    await handle_text(second, llm, settings, bot)
    assert llm.chat.await_count == 2
    second.answer.assert_awaited_once_with(
        "хуёлоко", reply_parameters=quote_reply("молоко")
    )


async def test_group_cooldown_is_per_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: now[0])
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(group_cooldown_sec=60)
    bot = make_bot()
    llm = make_llm("хуёлоко")

    await handle_text(make_group_message("молоко", chat_id=-100), llm, settings, bot)
    await handle_text(make_group_message("молоко", chat_id=-200), llm, settings, bot)

    assert llm.chat.await_count == 2


async def test_group_probability_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    import huefy_bot.handlers as handlers_module

    rollout = [0.5]
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: rollout[0])
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    settings = make_settings(group_reply_prob=0.2, group_cooldown_sec=0)
    bot = make_bot()
    llm = make_llm("хуёлоко")

    skipped = make_group_message("молоко")
    await handle_text(skipped, llm, settings, bot)
    llm.chat.assert_not_awaited()
    assert handlers_module.last_reply_at == {}

    rollout[0] = 0.1
    accepted = make_group_message("молоко")
    await handle_text(accepted, llm, settings, bot)
    llm.chat.assert_awaited_once_with("молоко")
    assert handlers_module.last_reply_at[-100] == 100.0


async def test_group_direct_mention_bypasses_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(group_cooldown_sec=10_000)
    bot = make_bot(username="huefy_bot")
    llm = make_llm("хуёлоко")

    await handle_text(make_group_message("молоко"), llm, settings, bot)
    await handle_text(make_group_message("@huefy_bot молоко"), llm, settings, bot)

    assert llm.chat.await_count == 2


def make_settings_message(
    text: str, chat_type: str = "group", chat_id: int = -100
) -> MagicMock:
    return make_group_message(text, chat_type=chat_type, chat_id=chat_id)


async def test_settings_shows_all_defaults_in_group() -> None:
    message = make_settings_message("/settings")
    settings = make_settings(group_reply_prob=0.15)

    await cmd_settings(message, settings, make_rights_bot())

    answer = message.answer.await_args.args[0]
    for key in SETTING_KEYS:
        assert f"{key} = " in answer
    assert "group_reply_prob = 0.15 (15%) — по умолчанию" in answer
    assert "изменено" not in answer
    assert "Вероятность того, что бот сам ответит" in answer
    assert "Изменить: /settings <ключ> <значение>" in answer
    assert chat_settings == {}


async def test_settings_shows_chat_override() -> None:
    chat_settings[-100] = ChatSettings(
        group_reply_prob=0.25,
        group_cooldown_sec=15,
        group_min_text_len=5,
        group_max_text_len=120,
        group_min_word_len=6,
    )
    message = make_settings_message("/settings")

    await cmd_settings(message, make_settings(group_reply_prob=0.15), make_rights_bot())

    answer = message.answer.await_args.args[0]
    assert "group_reply_prob = 0.25 (25%) — изменено, по умолчанию 0.15 (15%)" in answer
    assert "group_cooldown_sec = 15 — изменено, по умолчанию 60" in answer
    assert "group_min_text_len = 5 — по умолчанию" in answer


async def test_settings_updates_exactly_one_key() -> None:
    message = make_settings_message("/settings group_cooldown_sec 30")

    await cmd_settings(message, make_settings(), make_rights_bot())

    assert chat_settings[-100] == ChatSettings(
        group_reply_prob=1.0,
        group_cooldown_sec=30,
        group_min_text_len=5,
        group_max_text_len=120,
        group_min_word_len=6,
    )
    message.answer.assert_awaited_once_with(
        SETTINGS_SET_TEXT.format(key="group_cooldown_sec", value="30")
    )


@pytest.mark.parametrize(
    ("command", "attribute", "expected"),
    [
        ("/settings group_reply_prob 0.25", "group_reply_prob", 0.25),
        ("/settings chance 25", "group_reply_prob", 0.25),
        ("/settings group_reply_prob 25%", "group_reply_prob", 0.25),
        ("/settings group_cooldown_sec 0", "group_cooldown_sec", 0),
        ("/settings group_min_text_len 1", "group_min_text_len", 1),
        ("/settings group_max_text_len 500", "group_max_text_len", 500),
        ("/settings group_min_word_len 2", "group_min_word_len", 2),
    ],
)
async def test_settings_accepts_valid_values(
    command: str, attribute: str, expected: float | int
) -> None:
    message = make_settings_message(command)

    await cmd_settings(message, make_settings(), make_rights_bot())

    stored = chat_settings[-100]
    assert getattr(stored, attribute) == expected
    message.answer.assert_awaited_once()


@pytest.mark.parametrize(
    ("command", "fragment"),
    [
        ("/settings group_reply_prob 1.5", "от 0 до 1"),
        ("/settings group_reply_prob -0.1", "от 0 до 1"),
        ("/settings chance 101", "от 0 до 100"),
        ("/settings chance -1", "от 0 до 100"),
        ("/settings group_cooldown_sec -1", "не меньше 0"),
        ("/settings group_min_text_len abc", "целое число"),
        ("/settings group_max_text_len 1.5", "целое число"),
    ],
)
async def test_settings_rejects_invalid_values(command: str, fragment: str) -> None:
    message = make_settings_message(command)

    await cmd_settings(message, make_settings(), make_rights_bot())

    answer = message.answer.await_args.args[0]
    assert fragment in answer
    assert chat_settings == {}


async def test_settings_rejects_unknown_key() -> None:
    message = make_settings_message("/settings unknown_key 1")

    await cmd_settings(message, make_settings(), make_rights_bot())

    answer = message.answer.await_args.args[0]
    assert "Неизвестная настройка" in answer
    assert chat_settings == {}


async def test_settings_validates_min_not_greater_than_max() -> None:
    message = make_settings_message("/settings group_min_text_len 200")

    await cmd_settings(message, make_settings(group_max_text_len=120), make_rights_bot())

    answer = message.answer.await_args.args[0]
    assert "не может быть больше максимальной" in answer
    assert chat_settings == {}


async def test_settings_validates_max_not_less_than_min() -> None:
    message = make_settings_message("/settings group_max_text_len 2")

    await cmd_settings(message, make_settings(group_min_text_len=5), make_rights_bot())

    answer = message.answer.await_args.args[0]
    assert "не может быть больше максимальной" in answer
    assert chat_settings == {}


async def test_settings_rejects_extra_arguments() -> None:
    message = make_settings_message("/settings group_cooldown_sec 30 40")

    await cmd_settings(message, make_settings(), make_rights_bot())

    message.answer.assert_awaited_once_with(SETTINGS_USAGE_TEXT)
    assert chat_settings == {}


async def test_settings_rejects_missing_value() -> None:
    message = make_settings_message("/settings group_cooldown_sec")

    await cmd_settings(message, make_settings(), make_rights_bot())

    message.answer.assert_awaited_once_with(SETTINGS_USAGE_TEXT)
    assert chat_settings == {}


async def test_settings_set_is_per_chat() -> None:
    first = make_settings_message("/settings group_cooldown_sec 30", chat_id=-100)
    second = make_settings_message("/settings group_cooldown_sec 70", chat_id=-200)
    settings = make_settings()

    await cmd_settings(first, settings, make_rights_bot())
    await cmd_settings(second, settings, make_rights_bot())

    assert chat_settings[-100].group_cooldown_sec == 30
    assert chat_settings[-200].group_cooldown_sec == 70


@pytest.mark.parametrize("chat_type", ["group", "supergroup"])
async def test_settings_works_in_groups_and_supergroups(chat_type: str) -> None:
    message = make_settings_message(
        "/settings chance 40", chat_type=chat_type
    )

    await cmd_settings(message, make_settings(), make_rights_bot())

    assert chat_settings[-100].group_reply_prob == 0.4


async def test_settings_reset_restores_defaults() -> None:
    settings = make_settings(group_reply_prob=0.15)
    await cmd_settings(
        make_settings_message("/settings group_cooldown_sec 30"),
        settings,
        make_rights_bot(),
    )
    assert chat_settings

    message = make_settings_message("/settings reset")
    await cmd_settings(message, settings, make_rights_bot())

    assert chat_settings == {}
    message.answer.assert_awaited_once_with(SETTINGS_RESET_TEXT)


async def test_settings_reset_without_overrides_is_harmless() -> None:
    message = make_settings_message("/settings reset")

    await cmd_settings(message, make_settings(), make_rights_bot())

    assert chat_settings == {}
    message.answer.assert_awaited_once_with(SETTINGS_RESET_TEXT)


async def test_settings_is_unavailable_in_private_chat() -> None:
    message = make_settings_message("/settings chance 25", chat_type="private")

    await cmd_settings(message, make_settings(), make_rights_bot())

    message.answer.assert_awaited_once_with(SETTINGS_PRIVATE_TEXT)
    assert chat_settings == {}


async def test_settings_zero_disables_random_group_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(group_reply_prob=1.0, group_cooldown_sec=0)
    bot = make_bot(username="huefy_bot")
    llm = make_llm("хуёлоко")

    await cmd_settings(make_settings_message("/settings chance 0"), settings, make_rights_bot())

    random_message = make_settings_message("молоко")
    await handle_text(random_message, llm, settings, bot)
    llm.chat.assert_not_awaited()

    mentioned = make_settings_message("@huefy_bot молоко")
    await handle_text(mentioned, llm, settings, bot)
    llm.chat.assert_awaited_once_with("молоко")


async def test_settings_hundred_enables_group_replies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.999)
    settings = make_settings(group_reply_prob=0.0, group_cooldown_sec=0)
    bot = make_bot()
    llm = make_llm("хуёлоко")

    await cmd_settings(make_settings_message("/settings chance 100"), settings, make_rights_bot())

    message = make_settings_message("молоко")
    await handle_text(message, llm, settings, bot)

    llm.chat.assert_awaited_once_with("молоко")
    message.answer.assert_awaited_once_with(
        "хуёлоко", reply_parameters=quote_reply("молоко")
    )


async def test_settings_override_applies_only_to_its_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(group_reply_prob=1.0, group_cooldown_sec=0)
    bot = make_bot()
    llm = make_llm("хуёлоко")

    await cmd_settings(
        make_settings_message("/settings chance 0", chat_id=-100),
        settings,
        make_rights_bot(),
    )

    disabled = make_settings_message("молоко", chat_id=-100)
    await handle_text(disabled, llm, settings, bot)
    llm.chat.assert_not_awaited()

    enabled = make_settings_message("молоко", chat_id=-200)
    await handle_text(enabled, llm, settings, bot)
    llm.chat.assert_awaited_once_with("молоко")


async def test_settings_are_used_by_group_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(
        group_reply_prob=1.0,
        group_cooldown_sec=0,
        group_max_text_len=10,
        group_min_word_len=100,
    )
    bot = make_bot()
    llm = make_llm("хуёлоко")

    await cmd_settings(
        make_settings_message("/settings group_max_text_len 20"),
        settings,
        make_rights_bot(),
    )
    await cmd_settings(
        make_settings_message("/settings group_min_word_len 6"),
        settings,
        make_rights_bot(),
    )

    message = make_settings_message("молоко")
    await handle_text(message, llm, settings, bot)

    llm.chat.assert_awaited_once_with("молоко")


def test_help_mentions_settings_command() -> None:
    assert "/settings" in HELP_TEXT
    assert "/chance" not in HELP_TEXT
    assert "group_reply_prob" in HELP_TEXT


def test_settings_info_covers_all_keys() -> None:
    assert set(SETTINGS_INFO) == set(SETTING_KEYS)


def test_start_mentions_settings_command() -> None:
    assert "/settings" in START_TEXT


def test_help_mentions_mute_commands() -> None:
    assert "/mute" in HELP_TEXT
    assert "/unmute" in HELP_TEXT


def make_mute_message(text: str, chat_type: str = "group", chat_id: int = -100) -> MagicMock:
    return make_group_message(text, chat_type=chat_type, chat_id=chat_id)


async def test_mute_defaults_to_thirty_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    message = make_mute_message("/mute")

    await cmd_mute(message, make_rights_bot())

    assert muted_until == {-100: 100.0 + 30 * 60}
    message.answer.assert_awaited_once_with(MUTE_SET_TEXT.format(minutes=30))


@pytest.mark.parametrize(("argument", "minutes"), [("1", 1), ("15", 15), ("1440", 1440)])
async def test_mute_accepts_custom_minutes(
    monkeypatch: pytest.MonkeyPatch, argument: str, minutes: int
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    message = make_mute_message(f"/mute {argument}")

    await cmd_mute(message, make_rights_bot())

    assert muted_until == {-100: 100.0 + minutes * 60}
    message.answer.assert_awaited_once_with(MUTE_SET_TEXT.format(minutes=minutes))


@pytest.mark.parametrize("argument", ["abc", "-1", "0", "1441", "1.5", "nan"])
async def test_mute_rejects_invalid_argument(
    monkeypatch: pytest.MonkeyPatch, argument: str
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    message = make_mute_message(f"/mute {argument}")

    await cmd_mute(message, make_rights_bot())

    message.answer.assert_awaited_once_with(MUTE_USAGE_TEXT)
    assert muted_until == {}


async def test_mute_is_unavailable_in_private_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    message = make_mute_message("/mute", chat_type="private")

    await cmd_mute(message, make_rights_bot())

    message.answer.assert_awaited_once_with(MUTE_PRIVATE_TEXT)
    assert muted_until == {}


async def test_mute_is_per_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)

    await cmd_mute(make_mute_message("/mute 5", chat_id=-100), make_rights_bot())
    await cmd_mute(make_mute_message("/mute 10", chat_id=-200), make_rights_bot())

    assert muted_until == {-100: 100.0 + 5 * 60, -200: 100.0 + 10 * 60}


async def test_unmute_clears_mute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    muted_until[-100] = 100.0 + 30 * 60
    message = make_mute_message("/unmute")

    await cmd_unmute(message, make_rights_bot())

    assert muted_until == {}
    message.answer.assert_awaited_once_with(UNMUTE_TEXT)


async def test_unmute_without_active_mute_is_harmless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    message = make_mute_message("/unmute")

    await cmd_unmute(message, make_rights_bot())

    assert muted_until == {}
    message.answer.assert_awaited_once_with(UNMUTE_TEXT)


async def test_unmute_is_unavailable_in_private_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    muted_until[-100] = 100.0 + 30 * 60
    message = make_mute_message("/unmute", chat_type="private")

    await cmd_unmute(message, make_rights_bot())

    message.answer.assert_awaited_once_with(UNMUTE_PRIVATE_TEXT)
    assert muted_until == {-100: 100.0 + 30 * 60}


@pytest.mark.parametrize("status", ["creator", "administrator"])
async def test_commands_allow_chat_admins(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    settings_message = make_settings_message("/settings chance 50")
    mute_message = make_mute_message("/mute 15")
    unmute_message = make_mute_message("/unmute")

    await cmd_settings(settings_message, make_settings(), make_rights_bot(status))
    await cmd_mute(mute_message, make_rights_bot(status))
    await cmd_unmute(unmute_message, make_rights_bot(status))

    assert chat_settings[-100].group_reply_prob == 0.5
    assert muted_until == {}
    settings_message.answer.assert_awaited_once_with(
        SETTINGS_SET_TEXT.format(key="group_reply_prob", value="0.5 (50%)")
    )
    mute_message.answer.assert_awaited_once_with(MUTE_SET_TEXT.format(minutes=15))
    unmute_message.answer.assert_awaited_once_with(UNMUTE_TEXT)


@pytest.mark.parametrize(
    "command",
    ["/settings chance 0.5", "/settings reset", "/mute 1440", "/unmute"],
)
async def test_commands_deny_non_admin(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    message = make_settings_message(command)
    bot = make_rights_bot(status="member")
    muted_until[-100] = 100.0 + 30 * 60

    if command.startswith("/settings"):
        await cmd_settings(message, make_settings(), bot)
    elif command.startswith("/mute"):
        await cmd_mute(message, bot)
    else:
        await cmd_unmute(message, bot)

    message.answer.assert_awaited_once_with(NO_RIGHTS_TEXT)
    assert chat_settings == {}
    assert muted_until == {-100: 100.0 + 30 * 60}


@pytest.mark.parametrize(
    "command",
    ["/settings chance 0.5", "/mute 1440", "/unmute"],
)
async def test_commands_deny_on_member_lookup_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    command: str,
) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    message = make_settings_message(command)
    error = TelegramAPIError(method=MagicMock(), message="Forbidden")
    bot = make_rights_bot(error=error)
    muted_until[-100] = 100.0 + 30 * 60

    with caplog.at_level("WARNING", logger="huefy_bot.handlers"):
        if command.startswith("/settings"):
            await cmd_settings(message, make_settings(), bot)
        elif command.startswith("/mute"):
            await cmd_mute(message, bot)
        else:
            await cmd_unmute(message, bot)

    message.answer.assert_awaited_once_with(NO_RIGHTS_TEXT)
    assert chat_settings == {}
    assert muted_until == {-100: 100.0 + 30 * 60}
    assert any("Не удалось проверить права" in record.message for record in caplog.records)


async def test_commands_deny_without_bot() -> None:
    message = make_settings_message("/mute 15")

    await cmd_mute(message)

    message.answer.assert_awaited_once_with(NO_RIGHTS_TEXT)
    assert muted_until == {}


async def test_mute_blocks_regular_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    muted_until[-100] = 100.0 + 30 * 60
    settings = make_settings(group_reply_prob=1.0, group_cooldown_sec=0)
    bot = make_bot(username="huefy_bot")
    llm = make_llm("хуёлоко")
    message = make_group_message("молоко")

    await handle_text(message, llm, settings, bot)

    llm.chat.assert_not_awaited()
    message.answer.assert_not_awaited()


async def test_mute_blocks_mentions_and_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    muted_until[-100] = 100.0 + 30 * 60
    settings = make_settings(group_reply_prob=1.0, group_cooldown_sec=0)
    bot = make_bot(bot_id=42, username="huefy_bot")
    llm = make_llm("хуёлоко")

    mentioned = make_group_message("@huefy_bot молоко")
    await handle_text(mentioned, llm, settings, bot)
    mentioned.answer.assert_not_awaited()

    replied = make_group_message("молоко", reply_to_user_id=42)
    await handle_text(replied, llm, settings, bot)
    replied.answer.assert_not_awaited()

    llm.chat.assert_not_awaited()


async def test_mute_does_not_affect_other_chats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: 100.0)
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    muted_until[-100] = 100.0 + 30 * 60
    settings = make_settings(group_reply_prob=1.0, group_cooldown_sec=0)
    bot = make_bot()
    llm = make_llm("хуёлоко")
    message = make_group_message("молоко", chat_id=-200)

    await handle_text(message, llm, settings, bot)

    llm.chat.assert_awaited_once_with("молоко")
    message.answer.assert_awaited_once_with(
        "хуёлоко", reply_parameters=quote_reply("молоко")
    )


async def test_mute_expires_automatically(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("huefy_bot.handlers.time.time", lambda: now[0])
    monkeypatch.setattr("huefy_bot.handlers.random.random", lambda: 0.0)
    settings = make_settings(group_reply_prob=1.0, group_cooldown_sec=0)
    bot = make_bot()
    llm = make_llm("хуёлоко")

    await cmd_mute(make_mute_message("/mute 1"), make_rights_bot())
    assert muted_until == {-100: 100.0 + 60}

    still_muted = make_group_message("молоко")
    await handle_text(still_muted, llm, settings, bot)
    still_muted.answer.assert_not_awaited()

    now[0] = 100.0 + 60
    after = make_group_message("молоко")
    await handle_text(after, llm, settings, bot)

    llm.chat.assert_awaited_once_with("молоко")
    after.answer.assert_awaited_once_with(
        "хуёлоко", reply_parameters=quote_reply("молоко")
    )

