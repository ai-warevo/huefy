"""Хендлеры Telegram-бота: команды и хуефикация любого текста."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from functools import lru_cache
from typing import Final

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandStart
from aiogram.types import Message, ReplyParameters

from huefy_bot.config import BotSettings
from huefy_bot.llm_client import LLMClient, LLMError
from huefy_bot.settings import (
    ChatSettings,
    SettingsError,
    _default_bot_settings,
    get_chat_settings,
    reset_chat_settings,
    resolve_setting_key,
    save_state,
    set_chat_setting,
    state_lock,
)
from huefy_bot.settings import chat_settings as chat_settings
from huefy_core import has_juicy_word, huefy

logger = logging.getLogger(__name__)

router = Router(name="huefy")

last_reply_at: dict[int, float] = {}

# До какого момента (time.time) бот молчит в чате: chat_id -> unix timestamp.
muted_until: dict[int, float] = {}

MUTE_DEFAULT_MINUTES: Final[int] = 30
MUTE_MIN_MINUTES: Final[int] = 1
MUTE_MAX_MINUTES: Final[int] = 1440

LINK_MARKERS: Final[tuple[str, ...]] = ("http://", "https://", "t.me/")

# Слова исходного сообщения и ответа бота, состоящие из кириллицы.
SOURCE_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[а-яё]+", re.IGNORECASE)

# Максимальная длина текста одного сообщения Telegram (лимит sendMessage).
TELEGRAM_MAX_TEXT: Final[int] = 4096

# Префикс, который huefy добавляет к преобразованному слову.
HUEFY_PREFIX: Final[str] = "ху"


START_TEXT: Final[str] = (
    "Привет! Я huefy-бот.\n\n"
    "Отправь мне слово или фразу — верну хуефицированный вариант. "
    "Работаю в личных и групповых чатах без упоминания и реплая.\n\n"
    "В группах настройки бота меняются командой /settings. Подробнее: /help"
)

HELP_TEXT: Final[str] = (
    "huefy превращает русское слово или фразу в шуточную форму по первой гласной: "
    "«пицца» → «хуицца», «молоко» → «хуёлоко».\n\n"
    "Просто отправь любой текст в личный или групповой чат — отвечу без тега и реплая. "
    "Команды: /start, /help, /settings, /mute [минуты], /unmute.\n\n"
    "В группах /settings показывает настройки этого чата: за что отвечает каждый ключ, "
    "текущее значение и допустимые значения. "
    "/settings <ключ> <значение> меняет одну настройку "
    "(например /settings group_reply_prob 0.3), "
    "/settings reset возвращает значения по умолчанию.\n"
    "/mute [минуты] усыпляет бота в этом чате (без аргумента — на 30 минут), "
    "/unmute возвращает его досрочно."
)

# Короткая справка по каждому ключу: за что отвечает и какие значения допустимы.
SETTINGS_INFO: Final[dict[str, str]] = {
    "group_reply_prob": (
        "Вероятность того, что бот сам ответит в группе. Число от 0 до 1 "
        "(0 — выключить, 1 — отвечать всегда); можно и в процентах: "
        "/settings group_reply_prob 20% или /settings chance 20"
    ),
    "group_cooldown_sec": (
        "Пауза в секундах между ответами бота в этом чате. Целое от 0 "
        "(0 — без паузы): /settings group_cooldown_sec 30"
    ),
    "group_min_text_len": (
        "Минимальная длина сообщения (в символах), на которое бот отвечает в группе. "
        "Целое от 0: /settings group_min_text_len 10"
    ),
    "group_max_text_len": (
        "Максимальная длина сообщения (в символах). Целое от 0, "
        "не меньше group_min_text_len: /settings group_max_text_len 200"
    ),
    "group_min_word_len": (
        "Минимальная длина слова (в символах), при которой бот считает фразу "
        "подходящей для хуефикации. Целое от 0: /settings group_min_word_len 4"
    ),
}
SETTINGS_CURRENT_TEXT: Final[str] = (
    "Настройки этого чата:\n"
    "{values}\n\n"
    "Изменить: /settings <ключ> <значение> — например /settings group_cooldown_sec 30\n"
    "Сбросить: /settings reset"
)
SETTINGS_SET_TEXT: Final[str] = "Настройка {key} обновлена: {value}."
SETTINGS_RESET_TEXT: Final[str] = "Настройки чата сброшены к значениям по умолчанию."
SETTINGS_USAGE_TEXT: Final[str] = (
    "Использование: /settings — показать настройки с описанием, "
    "/settings <ключ> <значение> — изменить одну настройку "
    "(например /settings group_reply_prob 0.3), "
    "/settings reset — вернуть значения по умолчанию."
)
SETTINGS_PRIVATE_TEXT: Final[str] = "Команда /settings работает только в группах."

MUTE_SET_TEXT: Final[str] = "Молчу на {minutes} мин. Вернуть меня — /unmute."
MUTE_USAGE_TEXT: Final[str] = "Укажи количество минут от 1 до 1440, например: /mute 15."
MUTE_PRIVATE_TEXT: Final[str] = "Команда /mute работает только в группах."
UNMUTE_TEXT: Final[str] = "Снова в строю."
UNMUTE_PRIVATE_TEXT: Final[str] = "Команда /unmute работает только в группах."
NO_RIGHTS_TEXT: Final[str] = (
    "Недостаточно прав: команда доступна только администраторам чата."
)


async def _can_manage(message: Message, bot: Bot | None) -> bool:
    """Админ или владелец чата; при ошибке API — отказ."""
    if bot is None or message.from_user is None:
        return False
    try:
        member = await bot.get_chat_member(message.chat.id, message.from_user.id)
    except TelegramAPIError:
        logger.warning("Не удалось проверить права в чате %s", message.chat.id, exc_info=True)
        return False
    return member.status in {"creator", "administrator"}


def _local_huefy(text: str) -> str:
    """Резервное преобразование без LLM: хуефицирует самое длинное слово фразы."""
    words = SOURCE_WORD_RE.findall(text)
    return huefy(max(words, key=len) if words else text)


def _match_source_word(message_text: str, answer: str) -> str | None:
    """Находит в исходном сообщении слово, из которого получен ответ бота.

    Сначала пробуем точное совпадение: для каждого слова считаем ``huefy`` и
    сравниваем с токенами ответа. Это снимает неоднозначность коротких хвостов
    (например, ``кот -> хуёт`` против ``ест -> хуест``).

    Если точного совпадения нет (LLM мог вернуть форму, отличную от строгого
    ``huefy``), откатываемся к сопоставлению по хвосту: ответ ``huefy`` имеет вид
    ``ху`` + йотированная гласная + остаток слова (например, ``хуицца`` для
    ``пицца``), поэтому ищем слово исходного сообщения, оканчивающееся этим
    остатком. Возвращаем слово в исходном регистре, чтобы подставить в
    ``ReplyParameters.quote``.

    Args:
        message_text: Исходный текст, на который отвечает бот.
        answer: Сгенерированный ответ (слово или фраза).

    Returns:
        Совпавшее слово в исходном регистре или ``None``, если совпадения нет.
    """
    words: list[str] = SOURCE_WORD_RE.findall(message_text)
    if not words:
        return None

    answer_tokens = [token.lower() for token in SOURCE_WORD_RE.findall(answer)]

    # 1. Точное совпадение с результатом huefy для слова из сообщения.
    for word in words:
        if huefy(word) in answer_tokens:
            return word

    # 2. Резервное сопоставление по хвосту после «ху» + йотированной гласной.
    lowered_words: list[tuple[str, str]] = [(word, word.lower()) for word in words]
    for token in answer_tokens:
        if not token.startswith(HUEFY_PREFIX):
            continue
        # Отбрасываем «ху» и йотированную гласную — остаётся хвост слова.
        suffix = token[len(HUEFY_PREFIX) + 1 :]
        if not suffix:
            continue
        for word, lowered_word in lowered_words:
            if lowered_word.endswith(suffix):
                return word
    return None


async def _answer_with_quote(message: Message, source_text: str, answer: str) -> None:
    """Отвечает в группе, цитируя исходное слово через Telegram Quote & Reply.

    Если исходное слово найдено и действительно является подстрокой
    ``message.text``, отправляем ``message.answer`` с ``ReplyParameters``.
    Иначе (Telegram требует, чтобы ``quote`` была точной подстрокой) откатываемся
    к обычному ``message.reply`` без цитаты, чтобы не получить ошибку API.
    """
    matched = _match_source_word(source_text, answer)
    original = message.text or ""
    if matched is not None and matched in original:
        await message.answer(
            answer,
            reply_parameters=ReplyParameters(
                message_id=message.message_id,
                quote=matched,
            ),
        )
        return
    await message.reply(answer)


@lru_cache(maxsize=8)
def _mention_re(username: str) -> re.Pattern[str]:
    """Компилирует regex упоминания бота (кэшируется по username)."""
    return re.compile(rf"@{re.escape(username)}(?![A-Za-z0-9_])", re.IGNORECASE)


def _is_group(message: Message) -> bool:
    """Возвращает True для групповых и супергрупповых чатов."""
    chat = getattr(message, "chat", None)
    return getattr(chat, "type", None) in {"group", "supergroup"}


def _format_percent(prob: float) -> str:
    """Форматирует вероятность 0.0..1.0 как процент без лишних нулей."""
    return f"{round(prob * 100, 2):g}"


def _format_setting_value(key: str, value: float | int) -> str:
    """Форматирует значение настройки для вывода в чат."""
    if key == "group_reply_prob":
        probability = float(value)
        return f"{probability:g} ({_format_percent(probability)}%)"
    return str(value)


def _format_chat_settings(settings: ChatSettings, defaults: ChatSettings) -> str:
    """Формирует сообщение со всеми текущими настройками чата и справкой по ним."""
    default_values = defaults.as_dict()
    lines: list[str] = []
    for key, value in settings.as_dict().items():
        default = default_values[key]
        if value == default:
            note = "по умолчанию"
        else:
            note = f"изменено, по умолчанию {_format_setting_value(key, default)}"
        lines.append(f"{key} = {_format_setting_value(key, value)} — {note}")
        lines.append(f"  {SETTINGS_INFO[key]}")
    return SETTINGS_CURRENT_TEXT.format(values="\n".join(lines))


def _command_argument(text: str) -> str | None:
    """Возвращает аргумент команды после первого пробела (или None)."""
    parts = text.split(maxsplit=1)
    if len(parts) < 2:
        return None
    argument = parts[1].strip()
    return argument or None


def _parse_mute_minutes(raw: str) -> int | None:
    """Разбирает количество минут; None, если значение невалидно или вне диапазона."""
    try:
        minutes = int(raw)
    except ValueError:
        return None
    if not MUTE_MIN_MINUTES <= minutes <= MUTE_MAX_MINUTES:
        return None
    return minutes


def _is_muted(message: Message) -> bool:
    """Возвращает True, если бот ещё молчит в этом чате."""
    return time.time() < muted_until.get(message.chat.id, 0.0)


async def _direct_address(message: Message, bot: Bot | None, text: str) -> tuple[bool, str]:
    """Проверяет reply на бота или упоминание ``@username`` и вырезает упоминание."""
    if bot is None:
        return False, text

    bot_id = getattr(bot, "id", None)
    reply = getattr(message, "reply_to_message", None)
    reply_from = getattr(reply, "from_user", None) if reply is not None else None
    reply_from_id = getattr(reply_from, "id", None) if reply_from is not None else None
    direct = bot_id is not None and reply_from_id == bot_id

    username: str | None = None
    try:
        me = await bot.me()
        username = getattr(me, "username", None)
    except Exception:
        logger.warning("Не удалось получить username бота", exc_info=True)

    if isinstance(username, str) and username:
        mention_re = _mention_re(username.lstrip("@"))
        if mention_re.search(text):
            direct = True
            text = mention_re.sub("", text).strip()

    return direct, text


def _cooldown_allows(message: Message, cooldown_sec: int) -> bool:
    """Возвращает True, если с прошлого ответа в этом чате прошло достаточно времени."""
    previous = last_reply_at.get(message.chat.id)
    return previous is None or time.time() - previous >= cooldown_sec


def _should_answer_in_group(message: Message, text: str, settings: ChatSettings) -> bool:
    """Применяет базовые фильтры, морфологический отбор и вероятность."""
    if len(text) < settings.group_min_text_len or len(text) > settings.group_max_text_len:
        return False

    lowered = text.lower()
    if any(marker in lowered for marker in LINK_MARKERS):
        return False

    if not has_juicy_word(text, min_word_len=settings.group_min_word_len):
        return False

    if random.random() >= settings.group_reply_prob:
        return False

    return True


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """Отвечает на ``/start`` приветствием."""
    await message.answer(START_TEXT)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """Отвечает на ``/help`` кратким описанием бота."""
    await message.answer(HELP_TEXT)


@router.message(Command("settings"))
async def cmd_settings(
    message: Message,
    settings: BotSettings | None = None,
    bot: Bot | None = None,
) -> None:
    """Показывает, меняет или сбрасывает настройки текущего группового чата."""
    if not _is_group(message):
        await message.answer(SETTINGS_PRIVATE_TEXT)
        return
    if not await _can_manage(message, bot):
        await message.answer(NO_RIGHTS_TEXT)
        return

    if settings is None:
        settings = _default_bot_settings()

    chat_id = message.chat.id
    argument = _command_argument(message.text or "")

    if argument is None:
        current = get_chat_settings(chat_id, settings)
        defaults = ChatSettings.from_bot_settings(settings)
        await message.answer(_format_chat_settings(current, defaults))
        return

    parts = argument.split()
    if len(parts) == 1:
        if parts[0].lower() == "reset":
            reset_chat_settings(chat_id, persist=False)
            await asyncio.to_thread(save_state)
            await message.answer(SETTINGS_RESET_TEXT)
            return
        await message.answer(SETTINGS_USAGE_TEXT)
        return

    if len(parts) != 2:
        await message.answer(SETTINGS_USAGE_TEXT)
        return

    key, raw_value = parts
    if key.lower() == "reset":
        await message.answer(SETTINGS_USAGE_TEXT)
        return

    try:
        updated = set_chat_setting(
            chat_id, key, raw_value, settings, persist=False
        )
        canonical = resolve_setting_key(key)
    except SettingsError as exc:
        await message.answer(str(exc))
        return

    await asyncio.to_thread(save_state)
    value = updated.as_dict()[canonical]
    await message.answer(
        SETTINGS_SET_TEXT.format(
            key=canonical,
            value=_format_setting_value(canonical, value),
        )
    )


@router.message(Command("mute"))
async def cmd_mute(message: Message, bot: Bot | None = None) -> None:
    """Усыпляет бота в групповом чате на указанное число минут."""
    if not _is_group(message):
        await message.answer(MUTE_PRIVATE_TEXT)
        return
    if not await _can_manage(message, bot):
        await message.answer(NO_RIGHTS_TEXT)
        return

    argument = _command_argument(message.text or "")
    if argument is None:
        minutes = MUTE_DEFAULT_MINUTES
    else:
        parsed = _parse_mute_minutes(argument)
        if parsed is None:
            await message.answer(MUTE_USAGE_TEXT)
            return
        minutes = parsed

    with state_lock:
        muted_until[message.chat.id] = time.time() + minutes * 60
    await asyncio.to_thread(save_state)
    await message.answer(MUTE_SET_TEXT.format(minutes=minutes))


@router.message(Command("unmute"))
async def cmd_unmute(message: Message, bot: Bot | None = None) -> None:
    """Досрочно снимает мут в групповом чате."""
    if not _is_group(message):
        await message.answer(UNMUTE_PRIVATE_TEXT)
        return
    if not await _can_manage(message, bot):
        await message.answer(NO_RIGHTS_TEXT)
        return

    with state_lock:
        muted_until.pop(message.chat.id, None)
    await asyncio.to_thread(save_state)
    await message.answer(UNMUTE_TEXT)


@router.message(
    F.text & ~F.text.startswith("/"),
    F.chat.type.in_({"private", "group", "supergroup"}),
)
async def handle_text(
    message: Message,
    llm: LLMClient,
    settings: BotSettings | None = None,
    bot: Bot | None = None,
) -> None:
    """Хуефицирует любое личное сообщение или подходящее сообщение в группе."""
    text = (message.text or "").strip()
    if not text:
        return

    if settings is None:
        settings = _default_bot_settings()

    if _is_group(message):
        if _is_muted(message):
            return
        direct, text = await _direct_address(message, bot, text)
        chat_config = get_chat_settings(message.chat.id, settings)
        if not direct:
            if not _cooldown_allows(message, chat_config.group_cooldown_sec):
                return
            if not _should_answer_in_group(message, text, chat_config):
                return
            with state_lock:
                last_reply_at[message.chat.id] = time.time()
            await asyncio.to_thread(save_state)
    elif settings.private_cooldown_sec > 0:
        if not _cooldown_allows(message, settings.private_cooldown_sec):
            return
        with state_lock:
            last_reply_at[message.chat.id] = time.time()
        await asyncio.to_thread(save_state)

    if bot is not None:
        try:
            await bot.send_chat_action(message.chat.id, ChatAction.TYPING)
        except TelegramAPIError:
            logger.warning(
                "Не удалось отправить статус «печатает» в чат %s",
                message.chat.id,
                exc_info=True,
            )

    try:
        answer = await llm.chat(text)
    except LLMError:
        logger.warning("LLM недоступен, использую локальное преобразование", exc_info=True)
        answer = _local_huefy(text)

    answer = answer[:TELEGRAM_MAX_TEXT]

    try:
        if _is_group(message):
            await _answer_with_quote(message, text, answer)
        else:
            await message.answer(answer)
    except (OSError, TelegramAPIError):
        logger.exception("Не удалось отправить ответ в чат %s", message.chat.id)
