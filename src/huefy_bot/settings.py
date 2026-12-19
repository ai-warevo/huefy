"""Runtime-настройки группового чата поверх дефолтов ``BotSettings``."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Final, NoReturn

from pydantic import SecretStr

from huefy_bot.config import BotSettings

logger = logging.getLogger(__name__)

DEFAULT_STATE_PATH: Final[str] = "outputs/state.json"
STATE_VERSION: Final[int] = 1

# Короткие псевдонимы для удобства; chance сохраняет старую семантику процентов.
_KEY_ALIASES: Final[dict[str, str]] = {
    "reply_prob": "group_reply_prob",
    "prob": "group_reply_prob",
    "chance": "group_reply_prob",
    "cooldown": "group_cooldown_sec",
    "cooldown_sec": "group_cooldown_sec",
    "min_text_len": "group_min_text_len",
    "max_text_len": "group_max_text_len",
    "min_word_len": "group_min_word_len",
}


class SettingsError(ValueError):
    """Ошибка разбора или валидации настройки чата."""

    @classmethod
    def unknown_key(cls, key: str) -> SettingsError:
        available = ", ".join(SETTING_KEYS)
        return cls(f"Неизвестная настройка «{key}». Доступные ключи: {available}.")

    @classmethod
    def invalid_percent(cls, raw: str) -> SettingsError:
        return cls(f"Для вероятности ожидается число от 0 до 100, получено «{raw}».")

    @classmethod
    def invalid_probability(cls, raw: str) -> SettingsError:
        return cls(f"Для вероятности ожидается число от 0 до 1, получено «{raw}».")

    @classmethod
    def invalid_int(cls, key: str, raw: str) -> SettingsError:
        return cls(
            f"Для {key} ожидается целое число не меньше 0, получено «{raw}»."
        )

    @classmethod
    def min_greater_than_max(cls, min_value: int, max_value: int) -> SettingsError:
        return cls(
            "Минимальная длина сообщения не может быть больше максимальной "
            f"({min_value} > {max_value})."
        )


@dataclass(frozen=True)
class ChatSettings:
    """Эффективные настройки одного группового чата."""

    group_reply_prob: float = 0.15
    group_cooldown_sec: int = 60
    group_min_text_len: int = 5
    group_max_text_len: int = 120
    group_min_word_len: int = 6

    @classmethod
    def from_bot_settings(cls, settings: BotSettings) -> ChatSettings:
        """Создаёт настройки чата из значений ``BotSettings``."""
        return cls(
            group_reply_prob=settings.group_reply_prob,
            group_cooldown_sec=settings.group_cooldown_sec,
            group_min_text_len=settings.group_min_text_len,
            group_max_text_len=settings.group_max_text_len,
            group_min_word_len=settings.group_min_word_len,
        )

    def as_dict(self) -> dict[str, float | int]:
        """Возвращает настройки в виде словаря ``ключ -> значение``."""
        return asdict(self)


# Ключи, которые можно менять командой /settings. Источник правды — поля ChatSettings.
SETTING_KEYS: Final[tuple[str, ...]] = tuple(ChatSettings.__dataclass_fields__)


# Переопределения настроек по chat_id. Отсутствие записи означает дефолты BotSettings.
chat_settings: dict[int, ChatSettings] = {}

# Файл, в который сохраняется runtime-состояние (настройки, мут, кулдаун).
state_path: Path = Path(DEFAULT_STATE_PATH)

# Блокировка состояния защищает словари от чтения во время изменения, а
# _write_lock сериализует запись файла и порядок снимков.
state_lock = threading.RLock()
_write_lock = threading.Lock()


def _default_bot_settings() -> BotSettings:
    """Настройки с дефолтами на случай вызова без контекста ``BotSettings``."""
    return BotSettings(
        _env_file=None,  # type: ignore[call-arg]
        bot_token=SecretStr(""),
    )


def get_chat_settings(chat_id: int, defaults: BotSettings | None = None) -> ChatSettings:
    """Возвращает настройки чата: переопределение или дефолты ``BotSettings``."""
    stored = chat_settings.get(chat_id)
    if stored is not None:
        return stored
    if defaults is None:
        defaults = _default_bot_settings()
    return ChatSettings.from_bot_settings(defaults)


def reset_chat_settings(chat_id: int, *, persist: bool = True) -> None:
    """Удаляет переопределения чата, возвращая настройки к дефолтам."""
    with state_lock:
        chat_settings.pop(chat_id, None)
    if persist:
        save_state()


def resolve_setting_key(key: str) -> str:
    """Приводит псевдоним к каноническому ключу настройки."""
    normalized = key.strip().lower()
    canonical = _KEY_ALIASES.get(normalized, normalized)
    if canonical not in SETTING_KEYS:
        raise SettingsError.unknown_key(key)
    return canonical


def _parse_float(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _parse_percent(raw: str) -> float:
    value = _parse_float(raw)
    if value is None or not 0.0 <= value <= 100.0:
        raise SettingsError.invalid_percent(raw)
    return value / 100


def _parse_probability(raw: str) -> float:
    value = _parse_float(raw)
    if value is None or not 0.0 <= value <= 1.0:
        raise SettingsError.invalid_probability(raw)
    return value


def _parse_non_negative_int(key: str, raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise SettingsError.invalid_int(key, raw) from exc
    if value < 0:
        raise SettingsError.invalid_int(key, raw)
    return value


def parse_setting_value(key: str, raw: str) -> tuple[str, float | int]:
    """Разбирает и проверяет одно значение настройки.

    Возвращает канонический ключ и нормализованное значение. Для ``chance``
    (и для значения с суффиксом ``%``) вероятность задаётся в процентах.
    """
    canonical = resolve_setting_key(key)

    if canonical == "group_reply_prob":
        normalized_raw = raw.strip()
        if key.strip().lower() == "chance" or normalized_raw.endswith("%"):
            return canonical, _parse_percent(normalized_raw.removesuffix("%"))
        return canonical, _parse_probability(normalized_raw)

    if ChatSettings.__dataclass_fields__[canonical].type in (int, "int"):
        return canonical, _parse_non_negative_int(canonical, raw.strip())

    raise SettingsError.unknown_key(key)


def validate_chat_settings(settings: ChatSettings) -> None:
    """Проверяет межпараметрические ограничения настроек."""
    if settings.group_min_text_len > settings.group_max_text_len:
        raise SettingsError.min_greater_than_max(
            settings.group_min_text_len,
            settings.group_max_text_len,
        )


def update_chat_setting(
    chat_id: int,
    key: str,
    raw_value: str,
    defaults: BotSettings | None = None,
    *,
    persist: bool = True,
) -> ChatSettings:
    """Меняет одну настройку чата и возвращает новое состояние."""
    canonical, value = parse_setting_value(key, raw_value)
    current = get_chat_settings(chat_id, defaults)
    candidate = replace(current, **{canonical: value})  # type: ignore[arg-type]
    validate_chat_settings(candidate)
    with state_lock:
        chat_settings[chat_id] = candidate
    if persist:
        save_state()
    return candidate


# Псевдоним для читаемости в хендлерах и тестах.
set_chat_setting = update_chat_setting



class StateError(ValueError):
    """Ошибка разбора файла состояния."""


def _fail_state(detail: str) -> NoReturn:
    """Поднимает ошибку разбора состояния (сообщение формируется на месте)."""
    raise StateError(detail)


def _resolve_state_path(path: str | Path | None) -> Path:
    """Возвращает путь к файлу состояния и запоминает его для будущих сохранений."""
    global state_path
    if path is not None:
        state_path = Path(path)
    elif not isinstance(state_path, Path):
        state_path = Path(state_path)
    return state_path


def _handlers_state() -> ModuleType:
    """Лениво импортирует словари состояния из ``handlers`` (избегая цикла импортов)."""
    from huefy_bot import handlers

    return handlers


def _parse_chat_id(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        _fail_state(f"некорректный chat_id: {raw!r}")
    try:
        return int(raw)
    except ValueError as exc:
        detail = f"некорректный chat_id: {raw!r}"
        raise StateError(detail) from exc


def _parse_timestamp(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        _fail_state(f"некорректная метка времени: {raw!r}")
    try:
        value = float(raw)
    except (OverflowError, TypeError, ValueError) as exc:
        detail = f"некорректная метка времени: {raw!r}"
        raise StateError(detail) from exc
    if not math.isfinite(value):
        _fail_state(f"некорректная метка времени: {raw!r}")
    return value


def _chat_settings_from_dict(raw: object) -> ChatSettings:
    """Разбирает и валидирует одну запись ``chat_settings`` из файла состояния."""
    if not isinstance(raw, dict):
        _fail_state("ожидался объект настроек чата")
    values: dict[str, float | int] = {}
    for key in SETTING_KEYS:
        if key not in raw:
            _fail_state(f"нет ключа {key}")
        value = raw[key]
        if key == "group_reply_prob":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                _fail_state(f"некорректное значение {key}: {value!r}")
            try:
                probability = float(value)
            except (OverflowError, TypeError, ValueError) as exc:
                detail = f"некорректное значение {key}: {value!r}"
                raise StateError(detail) from exc
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                _fail_state(f"некорректное значение {key}: {value!r}")
            values[key] = probability
        else:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                _fail_state(f"некорректное значение {key}: {value!r}")
            values[key] = value
    settings = ChatSettings(**values)  # type: ignore[arg-type]
    try:
        validate_chat_settings(settings)
    except SettingsError as exc:
        detail = str(exc)
        raise StateError(detail) from exc
    return settings


def _timestamps_from_dict(raw: object) -> dict[int, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        _fail_state("ожидался объект с метками времени")
    return {
        _parse_chat_id(chat_id): _parse_timestamp(value)
        for chat_id, value in raw.items()
    }


def _defaults_for_pruning(defaults: BotSettings | None) -> BotSettings:
    if defaults is not None:
        return defaults
    return _default_bot_settings()


def _parse_state_content(
    content: str,
) -> tuple[dict[int, ChatSettings], dict[int, float], dict[int, float]]:
    payload = json.loads(content)
    if not isinstance(payload, dict):
        _fail_state("верхний уровень должен быть объектом")
    if not {"chat_settings", "muted_until", "last_reply_at"} & payload.keys():
        _fail_state("неизвестный формат файла состояния")
    version = payload.get("version", STATE_VERSION)
    if version != STATE_VERSION:
        _fail_state(f"неподдерживаемая версия состояния: {version!r}")

    raw_chat_settings = payload.get("chat_settings", {})
    if not isinstance(raw_chat_settings, dict):
        _fail_state("chat_settings должен быть объектом")
    loaded_chat_settings = {
        _parse_chat_id(chat_id): _chat_settings_from_dict(value)
        for chat_id, value in raw_chat_settings.items()
    }
    loaded_muted_until = _timestamps_from_dict(payload.get("muted_until", {}))
    loaded_last_reply_at = _timestamps_from_dict(payload.get("last_reply_at", {}))
    return loaded_chat_settings, loaded_muted_until, loaded_last_reply_at


def _clear_state() -> None:
    handlers = _handlers_state()
    with state_lock:
        handlers.chat_settings.clear()
        handlers.muted_until.clear()
        handlers.last_reply_at.clear()


def load_state(
    path: str | Path | None = None,
    defaults: BotSettings | None = None,
) -> None:
    """Загружает настройки чатов, мут и кулдаун из JSON-файла состояния.

    Отсутствующий файл означает старт с дефолтами. Повреждённый или чужой файл
    не роняет бота: состояние сбрасывается к дефолтам с предупреждением в лог.
    Просроченные записи о муте и кулдауне при загрузке отбрасываются.
    """
    target = _resolve_state_path(path)

    try:
        content = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        _clear_state()
        return
    except UnicodeDecodeError as exc:
        logger.warning(
            "Не удалось разобрать состояние из %s: %s. Использую значения по умолчанию.",
            target,
            exc,
        )
        _clear_state()
        save_state()
        return
    except OSError as exc:
        logger.warning(
            "Не удалось прочитать состояние из %s: %s. Использую значения по умолчанию.",
            target,
            exc,
        )
        _clear_state()
        save_state()
        return

    try:
        loaded_chat_settings, loaded_muted_until, loaded_last_reply_at = (
            _parse_state_content(content)
        )
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        logger.warning(
            "Не удалось разобрать состояние из %s: %s. Использую значения по умолчанию.",
            target,
            exc,
        )
        _clear_state()
        save_state()
        return

    now = time.time()
    defaults_obj = _defaults_for_pruning(defaults)
    active_muted_until = {
        chat_id: until
        for chat_id, until in loaded_muted_until.items()
        if until > now
    }
    active_last_reply_at: dict[int, float] = {}
    for chat_id, replied_at in loaded_last_reply_at.items():
        chat_override = loaded_chat_settings.get(chat_id)
        if chat_override is not None:
            cooldown = chat_override.group_cooldown_sec
        elif chat_id >= 0:
            # В Telegram личные чаты имеют положительный chat_id, группы — отрицательный.
            cooldown = defaults_obj.private_cooldown_sec
        else:
            cooldown = defaults_obj.group_cooldown_sec
        if replied_at > now or now - replied_at < cooldown:
            active_last_reply_at[chat_id] = replied_at

    handlers = _handlers_state()
    with state_lock:
        handlers.chat_settings.clear()
        handlers.chat_settings.update(loaded_chat_settings)
        handlers.muted_until.clear()
        handlers.muted_until.update(active_muted_until)
        handlers.last_reply_at.clear()
        handlers.last_reply_at.update(active_last_reply_at)

    if (
        len(active_muted_until) != len(loaded_muted_until)
        or len(active_last_reply_at) != len(loaded_last_reply_at)
    ):
        save_state()


def _snapshot_payload() -> dict[str, object]:
    """Снимает согласованный снимок словарей состояния для сериализации."""
    handlers = _handlers_state()
    with state_lock:
        return {
            "version": STATE_VERSION,
            "chat_settings": {
                str(chat_id): settings.as_dict()
                for chat_id, settings in handlers.chat_settings.items()
            },
            "muted_until": {
                str(chat_id): until for chat_id, until in handlers.muted_until.items()
            },
            "last_reply_at": {
                str(chat_id): replied_at
                for chat_id, replied_at in handlers.last_reply_at.items()
            },
        }


def _write_payload(target: Path, payload: dict[str, object]) -> None:
    """Пишет снимок через уникальный временный файл и атомарно заменяет цель."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_state(path: str | Path | None = None) -> None:
    """Атомарно сохраняет настройки чатов, мут и кулдаун в JSON-файл состояния.

    Записи сериализуются блокировкой, а каждый вызов использует уникальный
    временный файл, поэтому конкурентные сохранения не затирают друг друга.
    """
    target = _resolve_state_path(path)
    try:
        with _write_lock:
            payload = _snapshot_payload()
            _write_payload(target, payload)
    except OSError as exc:
        logger.warning("Не удалось сохранить состояние в %s: %s", target, exc)
