"""Настройки бота из окружения и ``.env``."""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class BotSettings(BaseSettings):
    """Конфигурация Telegram-бота и OpenAI-совместимого LLM-сервера."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    bot_token: SecretStr
    llm_base_url: str = "http://llama-server:8080/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "huefy"
    state_path: str = "outputs/state.json"

    group_reply_prob: float = Field(default=0.15, ge=0.0, le=1.0)
    group_cooldown_sec: int = Field(default=60, ge=0)
    private_cooldown_sec: int = Field(default=0, ge=0)
    group_min_text_len: int = Field(default=5, ge=0)
    group_max_text_len: int = Field(default=120, ge=0)
    group_min_word_len: int = Field(default=6, ge=0)
