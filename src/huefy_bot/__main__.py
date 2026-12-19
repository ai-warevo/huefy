"""Точка входа ``huefy-bot``: polling Telegram и вызовы llama-server."""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.types import BotCommand

from huefy_bot.config import BotSettings
from huefy_bot.handlers import router
from huefy_bot.llm_client import LLMClient
from huefy_bot.settings import load_state


async def run() -> None:
    """Запускает long polling до остановки процесса."""
    # Поля обязательны для pydantic-settings, но приходят из окружения, а не из аргументов.
    settings = BotSettings()  # type: ignore[call-arg]
    load_state(settings.state_path, defaults=settings)
    bot = Bot(token=settings.bot_token.get_secret_value())
    llm = LLMClient(settings)
    dispatcher = Dispatcher()
    dispatcher.include_router(router)

    try:
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="Приветствие"),
                BotCommand(command="help", description="Справка"),
                BotCommand(command="settings", description="Настройки группы"),
                BotCommand(command="mute", description="Усыпить бота в группе"),
                BotCommand(command="unmute", description="Снять мут"),
            ]
        )
        await dispatcher.start_polling(bot, llm=llm, settings=settings)
    finally:
        await llm.aclose()
        await bot.session.close()


def main() -> None:
    """Точка входа консольной команды ``huefy-bot``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    asyncio.run(run())


if __name__ == "__main__":
    main()
