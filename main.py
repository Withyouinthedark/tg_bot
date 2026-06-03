
import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.memory import MemoryStorage

from bot.middlewares import GeneratorMiddleware
from bot.handlers import routers_list
from bot.storage.db import init_db
from config import BOT_TOKEN
from generator.core import ImageGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("bot.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


async def main():
    logger.info("🤖 ЗАПУСК БОТА")

    init_db() 

    logger.info("📦 Инициализация генератора...")
    image_generator = ImageGenerator()

    bot = Bot(token=BOT_TOKEN)
    await bot.delete_webhook(drop_pending_updates=True)

    dp = Dispatcher(storage=MemoryStorage())

    middleware = GeneratorMiddleware(image_generator)
    dp.message.middleware(middleware)
    dp.callback_query.middleware(middleware)

    for router in routers_list:
        dp.include_router(router)

    logger.info("✅ Бот запущен")
    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()
        image_generator.cleanup()
        logger.info("Ресурсы очищены")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Принудительная остановка")
