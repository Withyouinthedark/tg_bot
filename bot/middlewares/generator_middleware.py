from typing import Any, Awaitable, Callable, Dict

from aiogram import BaseMiddleware
from aiogram.types import TelegramObject


class GeneratorMiddleware(BaseMiddleware):
    """Внедряет генератор изображений в хендлеры как image_generator."""

    def __init__(self, image_generator):
        super().__init__()
        self.image_generator = image_generator

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: Dict[str, Any],
    ) -> Any:
        data["image_generator"] = self.image_generator
        return await handler(event, data)
