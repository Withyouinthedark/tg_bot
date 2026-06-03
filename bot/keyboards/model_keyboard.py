from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.utils.keyboard import InlineKeyboardBuilder

from config import AVAILABLE_MODELS


def get_models_keyboard() -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    for model_id, info in AVAILABLE_MODELS.items():
        builder.row(
            InlineKeyboardButton(
                text=info["display_name"],
                callback_data=f"model_{model_id}",
            )
        )
    return builder.as_markup()


def get_generation_keyboard(gen_id: str, prompt: str, model: str,
                            seed: int) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.row(
        InlineKeyboardButton(
            text="🔄 Сгенерировать заново",
            callback_data=f"regenerate_{gen_id}",
        )
    )
    builder.row(
        InlineKeyboardButton(
            text="✏️ Изменить промпт", callback_data=f"edit_{gen_id}"
        ),
        InlineKeyboardButton(
            text="🎨 Изменить модель",
            callback_data=f"changemodel_{gen_id}",
        ),
    )
    builder.row(
        InlineKeyboardButton(
            text="ℹ️ Информация", callback_data=f"info_{gen_id}"
        )
    )
    return builder.as_markup()
