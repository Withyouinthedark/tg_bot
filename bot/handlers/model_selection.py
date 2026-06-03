from aiogram import Router, types, F
from aiogram.filters import Command

from bot.keyboards.model_keyboard import get_models_keyboard
from bot.utils.user_data import user_data_manager
from config import AVAILABLE_MODELS

router = Router()


@router.message(Command("model"))
async def cmd_model(message: types.Message):
    user_id = message.from_user.id
    current_id = user_data_manager.get_user_model(user_id)

    if current_id in AVAILABLE_MODELS:
        cur = AVAILABLE_MODELS[current_id]
        description = cur["description"]
        display_name = cur["display_name"]
    else:
        description = "Неизвестная модель"
        display_name = current_id

    models_list = "\n".join(
        f"• {info['display_name']} - {info['description']}"
        for info in AVAILABLE_MODELS.values()
    )

    await message.answer(
        f"🎯 <b>Текущая модель:</b> {display_name}\n"
        f"📝 <b>Описание:</b> {description}\n\n"
        f"<b>Доступные модели:</b>\n{models_list}\n\n"
        f"Выберите новую модель:",
        reply_markup=get_models_keyboard(),
        parse_mode="HTML",
    )


@router.callback_query(F.data.startswith("model_"))
async def process_model_selection(callback: types.CallbackQuery):
    user_id = callback.from_user.id
    model_id = callback.data.replace("model_", "")

    if model_id not in AVAILABLE_MODELS:
        await callback.answer("❌ Эта модель недоступна", show_alert=True)
        return

    user_data_manager.set_user_model(user_id, model_id)
    info = AVAILABLE_MODELS[model_id]

    await callback.message.edit_text(
        f"✅ <b>Модель изменена!</b>\n\n"
        f"🎨 {info['display_name']}\n"
        f"📝 {info['description']}\n\n"
        f"Генерация: <code>gen ваш промпт</code>",
        parse_mode="HTML",
    )
    await callback.answer(f"Модель: {info['display_name']}")
