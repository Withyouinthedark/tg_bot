from aiogram import Router, types
from aiogram.filters import Command

from bot.utils.user_data import user_data_manager

router = Router()


@router.message(Command("start"))
async def cmd_start(message: types.Message):
    """Обработчик команды /start."""
    welcome_text = (
        "🎨 Добро пожаловать в бота для генерации изображений!\n\n"
        "📝 Основные команды:\n"
        "/start - показать это сообщение\n"
        "/help - помощь по использованию\n"
        "/model - выбрать модель для генерации\n"
        "/create_lora - создать новую LoRA\n"
        "/lora - выбрать LoRA адаптеры\n"
        "/my_loras - мои LoRA (управление)\n\n"
        "🚀 Быстрая генерация:\n"
        "Просто напишите 'gen [ваш промпт]' или '/gen [промпт]'\n\n"
        "Пример: gen picture, cosmic cat"
    )

    await message.answer(welcome_text)


@router.message(Command("help"))
async def cmd_help(message: types.Message):
    """Обработчик команды /help."""
    help_text = (
        "📖 Помощь по использованию бота\n\n"
        "Используйте команду /model чтобы выбрать модель,\n"
        "а затем пишите 'gen ваш промпт' для генерации."
    )

    await message.answer(help_text)
