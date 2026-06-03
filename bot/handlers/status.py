
import logging

import psutil
from aiogram import Router, types
from aiogram.filters import Command

from config import OUTPUT_IMAGES_DIR, OUTPUT_METADATA_DIR, MODELS_DIR

logger = logging.getLogger(__name__)
router = Router()


def _folder_size(folder) -> int:
    total = 0
    if folder.exists():
        for p in folder.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    return total


@router.message(Command("status"))
async def cmd_status(message: types.Message, image_generator):
    try:
        cpu = psutil.cpu_percent(interval=1)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        loaded = []
        if hasattr(image_generator, "pipeline_manager"):
            loaded = image_generator.pipeline_manager.get_loaded_models()

        img_n = (len(list(OUTPUT_IMAGES_DIR.glob("*.png")))
                 if OUTPUT_IMAGES_DIR.exists() else 0)
        meta_n = (len(list(OUTPUT_METADATA_DIR.glob("*.json")))
                  if OUTPUT_METADATA_DIR.exists() else 0)

        models_gb = _folder_size(MODELS_DIR) / (1024 ** 3)
        out_gb = _folder_size(OUTPUT_IMAGES_DIR) / (1024 ** 3)

        await message.answer(
            "📊 <b>Статус системы</b>\n\n"
            f"💻 CPU: {cpu}%\n"
            f"🧠 RAM: {mem.percent}%\n"
            f"💾 Диск: {disk.percent}%\n\n"
            f"🎨 Загружено моделей: {len(loaded)}\n"
            f"📁 Изображений: {img_n}\n"
            f"📄 Метаданных: {meta_n}\n\n"
            f"📦 Модели: {models_gb:.2f} GB\n"
            f"🖼️ Архив: {out_gb:.2f} GB",
            parse_mode="HTML",
        )
    except Exception as e:
        await message.answer(f"❌ Ошибка при получении статуса: {e}")
