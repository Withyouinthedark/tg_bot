
import json
import logging
import random

from aiogram import Router, types, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.types import FSInputFile

from bot.keyboards.model_keyboard import get_generation_keyboard
from bot.utils.user_data import user_data_manager
from bot.services.generation import (
    GenerationRequest,
    generate_image_async,
    normalize_result,
    save_generation_results,
)
from bot.services.safety import check_image_safety
from bot.utils import user_locks
from config import AVAILABLE_MODELS, OUTPUT_METADATA_DIR

logger = logging.getLogger(__name__)
router = Router()


def parse_generation_command(text: str) -> tuple[str, dict]:
    """Парсит 'gen промпт [negative] // seed=.. steps=.. ...'."""
    low = text.lower()
    if low.startswith("/gen "):
        text = text[5:]
    elif low.startswith("/generate "):
        text = text[10:]
    elif low.startswith("gen "):
        text = text[4:]
    else:
        text = text.strip()

    negative_prompt = None
    if "[" in text and "]" in text:
        s, e = text.find("["), text.find("]")
        if s < e:
            negative_prompt = text[s + 1:e].strip()
            text = text[:s] + text[e + 1:]

    if " // " in text:
        prompt_part, params_part = text.split(" // ", 1)
        prompt = prompt_part.strip()
        params = {"negative_prompt": negative_prompt}
        for pair in params_part.split():
            if "=" not in pair:
                continue
            key, value = pair.split("=", 1)
            key = key.strip().lower()
            try:
                if key == "seed":
                    params["seed"] = int(value)
                elif key == "steps":
                    params["steps"] = int(value)
                elif key == "width":
                    params["width"] = int(value)
                elif key == "height":
                    params["height"] = int(value)
                elif key == "cfg":
                    params["cfg_scale"] = float(value)
            except ValueError:
                continue
    else:
        prompt = text.strip()
        params = {"negative_prompt": negative_prompt}

    return prompt.strip(), params


@router.message(Command("gen", "generate"))
async def cmd_generate(message: types.Message, image_generator):
    logger.info(f"Команда /gen от {message.from_user.id}")
    await handle_generation(message, message.text, image_generator)


@router.message(F.text & F.text.lower().startswith("gen"))
async def handle_gen_text(message: types.Message, image_generator):
    logger.info(f"Текстовая команда 'gen' от {message.from_user.id}")
    await handle_generation(message, message.text, image_generator)


async def handle_generation(message: types.Message, text: str,
                             image_generator):
    user_id = message.from_user.id

    if image_generator is None:
        await message.answer("❌ Генератор изображений не инициализирован")
        return

    current = user_locks.is_busy(user_id)
    if current is not None:
        await message.answer(
            user_locks.busy_message(current), parse_mode="HTML"
        )
        return

    try:
        prompt, params = parse_generation_command(text)
    except Exception as e:
        await message.answer(
            f"❌ Ошибка парсинга команды:\n<code>{e}</code>\n\n"
            f"<b>Формат:</b>\n<code>gen ваш промпт</code>\n"
            f"<code>gen промпт [негатив]</code>\n"
            f"<code>gen промпт // seed=123 steps=30</code>",
            parse_mode="HTML",
        )
        return

    if not prompt:
        await message.answer(
            "❌ Укажите промпт.\nПример: <code>/gen cosmic cat</code>",
            parse_mode="HTML",
        )
        return

    model_id = user_data_manager.get_user_model(user_id)
    loras_names = user_data_manager.get_user_loras(user_id)
    logger.info(f"user={user_id} model={model_id} loras={loras_names}")

    if model_id not in AVAILABLE_MODELS:
        await message.answer(
            f"❌ Модель '{model_id}' недоступна. Используйте /model.",
            parse_mode="HTML",
        )
        return

    req = GenerationRequest(prompt, model_id, user_id, params, loras_names)
    info = AVAILABLE_MODELS[model_id]
    status_msg = await message.answer(
        f"🚀 <b>Запускаю генерацию...</b>\n\n"
        f"📝 {prompt[:80]}{'...' if len(prompt) > 80 else ''}\n"
        f"🎨 {info['display_name']}\n🔢 {req.seed}\n🆔 {req.gen_id}\n\n"
        f"⏳ <i>30-60 секунд...</i>",
        parse_mode="HTML",
    )

    if not user_locks.acquire(user_id, "generation"):
        
        await message.answer(
            user_locks.busy_message("generation"), parse_mode="HTML"
        )
        return

    try:
        result = await generate_image_async(image_generator, req)
        image, metadata = normalize_result(result)
        await save_generation_results(req, image, metadata)
        user_data_manager.add_generation_record(
            user_id, req.gen_id, metadata
        )
        await send_generation_result(message, req, metadata)
    except Exception as e:
        logger.error(f"Ошибка генерации: {e}", exc_info=True)
        await status_msg.edit_text(
            f"❌ <b>Ошибка генерации:</b>\n<code>{e}</code>",
            parse_mode="HTML",
        )
    finally:
        user_locks.release(user_id)


async def send_generation_result(message: types.Message,
                                  request: GenerationRequest,
                                  metadata: dict):
    model_info = AVAILABLE_MODELS[request.model_id]
    temp_path = request.get_image_path()

    if not temp_path.exists():
        logger.error(f"Изображение не найдено: {temp_path}")
        await message.answer(
            "❌ Не удалось найти сгенерированное изображение."
        )
        return

    is_safe, score, _caption = await check_image_safety(temp_path)

    if not is_safe:
        logger.info(
            f"Изображение отклонено для {request.user_id}: {score:.3f}"
        )
        await message.answer(
            f"⚠️ <b>Внимание!</b>\n\n"
            f"Изображение не может быть показано "
            f"(возможно нарушение правил платформы).\n\n"
            f"📝 {request.prompt[:150]}\n"
            f"🎨 {model_info['display_name']}\n"
            f"🆔 <code>{request.gen_id}</code>",
            parse_mode="HTML",
            reply_markup=get_generation_keyboard(
                request.gen_id, request.prompt,
                request.model_id, request.seed,
            ),
        )
        return

    caption = (
        f"✅ <b>Генерация завершена!</b>\n\n"
        f"📝 <b>Промпт:</b> {request.prompt[:150]}\n"
        f"🎨 <b>Модель:</b> {model_info['display_name']}\n"
        f"🔢 <b>Сид:</b> "
        f"<code>{metadata.get('seed', request.seed)}</code>\n"
        f"🆔 <b>ID:</b> <code>{request.gen_id}</code>\n"
        f"📏 <b>Размер:</b> "
        f"{metadata.get('width', request.width or 'N/A')}×"
        f"{metadata.get('height', request.height or 'N/A')}\n"
        f"🔄 <b>Шаги:</b> "
        f"{metadata.get('steps', request.steps or 'N/A')}\n"
        f"⚖️ <b>CFG:</b> "
        f"{metadata.get('cfg_scale', request.cfg_scale or 'N/A')}"
    )

    try:
        await message.answer_photo(
            FSInputFile(temp_path),
            caption=caption,
            parse_mode="HTML",
            reply_markup=get_generation_keyboard(
                request.gen_id, request.prompt,
                request.model_id, request.seed,
            ),
        )
        logger.info(f"Результат отправлен пользователю {request.user_id}")
    except Exception as e:
        logger.error(f"Ошибка при отправке: {e}")
        await message.answer("❌ Ошибка при отправке изображения.")


@router.callback_query(F.data.startswith("regenerate_"))
async def handle_regenerate(callback: types.CallbackQuery, image_generator):
    if image_generator is None:
        await callback.answer("❌ Генератор не инициализирован",
                              show_alert=True)
        return

    gen_id = callback.data.replace("regenerate_", "")
    meta_path = OUTPUT_METADATA_DIR / f"{gen_id}.json"
    if not meta_path.exists():
        await callback.answer("❌ Запись не найдена", show_alert=True)
        return

    user_id = callback.from_user.id
    current = user_locks.is_busy(user_id)
    if current is not None:
        await callback.answer(
            "⏳ Дождитесь завершения текущей операции",
            show_alert=True,
        )
        return

    if not user_locks.acquire(user_id, "generation"):
        await callback.answer(
            "⏳ Дождитесь завершения текущей операции",
            show_alert=True,
        )
        return

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        new_seed = random.randint(0, 2 ** 32 - 1)
        req = GenerationRequest(
            prompt=metadata.get("original_prompt", ""),
            model_id=metadata.get("model", "juggernautXL_ragnarok"),
            user_id=user_id,
            params={
                "seed": new_seed,
                "steps": metadata.get("steps"),
                "width": metadata.get("width"),
                "height": metadata.get("height"),
                "cfg_scale": metadata.get("cfg_scale"),
                "negative_prompt": metadata.get("negative_prompt"),
            },
            loras_names=metadata.get("loras", []),
        )
        await callback.answer("🔄 Повторная генерация...")
        result = await generate_image_async(image_generator, req)
        image, new_meta = normalize_result(result)
        await save_generation_results(req, image, new_meta)
        await send_generation_result(callback.message, req, new_meta)
    except Exception as e:
        await callback.answer(f"❌ Ошибка: {e}", show_alert=True)
    finally:
        user_locks.release(user_id)


@router.callback_query(F.data.startswith("edit_"))
async def handle_edit_prompt(callback: types.CallbackQuery,
                             state: FSMContext):
    gen_id = callback.data.replace("edit_", "")
    await state.update_data(edit_gen_id=gen_id)
    await callback.message.answer(
        f"✏️ Редактирование промпта\nID: <code>{gen_id}</code>\n"
        f"Введите новый промпт (можно с // параметрами).",
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data.startswith("changemodel_"))
async def handle_change_model(callback: types.CallbackQuery):
    await callback.answer(
        "🎨 Используйте /model для выбора модели.", show_alert=True
    )


@router.callback_query(F.data.startswith("info_"))
async def handle_info(callback: types.CallbackQuery):
    gen_id = callback.data.replace("info_", "")
    meta_path = OUTPUT_METADATA_DIR / f"{gen_id}.json"
    if not meta_path.exists():
        await callback.answer("❌ Метаданные не найдены", show_alert=True)
        return
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        await callback.message.answer(
            f"ℹ️ <b>Информация о генерации</b>\n\n"
            f"🆔 <b>ID:</b> {m.get('id', 'N/A')}\n"
            f"📅 <b>Дата:</b> {str(m.get('timestamp', 'N/A'))[:19]}\n"
            f"🎨 <b>Модель:</b> "
            f"{m.get('model_display_name', m.get('model', 'N/A'))}\n"
            f"🔢 <b>Сид:</b> {m.get('seed', 'N/A')}\n"
            f"📏 <b>Размер:</b> "
            f"{m.get('width', 'N/A')}×{m.get('height', 'N/A')}\n"
            f"🔄 <b>Шаги:</b> {m.get('steps', 'N/A')}\n"
            f"⚖️ <b>CFG:</b> {m.get('cfg_scale', 'N/A')}",
            parse_mode="HTML",
        )
        await callback.answer()
    except Exception as e:
        await callback.answer(f"❌ Ошибка: {e}", show_alert=True)
