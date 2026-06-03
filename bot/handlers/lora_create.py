import asyncio
import json
import logging
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from aiogram import Router, types, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup

from config import AVAILABLE_MODELS, BASE_DIR
from bot.utils import user_locks

logger = logging.getLogger(__name__)
router = Router()

LORA_TRAIN_DIR = BASE_DIR / "lora_train_data"
LORA_REQUESTS_DIR = BASE_DIR / "lora_requests"
LORA_TRAIN_DIR.mkdir(exist_ok=True, parents=True)
LORA_REQUESTS_DIR.mkdir(exist_ok=True, parents=True)


class LoraCreateStates(StatesGroup):
    waiting_for_name = State()
    waiting_for_description = State()
    waiting_for_model = State()
    waiting_for_images = State()
    confirming = State()


album_buffer: Dict[str, List[types.Message]] = {}


_training_tasks: set = set()


def extract_emoji_and_name(text: str) -> tuple:
    emoji_pattern = re.compile(r"^[\U00010000-\U0010FFFF]", flags=re.UNICODE)
    text = text.strip()
    if text and emoji_pattern.match(text[0]):
        return text[0], text[1:].strip()
    return None, text


@router.message(Command("create_lora"))
async def cmd_create_lora(message: types.Message, state: FSMContext):
    current = user_locks.is_busy(message.from_user.id)
    if current is not None:
        await message.answer(
            user_locks.busy_message(current), parse_mode="HTML"
        )
        return

    await message.answer(
        "🎨 <b>Создание LoRA</b>\n\n"
        "<b>Шаг 1 из 4:</b> придумайте название.\n"
        "Формат: <code>[эмодзи] Название</code>\n"
        "Пример: 🐱 Мой кот",
        parse_mode="HTML",
    )
    await state.set_state(LoraCreateStates.waiting_for_name)


@router.message(Command("cancel"))
async def cmd_cancel_create_lora(message: types.Message,
                                 state: FSMContext):
    if await state.get_state() is None:
        await message.answer("❌ Нет активного процесса создания LoRA.")
        return
    user_id = message.from_user.id
    temp = LORA_TRAIN_DIR / f"temp_{user_id}"
    if temp.exists():
        shutil.rmtree(temp)
    for key in list(album_buffer.keys()):
        if any(m.from_user.id == user_id for m in album_buffer[key]):
            del album_buffer[key]
    await state.clear()
    await message.answer("❌ Создание LoRA отменено. Заново: /create_lora")


@router.message(LoraCreateStates.waiting_for_name, F.text)
async def process_lora_name(message: types.Message, state: FSMContext):
    name_input = message.text.strip()
    if not name_input:
        await message.answer("❌ Название не может быть пустым.")
        return
    emoji, clean_name = extract_emoji_and_name(name_input)
    if not emoji:
        await message.answer(
            "❌ Название должно начинаться с эмодзи. Пример: 🐱 Мой кот"
        )
        return
    if not clean_name:
        await message.answer("❌ Введите текст после эмодзи.")
        return

    folder_name = clean_name.lower().replace(" ", "_")
    if (LORA_TRAIN_DIR / f"train_data_{folder_name}").exists():
        await message.answer("❌ LoRA с таким названием уже существует.")
        return

    await state.update_data(user_data={
        "display_name": f"{emoji} {clean_name}",
        "emoji": emoji,
        "clean_name": clean_name,
        "folder_name": folder_name,
    })
    await message.answer(
        f"✅ Название: {emoji} {clean_name}\n\n"
        f"<b>Шаг 2 из 4:</b> напишите описание (что делает LoRA).",
        parse_mode="HTML",
    )
    await state.set_state(LoraCreateStates.waiting_for_description)


@router.message(LoraCreateStates.waiting_for_description, F.text)
async def process_lora_description(message: types.Message,
                                   state: FSMContext):
    description = message.text.strip()
    if len(description) < 10:
        await message.answer("❌ Описание слишком короткое (мин. 10).")
        return
    await state.update_data(description=description)
    models = "\n".join(
        f"• {i['display_name']} — <code>{mid}</code>"
        for mid, i in AVAILABLE_MODELS.items()
    )
    await message.answer(
        f"✅ Описание сохранено\n\n"
        f"<b>Шаг 3 из 4:</b> выберите базовую модель.\n{models}\n\n"
        f"Введите ID модели:",
        parse_mode="HTML",
    )
    await state.set_state(LoraCreateStates.waiting_for_model)


@router.message(LoraCreateStates.waiting_for_model, F.text)
async def process_lora_model(message: types.Message, state: FSMContext):
    model_input = message.text.strip()
    if model_input not in AVAILABLE_MODELS:
        ids = "\n".join(f"• <code>{m}</code>" for m in AVAILABLE_MODELS)
        await message.answer(
            f"❌ Модель не найдена.\n{ids}", parse_mode="HTML"
        )
        return
    await state.update_data(base_model=model_input)
    await message.answer(
        f"✅ Модель: {AVAILABLE_MODELS[model_input]['display_name']}\n\n"
        f"<b>Шаг 4 из 4:</b> загрузите 3-20 изображений, затем /done",
        parse_mode="HTML",
    )
    await state.set_state(LoraCreateStates.waiting_for_images)
    await state.update_data(images=[])


@router.message(LoraCreateStates.waiting_for_images, Command("done"))
async def process_lora_done(message: types.Message, state: FSMContext):
    data = await state.get_data()
    images = data.get("images", [])
    user_data = data.get("user_data", {})
    description = data.get("description", "")
    base_model = data.get("base_model", "")

    if len(images) < 3:
        await message.answer(
            f"❌ Недостаточно изображений: {len(images)}/3."
        )
        return

    await message.answer(
        f"📋 <b>Проверьте данные</b>\n\n"
        f"🎨 {user_data['display_name']}\n"
        f"📝 {description[:100]}\n"
        f"🎯 {AVAILABLE_MODELS[base_model]['display_name']}\n"
        f"🖼️ {len(images)} изображений\n\n"
        f"/confirm — создать, /cancel — отмена",
        parse_mode="HTML",
    )
    await state.set_state(LoraCreateStates.confirming)


@router.message(LoraCreateStates.waiting_for_images, F.photo)
async def handle_photo(message: types.Message, state: FSMContext):
    media_group_id = message.media_group_id
    if not media_group_id:
        await process_single_photo(message, state)
        return
    if media_group_id not in album_buffer:
        album_buffer[media_group_id] = []
        asyncio.create_task(process_album(media_group_id, state))
    album_buffer[media_group_id].append(message)
    if len(album_buffer[media_group_id]) == 1:
        await message.answer("📸 Обрабатываю альбом, подождите...")


async def process_album(media_group_id: str, state: FSMContext):
    await asyncio.sleep(2)
    if media_group_id not in album_buffer:
        return
    messages = album_buffer[media_group_id]
    if not messages:
        del album_buffer[media_group_id]
        return

    first = messages[0]
    user_id = first.from_user.id
    data = await state.get_data()
    images = data.get("images", [])
    start_index = len(images)

    temp = LORA_TRAIN_DIR / f"temp_{user_id}"
    temp.mkdir(exist_ok=True)
    bot = first.bot
    processed = 0

    for idx, msg in enumerate(messages):
        if not msg.photo:
            continue
        photo = msg.photo[-1]
        fname = f"img_{start_index + idx + 1:03d}.jpg"
        fpath = temp / fname
        try:
            f = await bot.get_file(photo.file_id)
            await bot.download_file(f.file_path, str(fpath))
            images.append({"file_id": photo.file_id,
                           "file_name": fname,
                           "local_path": str(fpath)})
            processed += 1
        except Exception as e:
            logger.error(f"Ошибка загрузки фото из альбома: {e}")

    await state.update_data(images=images)
    await first.answer(
        f"✅ Загружено {processed} из альбома. Всего: {len(images)}.\n"
        f"Ещё или /done (мин. 3)."
    )
    del album_buffer[media_group_id]


async def process_single_photo(message: types.Message,
                                state: FSMContext):
    user_id = message.from_user.id
    data = await state.get_data()
    images = data.get("images", [])
    photo = message.photo[-1]
    fname = f"img_{len(images) + 1:03d}.jpg"
    temp = LORA_TRAIN_DIR / f"temp_{user_id}"
    temp.mkdir(exist_ok=True)
    bot = message.bot
    f = await bot.get_file(photo.file_id)
    fpath = temp / fname
    await bot.download_file(f.file_path, str(fpath))
    images.append({"file_id": photo.file_id, "file_name": fname,
                   "local_path": str(fpath)})
    await state.update_data(images=images)
    await message.answer(
        f"✅ Изображение {len(images)} загружено. Ещё или /done."
    )


@router.message(LoraCreateStates.waiting_for_images, F.document)
async def process_lora_images_document(message: types.Message,
                                        state: FSMContext):
    user_id = message.from_user.id
    data = await state.get_data()
    images = data.get("images", [])
    doc = message.document
    if not doc.mime_type or not doc.mime_type.startswith("image/"):
        await message.answer("❌ Отправьте изображение JPG/PNG.")
        return
    ext = doc.mime_type.split("/")[-1]
    fname = f"img_{len(images) + 1:03d}.{ext}"
    temp = LORA_TRAIN_DIR / f"temp_{user_id}"
    temp.mkdir(exist_ok=True)
    bot = message.bot
    f = await bot.get_file(doc.file_id)
    fpath = temp / fname
    await bot.download_file(f.file_path, str(fpath))
    images.append({"file_id": doc.file_id, "file_name": fname,
                   "local_path": str(fpath)})
    await state.update_data(images=images)
    await message.answer(
        f"✅ Изображение {len(images)} загружено. Ещё или /done."
    )


@router.message(LoraCreateStates.confirming, Command("confirm"))
async def process_lora_confirm(message: types.Message,
                               state: FSMContext):
    user_id = message.from_user.id
    data = await state.get_data()
    user_data = data.get("user_data", {})
    description = data.get("description", "")
    base_model = data.get("base_model", "")
    images = data.get("images", [])

    request_id = str(uuid.uuid4())[:8]
    train_folder = LORA_TRAIN_DIR / f"train_data_{user_data['folder_name']}"
    train_folder.mkdir(exist_ok=True)

    imported = []
    for i, img in enumerate(images):
        src = Path(img["local_path"])
        dst_name = f"img_{i + 1:03d}{src.suffix}"
        dst = train_folder / dst_name
        shutil.copy2(src, dst)
        imported.append({"original_name": img["file_name"],
                         "saved_name": dst_name, "path": str(dst)})

    lora_metadata = {
        "request_id": request_id,
        "status": "pending",
        "created_at": datetime.now().isoformat(),
        "user_id": user_id,
        "user_name": message.from_user.username
        or message.from_user.full_name,
        "display_name": user_data["display_name"],
        "emoji": user_data["emoji"],
        "clean_name": user_data["clean_name"],
        "folder_name": user_data["folder_name"],
        "description": description,
        "base_model": base_model,
        "base_model_display": AVAILABLE_MODELS[base_model]["display_name"],
        "images_count": len(imported),
        "images": imported,
    }

    request_file = LORA_REQUESTS_DIR / f"request_{request_id}.json"
    with open(request_file, "w", encoding="utf-8") as f:
        json.dump(lora_metadata, f, indent=2, ensure_ascii=False)

    temp = LORA_TRAIN_DIR / f"temp_{user_id}"
    if temp.exists():
        shutil.rmtree(temp)
    for key in list(album_buffer.keys()):
        if any(m.from_user.id == user_id for m in album_buffer[key]):
            del album_buffer[key]

    await state.clear()

    if not user_locks.acquire(user_id, "lora_training"):
        await message.answer(
            user_locks.busy_message(
                user_locks.is_busy(user_id) or "lora_training"
            ),
            parse_mode="HTML",
        )
        return

    await message.answer(
        f"✅ <b>Запрос на создание LoRA принят!</b>\n\n"
        f"🎨 {user_data['display_name']}\n"
        f"🆔 <code>{request_id}</code>\n"
        f"🖼️ {len(imported)} изображений\n\n"
        f"🔄 Обучение запускается. Это может занять время.\n"
        f"Я пришлю сообщение, когда LoRA будет готова.\n"
        f"Статус: <code>/lora_status {request_id}</code>",
        parse_mode="HTML",
    )
    logger.info(f"Создан запрос LoRA {request_id} от {user_id}")

    bot = message.bot
    chat_id = message.chat.id

    async def run_training_async():
        try:
            from generator.lora_trainer import LoRATrainer

            trainer = LoRATrainer()
            await asyncio.to_thread(trainer.train_lora, request_file)

            await bot.send_message(
                chat_id,
                f"✅ <b>LoRA готова!</b>\n\n"
                f"🎨 {user_data['display_name']}\n"
                f"🆔 <code>{request_id}</code>\n\n"
                f"Выбрать её: /lora",
                parse_mode="HTML",
            )
            logger.info(f"Обучение LoRA {request_id} завершено")
        except Exception as e:
            logger.error(
                f"Ошибка обучения LoRA {request_id}: {e}",
                exc_info=True,
            )

            reason = str(e).strip() or "неизвестная ошибка"
            if len(reason) > 400:
                reason = reason[:400] + "…"
            try:
                await bot.send_message(
                    chat_id,
                    f"❌ <b>Не удалось обучить LoRA</b>\n\n"
                    f"🆔 <code>{request_id}</code>\n\n"
                    f"<b>Причина:</b>\n<code>{reason}</code>\n\n"
                    f"Полный лог сохранён на сервере "
                    f"(<code>logs/lora_{request_id}.log</code>).\n"
                    f"Можно попробовать ещё раз: /create_lora",
                    parse_mode="HTML",
                )
            except Exception as notify_err:
                logger.error(
                    f"Не удалось уведомить об ошибке: {notify_err}"
                )
        finally:
            user_locks.release(user_id)
            _training_tasks.discard(task)


    task = asyncio.create_task(run_training_async())
    _training_tasks.add(task)


@router.message(LoraCreateStates.confirming, Command("cancel"))
async def process_lora_cancel_confirm(message: types.Message,
                                      state: FSMContext):
    user_id = message.from_user.id
    temp = LORA_TRAIN_DIR / f"temp_{user_id}"
    if temp.exists():
        shutil.rmtree(temp)
    await state.clear()
    await message.answer("❌ Создание LoRA отменено.")


@router.message(Command("lora_status"))
async def cmd_lora_status(message: types.Message):
    args = message.text.split()
    if len(args) < 2:
        await message.answer(
            "Использование: <code>/lora_status ID</code>",
            parse_mode="HTML",
        )
        return
    request_file = LORA_REQUESTS_DIR / f"request_{args[1]}.json"
    if not request_file.exists():
        await message.answer(f"❌ Запрос {args[1]} не найден.")
        return
    try:
        with open(request_file, "r", encoding="utf-8") as f:
            d = json.load(f)
        emoji = {"pending": "⏳", "training": "🔄",
                 "completed": "✅", "failed": "❌"}
        st = d.get("status", "pending")
        await message.answer(
            f"{emoji.get(st, '❓')} <b>{d['display_name']}</b>\n"
            f"🆔 <code>{args[1]}</code>\n"
            f"📊 {st}\n🖼️ {d['images_count']}\n"
            f"🎯 {d['base_model_display']}",
            parse_mode="HTML",
        )
    except Exception as e:
        await message.answer(f"❌ Ошибка чтения статуса: {e}")


@router.message(Command("list_lora_requests"))
async def cmd_list_lora_requests(message: types.Message):
    user_id = message.from_user.id
    requests = []
    for rf in LORA_REQUESTS_DIR.glob("request_*.json"):
        try:
            with open(rf, "r", encoding="utf-8") as f:
                d = json.load(f)
            if d.get("user_id") == user_id:
                requests.append(d)
        except Exception:
            continue
    if not requests:
        await message.answer("📭 Нет запросов. Создайте: /create_lora")
        return
    requests.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    resp = "📋 <b>Ваши запросы</b>\n\n"
    for r in requests[:10]:
        resp += (f"• {r['display_name']} "
                 f"(<code>{r['request_id']}</code>) — "
                 f"{r.get('status', 'pending')}\n")
    await message.answer(resp, parse_mode="HTML")
