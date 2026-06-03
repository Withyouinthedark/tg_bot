
import logging

from aiogram import Router, types, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder

from bot.utils.user_data import user_data_manager
from bot.storage.repositories import lora_repo

logger = logging.getLogger(__name__)
router = Router()


class LoraStates(StatesGroup):
    selecting = State()
    my_loras = State()


def get_model_display_name(model_id: str) -> str:
    from config import AVAILABLE_MODELS
    if model_id in AVAILABLE_MODELS:
        return AVAILABLE_MODELS[model_id]["display_name"]
    return model_id


def build_loras_keyboard(loras, selected, page, items_per_page=5,
                         is_my_loras=False) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    start = page * items_per_page
    end = min(start + items_per_page, len(loras))

    for lora in loras[start:end]:
        name = lora["name"]
        display = lora["display_name"]
        is_selected = name in selected
        status = "✅ " if is_selected else "⬜ "
        if is_my_loras:
            icon = "🔒" if lora.get("is_private", 1) else "🌍"
            text = f"{status}{icon} {display}"
        else:
            text = f"{status}{display}"
        builder.button(text=text, callback_data=f"lora_toggle_{name}")
        builder.button(text="ℹ️", callback_data=f"lora_info_{name}")
        builder.adjust(2)

    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton(
            text="◀ Назад", callback_data=f"lora_page_{page - 1}"))
    if end < len(loras):
        nav.append(InlineKeyboardButton(
            text="Вперед ▶", callback_data=f"lora_page_{page + 1}"))
    if nav:
        builder.row(*nav)

    builder.row(
        InlineKeyboardButton(text="✅ Применить",
                             callback_data="lora_apply"),
        InlineKeyboardButton(text="🗑 Очистить",
                             callback_data="lora_clear_all"),
    )
    if is_my_loras:
        builder.row(
            InlineKeyboardButton(text="🌍 Публичные",
                                 callback_data="go_to_public_loras"),
            InlineKeyboardButton(text="❌ Закрыть",
                                 callback_data="lora_cancel"),
        )
    else:
        builder.row(
            InlineKeyboardButton(text="📁 Мои LoRA",
                                 callback_data="go_to_my_loras"),
            InlineKeyboardButton(text="❌ Закрыть",
                                 callback_data="lora_cancel"),
        )
    return builder.as_markup()


@router.message(Command("lora"))
async def cmd_lora(message: types.Message, state: FSMContext):
    user_id = message.from_user.id
    model = user_data_manager.get_user_model(user_id)
    available = lora_repo.available_for_user(model, user_id)

    if not available:
        await message.answer(
            f"❌ Нет доступных LoRA для модели <code>{model}</code>.\n"
            f"Смените модель (/model) или создайте свою (/create_lora).",
            parse_mode="HTML",
        )
        return

    selected = user_data_manager.get_user_loras(user_id)
    await state.update_data(
        available_loras=available, selected_loras=list(selected),
        current_page=0, is_my_loras=False,
    )
    await state.set_state(LoraStates.selecting)
    await message.answer(
        f"🎯 <b>Выбор LoRA</b>\n\n"
        f"📌 Модель: {get_model_display_name(model)}\n"
        f"📦 Доступно: {len(available)}\n"
        f"✅ Выбрано: {len(selected)}",
        reply_markup=build_loras_keyboard(available, selected, 0),
        parse_mode="HTML",
    )


@router.message(Command("my_loras"))
async def cmd_my_loras(message: types.Message, state: FSMContext):
    user_id = message.from_user.id
    owned = lora_repo.owned_by(user_id)
    if not owned:
        await message.answer(
            "📭 У вас нет созданных LoRA. Создайте: /create_lora",
            parse_mode="HTML",
        )
        return

    selected = user_data_manager.get_user_loras(user_id)
    await state.update_data(
        available_loras=owned, selected_loras=list(selected),
        current_page=0, is_my_loras=True,
    )
    await state.set_state(LoraStates.my_loras)
    pub = len([l for l in owned if not l.get("is_private", 1)])
    priv = len(owned) - pub
    await message.answer(
        f"📁 <b>Мои LoRA</b>\n\n"
        f"📦 Всего: {len(owned)}\n🌍 Публичных: {pub}\n"
        f"🔒 Приватных: {priv}\n✅ Выбрано: {len(selected)}",
        reply_markup=build_loras_keyboard(
            owned, selected, 0, is_my_loras=True),
        parse_mode="HTML",
    )


@router.callback_query(LoraStates.selecting,
                       F.data.startswith("lora_page_"))
async def handle_lora_page(callback: types.CallbackQuery,
                           state: FSMContext):
    page = int(callback.data.replace("lora_page_", ""))
    data = await state.get_data()
    await state.update_data(current_page=page)
    await callback.message.edit_reply_markup(
        reply_markup=build_loras_keyboard(
            data["available_loras"], data["selected_loras"], page)
    )
    await callback.answer()


@router.callback_query(LoraStates.my_loras,
                       F.data.startswith("lora_page_"))
async def handle_my_lora_page(callback: types.CallbackQuery,
                              state: FSMContext):
    page = int(callback.data.replace("lora_page_", ""))
    data = await state.get_data()
    await state.update_data(current_page=page)
    await callback.message.edit_reply_markup(
        reply_markup=build_loras_keyboard(
            data["available_loras"], data["selected_loras"], page,
            is_my_loras=True)
    )
    await callback.answer()


@router.callback_query(F.data.startswith("lora_toggle_"))
async def handle_lora_toggle(callback: types.CallbackQuery,
                             state: FSMContext):
    name = callback.data.replace("lora_toggle_", "")
    data = await state.get_data()
    selected = data.get("selected_loras", [])
    page = data.get("current_page", 0)
    is_my = data.get("is_my_loras", False)

    if name in selected:
        selected.remove(name)
        action = "❌ удалена"
    else:
        selected.append(name)
        action = "✅ добавлена"

    await state.update_data(selected_loras=selected)
    await callback.message.edit_reply_markup(
        reply_markup=build_loras_keyboard(
            data["available_loras"], selected, page, is_my_loras=is_my)
    )
    await callback.answer(f"LoRA {action}")


@router.callback_query(F.data.startswith("lora_info_"))
async def handle_lora_info(callback: types.CallbackQuery):
    name = callback.data.replace("lora_info_", "")
    lora = lora_repo.get(name)
    if not lora:
        await callback.answer("Информация не найдена", show_alert=True)
        return

    user_id = callback.from_user.id
    is_owner = lora.get("owner_id") == user_id
    is_private = bool(lora.get("is_private", 1))

    builder = InlineKeyboardBuilder()
    selected = user_data_manager.get_user_loras(user_id)
    if name in selected:
        builder.button(text="❌ Убрать",
                       callback_data=f"lora_toggle_{name}")
    else:
        builder.button(text="✅ Добавить",
                       callback_data=f"lora_toggle_{name}")
    if is_owner:
        if is_private:
            builder.button(text="🔓 Сделать публичной",
                           callback_data=f"lora_make_public_{name}")
        else:
            builder.button(text="🔒 Сделать приватной",
                           callback_data=f"lora_make_private_{name}")
    builder.button(text="🔙 Назад", callback_data="lora_back_to_list")

    await callback.message.answer(
        f"📋 <b>{lora['display_name']}</b>\n\n"
        f"📝 {lora.get('description') or '—'}\n"
        f"⚡ Сила: {lora.get('scale', 1.0)}\n"
        f"🔒 {'Приватная' if is_private else 'Публичная'}\n"
        f"🎯 Модель: {lora.get('base_model', 'unknown')}",
        reply_markup=builder.as_markup(),
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == "lora_apply")
async def handle_lora_apply(callback: types.CallbackQuery,
                            state: FSMContext):
    data = await state.get_data()
    selected = data.get("selected_loras", [])
    user_data_manager.set_user_loras(callback.from_user.id, selected)
    await callback.message.edit_text(
        f"✅ <b>Сохранено!</b>\nАктивных адаптеров: {len(selected)}",
        parse_mode="HTML",
    )
    await state.clear()
    await callback.answer()


@router.callback_query(F.data == "lora_clear_all")
async def handle_lora_clear_all(callback: types.CallbackQuery,
                                state: FSMContext):
    data = await state.get_data()
    page = data.get("current_page", 0)
    is_my = data.get("is_my_loras", False)
    await state.update_data(selected_loras=[])
    await callback.message.edit_reply_markup(
        reply_markup=build_loras_keyboard(
            data["available_loras"], [], page, is_my_loras=is_my)
    )
    await callback.answer("Все LoRA отключены")


@router.callback_query(F.data == "lora_cancel")
async def handle_lora_cancel(callback: types.CallbackQuery,
                             state: FSMContext):
    await callback.message.delete()
    await state.clear()
    await callback.answer("Отменено")


@router.callback_query(F.data == "go_to_my_loras")
async def go_to_my_loras(callback: types.CallbackQuery,
                         state: FSMContext):
    user_id = callback.from_user.id
    owned = lora_repo.owned_by(user_id)
    if not owned:
        await callback.answer("У вас нет LoRA", show_alert=True)
        return
    selected = user_data_manager.get_user_loras(user_id)
    await state.update_data(
        available_loras=owned, selected_loras=list(selected),
        current_page=0, is_my_loras=True,
    )
    await state.set_state(LoraStates.my_loras)
    await callback.message.edit_text(
        f"📁 <b>Мои LoRA</b>\n\n📦 Всего: {len(owned)}\n"
        f"✅ Выбрано: {len(selected)}",
        reply_markup=build_loras_keyboard(
            owned, selected, 0, is_my_loras=True),
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == "go_to_public_loras")
async def go_to_public_loras(callback: types.CallbackQuery,
                             state: FSMContext):
    user_id = callback.from_user.id
    model = user_data_manager.get_user_model(user_id)
    available = lora_repo.available_for_user(model, user_id)
    selected = user_data_manager.get_user_loras(user_id)
    await state.update_data(
        available_loras=available, selected_loras=list(selected),
        current_page=0, is_my_loras=False,
    )
    await state.set_state(LoraStates.selecting)
    await callback.message.edit_text(
        f"🎯 <b>Выбор LoRA</b>\n\n"
        f"📌 Модель: {get_model_display_name(model)}\n"
        f"📦 Доступно: {len(available)}\n✅ Выбрано: {len(selected)}",
        reply_markup=build_loras_keyboard(available, selected, 0),
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == "lora_back_to_list")
async def lora_back_to_list(callback: types.CallbackQuery,
                            state: FSMContext):
    if (await state.get_state()) == LoraStates.my_loras.state:
        await go_to_my_loras(callback, state)
    else:
        await go_to_public_loras(callback, state)


@router.callback_query(F.data.startswith("lora_make_public_"))
async def make_lora_public(callback: types.CallbackQuery,
                           state: FSMContext):
    name = callback.data.replace("lora_make_public_", "")
    if lora_repo.set_privacy(name, False, callback.from_user.id):
        await callback.answer("✅ Теперь публичная!", show_alert=True)
        await go_to_my_loras(callback, state)
    else:
        await callback.answer("❌ Вы не владелец", show_alert=True)


@router.callback_query(F.data.startswith("lora_make_private_"))
async def make_lora_private(callback: types.CallbackQuery,
                            state: FSMContext):
    name = callback.data.replace("lora_make_private_", "")
    if lora_repo.set_privacy(name, True, callback.from_user.id):
        await callback.answer("🔒 Теперь приватная!", show_alert=True)
        await go_to_my_loras(callback, state)
    else:
        await callback.answer("❌ Вы не владелец", show_alert=True)
