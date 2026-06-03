import logging
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)


_busy: Dict[int, tuple] = {}

_MAX_LOCK_SECONDS = 1800  


def _expired(started_at: float) -> bool:
    return (time.time() - started_at) > _MAX_LOCK_SECONDS


def is_busy(user_id: int) -> Optional[str]:
    """Возвращает название текущей операции пользователя или None."""
    entry = _busy.get(user_id)
    if entry is None:
        return None
    operation, started_at = entry
    if _expired(started_at):
        logger.warning(
            f"Снимаю просроченную блокировку user={user_id} "
            f"({operation})"
        )
        _busy.pop(user_id, None)
        return None
    return operation


def acquire(user_id: int, operation: str) -> bool:
    """Пытается занять пользователя. False, если он уже занят."""
    if is_busy(user_id) is not None:
        return False
    _busy[user_id] = (operation, time.time())
    logger.info(f"Пользователь {user_id} занят: {operation}")
    return True


def release(user_id: int):
    """Снимает блокировку пользователя (всегда вызывать в finally)."""
    if _busy.pop(user_id, None) is not None:
        logger.info(f"Пользователь {user_id} свободен")


def busy_message(operation: str) -> str:
    """Текст отказа для занятого пользователя."""
    names = {
        "generation": "генерация изображения",
        "lora_training": "обучение LoRA",
    }
    human = names.get(operation, operation)
    return (
        f"⏳ <b>Подождите</b>\n\n"
        f"У вас уже выполняется операция: <b>{human}</b>.\n"
        f"Дождитесь её завершения, прежде чем запускать новую."
    )
