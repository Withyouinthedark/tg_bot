import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

from config import LORAS_DIR

logger = logging.getLogger(__name__)


def _resolve_path(lora: Dict[str, Any], lora_name: str) -> Optional[Path]:
    fp = lora.get("file_path")
    if fp:
        p = Path(fp)
        if not p.is_absolute():
            p = LORAS_DIR.parent.parent / fp
        if p.exists():
            return p
    fallback = LORAS_DIR / f"{lora_name}.safetensors"
    return fallback if fallback.exists() else None


def get_lora_metadata(self, lora_name: str) -> Optional[Dict[str, Any]]:
    """Метаданные LoRA по слагу name из SQLite-реестра."""
    try:
        from bot.storage.repositories import lora_repo

        lora = lora_repo.get(lora_name)
        if not lora:
            logger.warning(
                f"LoRA '{lora_name}' не найдена в реестре (SQLite)"
            )
            return None

        path = _resolve_path(lora, lora_name)
        lora = dict(lora)
        lora["path"] = str(path) if path else None
        if path is None:
            logger.warning(
                f"Файл LoRA '{lora_name}' не найден на диске"
            )
        return lora

    except Exception as e:
        logger.error(f"Ошибка получения метаданных LoRA: {e}")
        return None


def add_loras_to_pipeline(self, pipeline, loras: List[str]) -> bool:
    """Добавление LoRA к пайплайну."""
    if not loras:
        return True

    if not hasattr(pipeline, "load_lora_weights"):
        logger.warning("Пайплайн не поддерживает LoRA загрузку")
        return False

    success_count = 0

    for lora_name in loras:
        try:
            lora_metadata = get_lora_metadata(self, lora_name)

            if not lora_metadata:
                logger.warning(
                    f"Метаданные для LoRA '{lora_name}' не найдены, "
                    f"пропускаем"
                )
                continue

            if not lora_metadata.get("path"):
                logger.warning(
                    f"Файл LoRA '{lora_name}' не найден, пропускаем"
                )
                continue

            lora_path = Path(lora_metadata["path"])

            adapter_scale = lora_metadata.get("scale", 0.8)
            if adapter_scale is None:
                adapter_scale = 0.8

            adapter_name = lora_metadata.get(
                "adapter_name", lora_name
            )

            logger.info(
                f"Загрузка LoRA: {lora_name} (scale: {adapter_scale})"
            )

            try:
                pipeline.load_lora_weights(
                    pretrained_model_name_or_path_or_dict=str(lora_path),
                    adapter_name=adapter_name,
                )
                pipeline.set_adapters(
                    [adapter_name], adapter_weights=[1.2]
                )
                logger.info(f"LoRA '{lora_name}' успешно загружена")
                success_count += 1

            except Exception as e:
                logger.warning(f"Стандартная загрузка не удалась: {e}")
                try:
                    from safetensors.torch import load_file

                    lora_state_dict = load_file(str(lora_path))
                    pipeline.load_lora_weights(
                        lora_state_dict, adapter_name=adapter_name
                    )
                    pipeline.set_adapters(
                        [adapter_name], adapter_weights=[adapter_scale]
                    )
                    logger.info(
                        f"LoRA '{lora_name}' загружена прямым методом"
                    )
                    success_count += 1
                except Exception as e2:
                    logger.error(
                        f"Не удалось загрузить LoRA '{lora_name}': {e2}"
                    )

        except Exception as e:
            logger.error(
                f"Ошибка при загрузке LoRA '{lora_name}': {e}"
            )

    logger.info(f"Загружено LoRA: {success_count}/{len(loras)}")
    return success_count > 0


def unload_loras_from_pipeline(
    self, pipeline, loras: Optional[List[str]] = None
):
    """Выгрузка LoRA из пайплайна."""
    if not hasattr(pipeline, "unload_lora_weights"):
        logger.warning("Пайплайн не поддерживает выгрузку LoRA")
        return

    try:
        if loras is None:
            pipeline.unload_lora_weights()
            logger.info("Все LoRA выгружены из пайплайна")
        else:
            for lora_name in loras:
                lora_metadata = get_lora_metadata(self, lora_name)
                if lora_metadata:
                    adapter_name = lora_metadata.get(
                        "adapter_name", lora_name
                    )
                    pipeline.delete_adapters([adapter_name])
                    logger.info(f"LoRA '{lora_name}' выгружена")
    except Exception as e:
        logger.error(f"Ошибка при выгрузке LoRA: {e}")


def list_available_loras(self) -> List[Dict[str, Any]]:
    """Список всех LoRA из SQLite-реестра."""
    try:
        from bot.storage.db import get_connection

        rows = get_connection().execute(
            "SELECT * FROM loras"
        ).fetchall()

        result = []
        for row in rows:
            lora = dict(row)
            path = _resolve_path(lora, lora["name"])
            lora["file_exists"] = path is not None
            if path is not None:
                lora["path"] = str(path)
                lora["size_gb"] = path.stat().st_size / (1024 ** 3)
            result.append(lora)
        return result

    except Exception as e:
        logger.error(f"Ошибка получения списка LoRA: {e}")
        return []
