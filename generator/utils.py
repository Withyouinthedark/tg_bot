import gc
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from config import LORAS_DIR
logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_torch_dtype() -> torch.dtype:
    device = get_device()
    if device.type in ("cuda", "mps"):
        return torch.float16
    return torch.float32


def clear_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()


def validate_model_file(model_path: Path) -> bool:
    if not model_path.exists():
        logger.error(f"Файл модели не найден: {model_path}")
        return False
    if model_path.suffix not in (".safetensors", ".ckpt", ".pt", ".bin"):
        logger.warning(f"Неизвестный формат: {model_path.suffix}")
    return True


def parse_negative_prompt(prompt: str):
    if "[" in prompt and "]" in prompt:
        s, e = prompt.find("["), prompt.find("]")
        if s < e:
            return prompt[:s].strip(), prompt[s + 1:e].strip()
    return prompt, None


def calculate_batch_size(width: int, height: int,
                         device_type: str) -> int:
    total = width * height
    if device_type == "cuda":
        if total <= 512 * 512:
            return 4
        if total <= 768 * 768:
            return 2
        return 1
    return 1


class ModelConfig:
    def __init__(self, model_id: str, config: Dict[str, Any]):
        self.model_id = model_id
        self.path = Path(config.get("file", ""))
        self.display_name = config.get("display_name", model_id)
        self.description = config.get("description", "")
        self.default_positive = config.get("default_positive", "")
        self.default_negative = config.get("default_negative", "")
        self.default_styles = config.get("default_styles", [])
        self.default_steps = config.get("default_steps", 30)
        self.default_cfg = config.get("default_cfg", 7.0)
        self.default_sampler = config.get(
            "default_sampler", "DPM++ 2M Karras")
        self.default_scheduler = config.get("default_scheduler", "Karras")
        self.max_width = config.get("max_width", 2048)
        self.max_height = config.get("max_height", 2048)
        self.max_steps = config.get("max_steps", 100)

    def _resolve_path(self, lora: Dict[str, Any], lora_name: str) -> Optional[Path]:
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

            path = self._resolve_path(lora, lora_name)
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
        
    def enhance_prompt(self, user_prompt: str,
                       negative: Optional[str] = None, loras_names = None):
        if self.default_positive:
            enhanced = f"{self.default_positive}, {user_prompt}"
        else:
            enhanced = user_prompt
        if negative:
            final_negative = negative
        elif self.default_negative:
            final_negative = self.default_negative
        else:
            final_negative = ""

        for lora in loras_names:
            enhanced = enhanced + self.get_lora_metadata(lora)['trigger_word']

        return enhanced.strip(), final_negative.strip()
