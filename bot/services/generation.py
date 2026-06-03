import asyncio
import json
import logging
import random
import uuid
from datetime import datetime
from pathlib import Path

from config import OUTPUT_IMAGES_DIR, OUTPUT_METADATA_DIR

logger = logging.getLogger(__name__)


class GenerationRequest:
    """Параметры одного запроса на генерацию."""

    def __init__(self, prompt: str, model_id: str, user_id: int,
                 params: dict, loras_names: list):
        self.prompt = prompt
        self.model_id = model_id
        self.user_id = user_id
        self.loras_names = loras_names
        self.seed = params.get("seed", random.randint(0, 2 ** 32 - 1))
        self.steps = params.get("steps")
        self.width = params.get("width")
        self.height = params.get("height")
        self.cfg_scale = params.get("cfg_scale")
        self.negative_prompt = params.get("negative_prompt")
        self.gen_id = str(uuid.uuid4())[:8]
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "id": self.gen_id, "prompt": self.prompt,
            "model": self.model_id, "user_id": self.user_id,
            "seed": self.seed, "steps": self.steps,
            "width": self.width, "height": self.height,
            "cfg_scale": self.cfg_scale,
            "negative_prompt": self.negative_prompt,
            "timestamp": self.timestamp, "loras": self.loras_names,
        }

    def get_image_path(self) -> Path:
        return OUTPUT_IMAGES_DIR / f"{self.gen_id}.png"

    def get_metadata_path(self) -> Path:
        return OUTPUT_METADATA_DIR / f"{self.gen_id}.json"


async def generate_image_async(generator, request: GenerationRequest):
    """Запускает блокирующую генерацию в отдельном потоке."""
    def _run():
        logger.info(f"Запуск генерации {request.gen_id} в потоке")
        return generator.generate(
            prompt=request.prompt,
            model_id=request.model_id,
            loras=request.loras_names,
            seed=request.seed,
            negative_prompt=request.negative_prompt,
            steps=request.steps,
            width=request.width,
            height=request.height,
            cfg_scale=request.cfg_scale,
            batch_size=1,
        )

    return await asyncio.to_thread(_run)


def normalize_result(result):
    """Приводит результат генерации к (image, metadata)."""
    if isinstance(result, tuple):
        return result[0], result[1]
    if isinstance(result, list):
        return result[0], {}
    return result, {}


async def save_generation_results(request: GenerationRequest,
                                   image, metadata: dict):
    """Сохраняет изображение и метаданные на диск."""
    if isinstance(image, list):
        image = image[0]

    image_path = request.get_image_path()
    image.save(image_path, format="PNG", quality=95)
    logger.info(f"Изображение сохранено: {image_path}")

    meta_path = request.get_metadata_path()
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Метаданные сохранены: {meta_path}")
