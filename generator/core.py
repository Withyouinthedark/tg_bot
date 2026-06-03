import logging
from typing import Optional, Tuple, Dict, Any

import torch
from PIL import Image

from generator.pipeline_manager import PipelineManager
from generator.utils import ModelConfig, parse_negative_prompt
from config import DEFAULT_GENERATION_CONFIG, AVAILABLE_MODELS, MODELS_DIR

logger = logging.getLogger(__name__)


class ImageGenerator:
    """Основной класс для генерации изображений."""

    def __init__(self):
        self.pipeline_manager = PipelineManager()
        self.model_configs = {}
        self._init_model_configs()
        logger.info("ImageGenerator инициализирован")

    def _init_model_configs(self):
        for model_id, config_data in AVAILABLE_MODELS.items():
            model_config = ModelConfig(model_id, config_data)
            self.model_configs[model_id] = model_config
            self.pipeline_manager.register_model_config(model_id, model_config)

    def generate(
        self,
        prompt: str,
        model_id: str,
        loras: list = None,
        seed: Optional[int] = None,
        negative_prompt: Optional[str] = None,
        steps: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        sampler: Optional[str] = None,
        batch_size: int = 1,
        **kwargs,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """Генерирует изображение по промпту. Возвращает (image, metadata)."""
        loras_names = loras or []

        if model_id not in self.model_configs:
            raise ValueError(f"Модель {model_id} не найдена")

        model_config = self.model_configs[model_id]

        parsed_prompt, parsed_negative = parse_negative_prompt(prompt)
        final_negative = negative_prompt if negative_prompt else parsed_negative

        enhanced_prompt, enhanced_negative = model_config.enhance_prompt(
            parsed_prompt, final_negative, loras_names
        )

        gen_params = self._prepare_generation_parameters(
            model_config, seed, steps, width, height, cfg_scale,
            sampler, batch_size,
        )

        self._validate_parameters(gen_params, model_config)

        image = self._generate_image(
            model_id, loras_names, enhanced_prompt, enhanced_negative,
            **gen_params,
        )

        metadata = self._create_metadata(
            prompt=prompt,
            enhanced_prompt=enhanced_prompt,
            negative_prompt=enhanced_negative,
            loras_names=loras_names,
            model_id=model_id,
            model_config=model_config,
            **gen_params,
        )

        return image, metadata

    def _prepare_generation_parameters(
        self,
        model_config: ModelConfig,
        seed: Optional[int],
        steps: Optional[int],
        width: Optional[int],
        height: Optional[int],
        cfg_scale: Optional[float],
        sampler: Optional[str],
        batch_size: int,
    ) -> Dict[str, Any]:
        if seed is None:
            seed = torch.randint(0, 2 ** 32 - 1, (1,)).item()

        return {
            "seed": seed,
            "steps": steps or model_config.default_steps
            or DEFAULT_GENERATION_CONFIG["steps"],
            "width": width or DEFAULT_GENERATION_CONFIG["width"],
            "height": height or DEFAULT_GENERATION_CONFIG["height"],
            "cfg_scale": cfg_scale or model_config.default_cfg
            or DEFAULT_GENERATION_CONFIG["cfg_scale"],
            "sampler": sampler or model_config.default_sampler
            or DEFAULT_GENERATION_CONFIG["sampler"],
            "batch_size": batch_size,
            "generator": torch.Generator(
                device=self.pipeline_manager.device
            ).manual_seed(seed),
        }

    def _validate_parameters(
        self, params: Dict[str, Any], model_config: ModelConfig
    ):
        if params["width"] > model_config.max_width:
            params["width"] = model_config.max_width
            logger.warning(f"Ширина уменьшена до {model_config.max_width}")

        if params["height"] > model_config.max_height:
            params["height"] = model_config.max_height
            logger.warning(f"Высота уменьшена до {model_config.max_height}")

        if params["steps"] > model_config.max_steps:
            params["steps"] = model_config.max_steps
            logger.warning(
                f"Количество шагов уменьшено до {model_config.max_steps}"
            )

        aspect_ratio = params["width"] / params["height"]
        if aspect_ratio > 4 or aspect_ratio < 0.25:
            logger.warning(
                f"Экстремальное соотношение сторон: {aspect_ratio:.2f}"
            )

    def _generate_image(
        self,
        model_id: str,
        loras_names: list,
        prompt: str,
        negative_prompt: str,
        seed: int,
        steps: int,
        width: int,
        height: int,
        cfg_scale: float,
        sampler: str,
        batch_size: int,
        generator: torch.Generator,
    ) -> Image.Image:
        """Выполняет генерацию изображения с восстановлением при OOM."""
        logger.info(
            f"Начало генерации: {model_id}, seed={seed}, "
            f"steps={steps}, size={width}x{height}"
        )

        try:
            pipeline = self.pipeline_manager.get_pipeline(model_id)

            if loras_names:
                self.add_loras_to_pipeline(pipeline, loras_names)

            with torch.autocast(
                "cuda" if torch.cuda.is_available() else "cpu"
            ):
                result = pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    cross_attention_kwargs={"scale": 1},
                    width=width,
                    height=height,
                    guidance_scale=cfg_scale,
                    num_images_per_prompt=batch_size,
                    generator=generator,
                    output_type="pil",
                )

            if batch_size > 1 and isinstance(result.images, list):
                image = result.images[0]
            else:
                image = result.images

            logger.info("Генерация завершена успешно")
            return image

        except torch.cuda.OutOfMemoryError:
            logger.error("Недостаточно памяти GPU")
            self.pipeline_manager.unload_all()
            torch.cuda.empty_cache()

            if batch_size > 1:
                logger.info("Пробую с batch_size=1")
                return self._generate_image(
                    model_id=model_id,
                    loras_names=loras_names,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    steps=steps,
                    width=width,
                    height=height,
                    cfg_scale=cfg_scale,
                    sampler=sampler,
                    batch_size=1,
                    generator=generator,
                )
            else:
                new_width = width // 2
                new_height = height // 2
                logger.info(
                    f"Пробую с размером {new_width}x{new_height}"
                )
                return self._generate_image(
                    model_id=model_id,
                    loras_names=loras_names,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    steps=steps,
                    width=new_width,
                    height=new_height,
                    cfg_scale=cfg_scale,
                    sampler=sampler,
                    batch_size=1,
                    generator=generator,
                )

        except Exception as e:
            logger.error(f"Ошибка при генерации: {e}")
            raise

    def _create_metadata(
        self,
        prompt: str,
        enhanced_prompt: str,
        negative_prompt: str,
        model_id: str,
        loras_names: list,
        model_config: ModelConfig,
        **gen_params,
    ) -> Dict[str, Any]:
        from datetime import datetime

        return {
            "original_prompt": prompt,
            "enhanced_prompt": enhanced_prompt,
            "negative_prompt": negative_prompt,
            "model": model_id,
            "loras_names": loras_names,
            "model_display_name": model_config.display_name,
            "seed": gen_params.get("seed"),
            "steps": gen_params.get("steps"),
            "width": gen_params.get("width"),
            "height": gen_params.get("height"),
            "cfg_scale": gen_params.get("cfg_scale"),
            "sampler": gen_params.get("sampler"),
            "batch_size": gen_params.get("batch_size"),
            "timestamp": datetime.now().isoformat(),
            "generator": "diffusers",
            "version": "1.0",
        }

    def get_model_info(self, model_id: str) -> Dict[str, Any]:
        if model_id not in self.model_configs:
            raise ValueError(f"Модель {model_id} не найдена")

        config = self.model_configs[model_id]
        model_path = MODELS_DIR / config.path

        return {
            "id": model_id,
            "display_name": config.display_name,
            "description": config.description,
            "file": str(config.path),
            "file_exists": model_path.exists(),
            "file_size": model_path.stat().st_size
            if model_path.exists() else 0,
            "default_steps": config.default_steps,
            "default_cfg": config.default_cfg,
            "default_sampler": config.default_sampler,
            "max_width": config.max_width,
            "max_height": config.max_height,
            "max_steps": config.max_steps,
            "is_loaded": model_id in self.pipeline_manager.loaded_pipelines,
        }

    def get_available_models(self) -> list:
        return list(self.model_configs.keys())

    def cleanup(self):
        self.pipeline_manager.unload_all()
        logger.info("Ресурсы очищены")

    def get_lora_metadata(self, lora_name: str) -> Optional[Dict[str, Any]]:
        from generator.adding_loras import (
            get_lora_metadata as _get_lora_metadata,
        )
        return _get_lora_metadata(self, lora_name)

    def add_loras_to_pipeline(self, pipeline, loras: list) -> bool:
        from generator.adding_loras import (
            add_loras_to_pipeline as _add_loras,
        )
        return _add_loras(self, pipeline, loras)

    def list_available_loras(self) -> list:
        from generator.adding_loras import (
            list_available_loras as _list_loras,
        )
        return _list_loras(self)
