import logging
from pathlib import Path
from typing import Any

import torch
from diffusers import (
    StableDiffusionXLPipeline,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
)
from diffusers.utils import logging as diffusers_logging

from generator.utils import (
    get_device,
    get_torch_dtype,
    clear_memory,
    ModelConfig,
)
from config import MODELS_DIR, PIPELINE_CONFIG

logger = logging.getLogger(__name__)
diffusers_logging.set_verbosity_error()


class PipelineManager:
    """Загрузка и управление диффузионными пайплайнами."""

    def __init__(self):
        self.device = get_device()
        self.torch_dtype = get_torch_dtype()
        self.loaded_pipelines = {}
        self.model_configs = {}
        logger.info(f"PipelineManager на устройстве: {self.device}")

    def register_model_config(self, model_id: str, config: ModelConfig):
        self.model_configs[model_id] = config

    def load_pipeline_from_safetensors(self, model_config: ModelConfig):
        model_path = MODELS_DIR / model_config.path
        if not model_path.exists():
            raise FileNotFoundError(
                f"Файл модели не найден: {model_path}"
            )
        logger.info(
            f"Загрузка {model_config.model_id} из {model_path}"
        )
        pipeline = self._load_sdxl_pipeline(model_path, model_config)
        return self._optimize_pipeline(pipeline)

    def _load_sdxl_pipeline(self, model_path: Path,
                            model_config: ModelConfig):
        return StableDiffusionXLPipeline.from_single_file(
            pretrained_model_link_or_path=str(model_path),
            torch_dtype=self.torch_dtype,
        )

    def _optimize_pipeline(self, pipeline):
        pipeline = pipeline.to(self.device)
        slicing = PIPELINE_CONFIG.get("attention_slicing", "auto")
        if slicing == "auto" and hasattr(
            pipeline, "enable_attention_slicing"
        ):
            pipeline.enable_attention_slicing()
        elif slicing == "enabled" and hasattr(
            pipeline, "enable_attention_slicing"
        ):
            pipeline.enable_attention_slicing(slice_size="auto")

        if PIPELINE_CONFIG.get("vae_slicing", False) and hasattr(
            pipeline, "enable_vae_slicing"
        ):
            pipeline.enable_vae_slicing()

        if PIPELINE_CONFIG.get("vae_tiling", False) and hasattr(
            pipeline, "enable_vae_tiling"
        ):
            pipeline.enable_vae_tiling()

        if PIPELINE_CONFIG.get("use_cpu_offload", False) and hasattr(
            pipeline, "enable_sequential_cpu_offload"
        ):
            pipeline.enable_sequential_cpu_offload()
        elif PIPELINE_CONFIG.get(
            "enable_model_cpu_offload", False
        ) and hasattr(pipeline, "enable_model_cpu_offload"):
            pipeline.enable_model_cpu_offload()

        if hasattr(pipeline, "scheduler"):
            self._set_scheduler(
                pipeline, PIPELINE_CONFIG.get("scheduler", "Karras")
            )
        return pipeline

    def _set_scheduler(self, pipeline, scheduler_name: str):
        if scheduler_name == "Euler":
            pipeline.scheduler = EulerDiscreteScheduler.from_config(
                pipeline.scheduler.config
            )
        elif scheduler_name == "DPM++ 2M Karras":
            pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                pipeline.scheduler.config, use_karras_sigmas=True
            )

    def get_pipeline(self, model_id: str) -> Any:
        if model_id not in self.loaded_pipelines:
            if model_id not in self.model_configs:
                raise ValueError(
                    f"Конфигурация для {model_id} не найдена"
                )
            model_config = self.model_configs[model_id]
            pipeline = self.load_pipeline_from_safetensors(model_config)
            self.loaded_pipelines[model_id] = {
                "pipeline": pipeline,
                "config": model_config,
            }
        return self.loaded_pipelines[model_id]["pipeline"]

    def unload_pipeline(self, model_id: str):
        if model_id in self.loaded_pipelines:
            del self.loaded_pipelines[model_id]
            clear_memory()
            logger.info(f"Модель {model_id} выгружена")

    def unload_all(self):
        self.loaded_pipelines.clear()
        clear_memory()
        logger.info("Все модели выгружены")

    def get_loaded_models(self) -> list:
        return list(self.loaded_pipelines.keys())
