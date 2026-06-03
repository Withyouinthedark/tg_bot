import json
import logging
import os
import random
import shutil
import string
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from config import AVAILABLE_MODELS, BASE_DIR

logger = logging.getLogger(__name__)

try:
    import re
except ImportError:  
    re = None


class CaptionGenerator:
    """Генератор подписей через wdv3_timm.py."""

    def __init__(self, wdv3_script_path: Path = None,
                 python_exe: str = None):
        if wdv3_script_path is None:
            wdv3_script_path = BASE_DIR / "wdv3-timm" / "wdv3_timm.py"
        self.wdv3_script_path = wdv3_script_path
        self.python_exe = python_exe or sys.executable
        if not self.wdv3_script_path.exists():
            raise FileNotFoundError(
                f"wdv3_timm.py не найден в {self.wdv3_script_path}"
            )

    def _extract_caption_from_output(self, output: str) -> str:
        m = re.search(r"Caption:\s*(.+?)(?:\n|$)", output, re.MULTILINE)
        if m:
            return re.sub(r"\s+", " ", m.group(1).strip())
        return ""

    def generate_caption(self, image_path: Path) -> str:
        try:
            abs_path = image_path.absolute()
            if not abs_path.exists():
                logger.error(f"Файл не найден: {abs_path}")
                return "a high quality image"
            result = subprocess.run(
                [self.python_exe, str(self.wdv3_script_path),
                 str(abs_path)],
                capture_output=True, text=True, timeout=30,
                cwd=str(self.wdv3_script_path.parent),
            )
            if result.returncode != 0:
                logger.error(
                    f"wdv3 ошибка ({result.returncode}): "
                    f"{result.stderr}"
                )
                return "a high quality image"
            out = (result.stdout or "") + "\n" + (result.stderr or "")
            caption = self._extract_caption_from_output(out)
            return caption or "a high quality image"
        except subprocess.TimeoutExpired:
            logger.error(f"Таймаут: {image_path}")
            return "a high quality image"
        except Exception as e:
            logger.error(f"Ошибка wdv3: {e}")
            return "a high quality image"

    def generate_detailed_caption(self, image_path: Path,
                                  instance_prompt: str,
                                  trigger_word: str) -> str:
        return f"{trigger_word}, {self.generate_caption(image_path)}"


class LoRATrainer:
    """Обучение LoRA моделей."""

    def __init__(self, base_dir: Path = None):
        self.base_dir = base_dir or BASE_DIR
        self.lora_dir = self.base_dir / "models" / "loras"
        self.requests_dir = self.base_dir / "lora_requests"
        self.train_data_dir = self.base_dir / "lora_train_data"
        self.logs_dir = self.base_dir / "logs"
        self.lora_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._caption_generator = None

    def _get_caption_generator(self):
        if self._caption_generator is None:
            self._caption_generator = CaptionGenerator()
        return self._caption_generator

    def _update_request_file(self, request: Dict[str, Any]):
        rf = self.requests_dir / f"request_{request['request_id']}.json"
        with open(rf, "w", encoding="utf-8") as f:
            json.dump(request, f, indent=2, ensure_ascii=False)

    def generate_trigger_word(self) -> str:
        from bot.storage.repositories import lora_repo

        def _rand():
            return "".join(random.choices(
                string.ascii_lowercase + string.digits, k=8))

        trigger = f"lora_{_rand()}"

        for _ in range(100):
            if not lora_repo.trigger_word_exists(trigger):
                return trigger
            trigger = f"lora_{_rand()}"
        return trigger

    def generate_instance_prompt(self, clean_name: str,
                                 description: str) -> str:
        d = description.lower()
        if any(w in d for w in ["портрет", "лицо", "portrait", "face"]):
            return f"a detailed portrait of {clean_name}, high quality"
        if any(w in d for w in ["пейзаж", "природ", "landscape",
                                "nature"]):
            return f"a beautiful landscape of {clean_name}"
        if any(w in d for w in ["стиль", "арт", "style", "art"]):
            return f"artwork in the style of {clean_name}"
        return f"a high quality image of {clean_name}"

    def get_adaptive_config(self, request: Dict[str, Any]) -> Dict:
        n = request["images_count"]
        config = {
            "resolution": 1024, "batch_size": 2, "epochs": 8,
            "learning_rate": 1e-4, "network_dim": 32,
            "network_alpha": 16
        }
        if n <= 15:
            config.update({"epochs": 10, "batch_size": 2,
                           "network_dim": 16, "network_alpha": 8})
        else:
            config.update({"epochs": 12, "batch_size": 1})
        return config

    def prepare_training_data(self, request: Dict[str, Any]) -> Path:
        train_folder = (
            self.train_data_dir
            / f"train_data_{request['folder_name']}"
        )
        trigger_word = request["trigger_word"]
        instance_prompt = request["instance_prompt"]
        caption_gen = self._get_caption_generator()
        for img_info in request["images"]:
            img_path = Path(img_info["path"])
            caption_file = img_path.with_suffix(".txt")
            caption = caption_gen.generate_detailed_caption(
                img_path, instance_prompt, trigger_word
            )
            caption_file.write_text(caption, encoding="utf-8")
            img_info["caption"] = caption
        self._update_request_file(request)
        return train_folder

    def _get_base_model_path(self, model_id: str) -> str:
        models_base = self.base_dir / "models"
        models_base.mkdir(parents=True, exist_ok=True)
        model_path = models_base / AVAILABLE_MODELS[model_id]["file"]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {model_path}"
            )
        return str(model_path)

    def _create_dataset_config(self, request: Dict[str, Any],
                               train_folder: Path) -> Path:
        config = request["training_config"]
        train_path = str(train_folder).replace("\\", "/")
        resolution = config.get("resolution", 1024)
        batch_size = config.get("batch_size", 1)
        epochs = config.get("epochs", 10)
        num_repeats =  config.get("num_repeats", epochs)

        toml = f"""[general]
    caption_extension = ".txt"
    shuffle_caption = false
    keep_tokens = 1
    caption_dropout_rate = 0.0
    caption_tag_dropout_rate = 0.0
    token_warmup_step = 0

    [[datasets]]
    resolution = [{resolution}, {resolution}]
    batch_size = {batch_size}
    enable_bucket = true
    bucket_reso_steps = 64
    min_bucket_reso = 512
    max_bucket_reso = 1536

    [[datasets.subsets]]
    image_dir = "{train_path}"
    class_tokens = "{request['trigger_word']}"
    num_repeats = {num_repeats}
    caption_extension = ".txt"
    is_reg = false
    shuffle_caption = false
    caption_dropout_rate = 0.0
    caption_tag_dropout_rate = 0.0
    """
        config_file = train_folder / "dataset.toml"
        config_file.write_text(
            "\n".join(line.lstrip() for line in toml.split("\n")),
            encoding="utf-8",
        )
        return config_file

    def _run_training(self, dataset_config: Path,
                      request: Dict[str, Any]) -> Path:
        config = request["training_config"]
        base_model = self._get_base_model_path(request["base_model"])
        output_name = f"lora_{request['request_id']}"
        lr = config.get("learning_rate", 1e-4)
        cmd = [
            sys.executable,
            str(self.base_dir / "kohya_ss"
                / "sdxl_train_network.py"),
            "--pretrained_model_name_or_path", base_model,
            "--dataset_config", str(dataset_config),
            "--output_dir", str(self.lora_dir),
            "--output_name", output_name,
            "--save_model_as", "safetensors",
            "--save_every_n_epochs", "10",
            "--network_module", "networks.lora",
            "--network_dim", str(config.get("network_dim", 32)),
            "--network_alpha", str(config.get("network_alpha", 16)),
            "--learning_rate", str(lr),
            "--unet_lr", str(lr),
            "--text_encoder_lr", str(lr / 2),
            "--optimizer_type", "Adafactor",
            "--lr_scheduler", "cosine_with_restarts",
            "--lr_warmup_steps", "0",
            "--max_train_epochs",
            str(config.get("epochs", 10)),
            "--mixed_precision", "bf16",
            "--gradient_checkpointing",
            "--logging_dir", str(self.logs_dir),
            "--log_prefix", f"lora_{request['request_id']}",
            "--train_batch_size",
            str(config.get("batch_size", 1)),
            "--resolution",
            str(config.get("resolution", 1024)),
            "--enable_bucket", "--sdpa",
            "--no_half_vae", "--cache_latents",
        ]
        cmd = [
    sys.executable,
    str(self.base_dir / "kohya_ss" / "sdxl_train_network.py"),
    "--pretrained_model_name_or_path", base_model,
    "--dataset_config", str(dataset_config),
    "--output_dir", str(self.lora_dir),
    "--output_name", output_name,
    "--save_model_as", "safetensors",
    "--network_module", "networks.lora",
    "--network_dim", str(config.get('network_dim', 16)),
    "--network_alpha", str(config.get('network_alpha', 8)),
    "--network_train_unet_only",                 
    "--learning_rate", str(config.get('learning_rate', 1e-4)),
    "--unet_lr", str(config.get('learning_rate', 1e-4)),
    "--optimizer_type", "AdamW8bit",
    "--lr_scheduler", "cosine",
    "--lr_warmup_steps", "100",
    "--max_train_epochs", str(config.get("epochs", 10)),
    "--mixed_precision", "bf16",
    "--save_precision", "bf16",
    "--logging_dir", str(self.logs_dir),
    "--log_prefix", f"lora_{request['request_id']}",
    "--train_batch_size", str(config.get("batch_size", 1)),
    "--resolution", str(config.get("resolution", 1024)),
    "--enable_bucket",
    "--sdpa",
    "--cache_latents",
    "--cache_latents_to_disk",
    "--cache_text_encoder_outputs",
    "--cache_text_encoder_outputs_to_disk",
    "--min_snr_gamma", "5",
    "--noise_offset", "0.0357",
    "--max_data_loader_n_workers", "2",
    "--persistent_data_loader_workers",
    "--seed", "42",
    "--gradient_checkpointing",
]
        log_file = self.logs_dir / f"lora_{request['request_id']}.log"
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        kohya_script = Path(cmd[1])
        rid = request["request_id"]


        logger.info(
            f"[LoRA {rid}] Старт обучения. "
            f"kohya={kohya_script} | модель={base_model} | "
            f"датасет={dataset_config} | лог={log_file}"
        )

        with open(log_file, "w", encoding="utf-8") as f:
            def _log(msg: str):
                f.write(msg + "\n")
                f.flush()

            _log("=" * 60)
            _log(f"GenRatio LoRA training — request {rid}")
            _log(f"display_name : {request.get('display_name')}")
            _log(f"base_model   : {base_model}")
            _log(f"kohya_script : {kohya_script}")
            _log(f"cwd          : {self.base_dir}")
            _log(f"dataset_cfg  : {dataset_config}")
            _log("--- COMMAND ---")
            _log(" ".join(cmd))
            try:
                _log("--- dataset.toml ---")
                _log(Path(dataset_config).read_text(encoding="utf-8"))
            except Exception as e:
                _log(f"[не смог прочитать dataset.toml: {e}]")

            if not kohya_script.exists():
                msg = (
                    f"kohya-скрипт не найден: {kohya_script}. "
                    f"Проверьте, что kohya_ss установлен в {self.base_dir}."
                )
                _log(f"[FATAL] {msg}")
                logger.error(f"[LoRA {rid}] {msg}")
                raise FileNotFoundError(msg)

            if not Path(base_model).exists():
                msg = f"базовая модель не найдена: {base_model}"
                _log(f"[FATAL] {msg}")
                logger.error(f"[LoRA {rid}] {msg}")
                raise FileNotFoundError(msg)

            _log("--- TRAINING OUTPUT ---")


            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True,
                    encoding="utf-8", errors="replace",
                    cwd=str(self.base_dir), env=env,
                )
            except Exception as e:
                msg = f"Не удалось запустить процесс kohya: {e}"
                _log(f"[FATAL] {msg}")
                logger.error(f"[LoRA {rid}] {msg}", exc_info=True)
                raise RuntimeError(msg) from e

            last_lines = []
            for line in proc.stdout:
                f.write(line)
                f.flush()
                stripped = line.rstrip()
                if stripped:
                    logger.info(f"[LoRA {rid}] {stripped}")
                last_lines.append(stripped)
                if len(last_lines) > 15:
                    last_lines.pop(0)
            proc.wait()

            if proc.returncode != 0:
                tail = "\n".join(last_lines).strip()
                _log(
                    f"[FATAL] kohya завершился с кодом "
                    f"{proc.returncode}"
                )
                logger.error(
                    f"[LoRA {rid}] Обучение упало "
                    f"(код {proc.returncode}). "
                    f"Полный лог: {log_file}\n"
                    f"--- последние строки вывода ---\n{tail}"
                )
                raise RuntimeError(
                    f"Обучение провалилось (код {proc.returncode}). "
                    f"Лог: {log_file}. "
                    f"Последнее: {tail[-300:] if tail else 'пусто'}"
                )
        lora_file = self.lora_dir / f"{output_name}.safetensors"
        if not lora_file.exists():
            lora_file = (
                self.lora_dir / f"{output_name}_last.safetensors"
            )
        if not lora_file.exists():
            raise FileNotFoundError("LoRA файл не найден")
        target = (
            self.lora_dir
            / f"{request['folder_name']}_"
              f"{request['request_id']}.safetensors"
        )
        shutil.move(str(lora_file), str(target))
        return target

    def train_lora(self, request_file: Path) -> Dict[str, Any]:
        with open(request_file, "r", encoding="utf-8") as f:
            request = json.load(f)
        rid = request.get("request_id", "?")
        stage = "init"
        try:
            stage = "generate_trigger_word"
            request["trigger_word"] = self.generate_trigger_word()
            stage = "generate_instance_prompt"
            request["instance_prompt"] = (
                self.generate_instance_prompt(
                    request["clean_name"], request["description"]
                )
            )
            stage = "get_adaptive_config"
            request["training_config"] = self.get_adaptive_config(
                request
            )
            stage = "prepare_training_data (капшининг wdv3)"
            train_folder = self.prepare_training_data(request)
            stage = "create_dataset_config"
            dataset_config = self._create_dataset_config(
                request, train_folder
            )
            request["status"] = "training"
            self._update_request_file(request)
            stage = "run_training (kohya)"
            lora_path = self._run_training(dataset_config, request)
            stage = "register_lora"
            request["status"] = "completed"
            request["training_completed"] = (
                datetime.now().isoformat()
            )
            request["lora_path"] = str(lora_path)
            self._register_lora(request, lora_path)
            self._update_request_file(request)
            logger.info(
                f"[LoRA {rid}] ✅ Обучение завершено: "
                f"{request['display_name']}"
            )
            return request
        except Exception as e:

            logger.error(
                f"[LoRA {rid}] ❌ Падение на этапе '{stage}': "
                f"{type(e).__name__}: {e}",
                exc_info=True,
            )
            request["status"] = "failed"
            request["error"] = f"[{stage}] {type(e).__name__}: {e}"
            self._update_request_file(request)
            raise

    def _register_lora(self, request: Dict[str, Any],
                       lora_path: Path):
        """Регистрирует LoRA в SQLite-реестре (правка 1.11)."""
        try:
            from bot.storage.repositories import lora_repo
            lora_repo.upsert(
                display_name=request["display_name"],
                owner_id=request["user_id"],
                is_private=request.get("is_private", True),
                base_model=request["base_model"],
                trigger_word=request.get("trigger_word"),
                file_path=str(lora_path),
                scale=request.get("scale", 1.0),
                description=request.get("description"),
            )
            logger.info(
                f"LoRA зарегистрирована в реестре: "
                f"{request['display_name']}"
            )
        except Exception as e:
            logger.error(f"Не удалось зарегистрировать LoRA: {e}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=str, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    trainer = LoRATrainer()
    rf = Path(args.request)
    if rf.exists():
        trainer.train_lora(rf)
    else:
        logger.error(f"Request file not found: {args.request}")


if __name__ == "__main__":
    main()
