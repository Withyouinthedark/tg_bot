import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LORAS_DIR = MODELS_DIR / "loras"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUT_IMAGES_DIR = OUTPUTS_DIR / "images"
OUTPUT_METADATA_DIR = OUTPUTS_DIR / "metadata"
TEMP_DIR = BASE_DIR / "temp"
DATA_DIR = BASE_DIR / "data"  


for directory in (MODELS_DIR, LORAS_DIR, OUTPUT_IMAGES_DIR,
                   OUTPUT_METADATA_DIR, TEMP_DIR, DATA_DIR):
    directory.mkdir(exist_ok=True, parents=True)


load_dotenv(BASE_DIR / "config.env")

BOT_TOKEN = os.getenv("BOT_TOKEN")
if not BOT_TOKEN:
    raise ValueError(
        "BOT_TOKEN не найден. Скопируйте .env.example -> config.env "
        "и впишите токен, либо задайте переменную окружения BOT_TOKEN."
    )


DB_PATH = Path(os.getenv("GENRATIO_DB_PATH", DATA_DIR / "genratio.db"))

_admin_env = os.getenv("ADMIN_IDS", "876139690")
ADMIN_IDS = [int(x) for x in _admin_env.replace(" ", "").split(",") if x]


AVAILABLE_MODELS = {
    "juggernautXL_ragnarok": {
        "file": "juggernautXL_ragnarokBy.safetensors",
        "display_name": "⚡ Juggernaut XL Ragnarok",
        "description": "Универсальная модель с высокой детализацией",
        "default_positive": "masterpiece, best quality, high quality, detailed, sharp focus, cinematic lighting",
        "default_negative": "worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, ugly, boring, sketch, lacklustre, repetitive, cropped",
        "default_styles": ["highly detailed", "intricate details", "cinematic"],
        "default_steps": 30,
        "default_cfg": 7.0,
        "default_sampler": "DPM++ 2M Karras",
        "default_scheduler": "Karras",
        "max_width": 1024,
        "max_height": 1024,
        "max_steps": 50,
    },
    "dreamshaperXL_lightning": {
        "file": "dreamshaperXL_lightningDPMSDE.safetensors",
        "display_name": "💭 DreamShaper XL Lightning",
        "description": "Lightning модель - быстрая генерация с малым числом шагов",
        "default_positive": "masterpiece, best quality, high quality, detailed, vibrant colors, sharp focus",
        "default_negative": "worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, blurry, ugly, boring, sketch",
        "default_styles": [],
        "default_steps": 8,
        "default_cfg": 2.0,
        "default_sampler": "DPM++ SDE Karras",
        "default_scheduler": "Karras",
        "max_width": 1024,
        "max_height": 1024,
        "max_steps": 20,
        "notes": "Lightning версия - 4-8 шагов достаточно для хорошего результата",
    },
    "animagineXL40_v4Opt": {
        "file": "animagineXL40_v4Opt.safetensors",
        "display_name": "🎭 Animagine XL v4.0 Optimized",
        "description": "Специализированная аниме-модель, оптимизированная версия",
        "default_positive": "high quality, high score, great score, absurdres",
        "default_negative": "lowres, bad anatomy, bad hands, text, error, missing finger, extra digits, fewer digits, cropped, worst quality, low quality, low score, bad score, average score, signature, watermark, username, blurry",
        "default_styles": [],
        "default_steps": 28,
        "default_cfg": 6.0,
        "default_sampler": "Euler",
        "default_scheduler": "Euler",
        "max_width": 896,
        "max_height": 1152,
        "max_steps": 50,
        "notes": "Специализирована на аниме/манга стиле. Избегайте realistic в промптах",
    },
}


DEFAULT_GENERATION_CONFIG = {
    "steps": 30,
    "width": 896,
    "height": 1152,
    "cfg_scale": 7.0,
    "sampler": "DPM++ 2M Karras",
    "scheduler": "Karras",
    "batch_size": 1,
}

PIPELINE_CONFIG = {
    "use_xformers": True,
    "use_cpu_offload": False,
    "use_sequential_cpu_offload": False,
    "enable_model_cpu_offload": False,
    "attention_slicing": "auto",
    "vae_slicing": True,
    "torch_dtype": "float16",
}
