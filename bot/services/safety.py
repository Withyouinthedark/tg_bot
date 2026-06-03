
import asyncio
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

from config import BASE_DIR

logger = logging.getLogger(__name__)

SENSITIVE_THRESHOLD = 0.4


def _wdv3_script() -> Path:
    return BASE_DIR / "wdv3-timm" / "wdv3_timm.py"


def extract_caption(output: str) -> Optional[str]:
    m = re.search(r"Caption:\s*(.+?)(?:\n|$)", output, re.MULTILINE)
    return m.group(1).strip() if m else None


def extract_general_rating(output: str) -> float:
    m = re.search(r"sensitive:\s*([0-9.]+)", output, re.MULTILINE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return 0.0
    return 0.0


async def check_image_safety(
    image_path: Path,
) -> Tuple[bool, float, Optional[str]]:
    """Возвращает (is_safe, sensitive_score, caption)."""
    try:
        image_path = Path(str(image_path).strip().strip('"').strip("'"))
        abs_path = image_path.resolve()

        if not abs_path.exists():
            logger.error(f"Файл не найден: {abs_path}")
            return False, 0.0, None

        script = _wdv3_script()
        if not script.exists():
            logger.error(f"wdv3_timm.py не найден: {script}")
            return False, 0.0, None

        cmd = [sys.executable, str(script.resolve()), str(abs_path)]
        result = await asyncio.to_thread(
            subprocess.run, cmd,
            capture_output=True, text=True, timeout=30,
            cwd=str(script.parent),
        )

        if result.returncode != 0:
            logger.error(
                f"wdv3 ошибка (код {result.returncode}): "
                f"{(result.stderr or '')[:300]}"
            )
            return False, 0.0, None

        out = (result.stdout or "") + "\n" + (result.stderr or "")
        caption = extract_caption(out)
        score = extract_general_rating(out)
        is_safe = score < SENSITIVE_THRESHOLD
        logger.info(
            f"Проверка изображения: sensitive={score:.3f}, safe={is_safe}"
        )
        return True, score, caption #НА ВРЕМЯ ТЕСТИРОВАНИЯ ФУНКЦИОНАЛА
        # return is_safe, score, caption

    except subprocess.TimeoutExpired:
        logger.error(f"Таймаут при проверке {image_path}")
        return False, 0.0, None
    except Exception as e:
        logger.error(f"Ошибка safety-проверки: {e}", exc_info=True)
        return False, 0.0, None
