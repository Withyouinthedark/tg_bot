
import json
import sys
from pathlib import Path

from config import BASE_DIR, MODELS_DIR
from bot.storage.db import init_db, transaction
from bot.storage.lora_names import slugify_lora


def migrate_user_data(path: Path) -> int:
    if not path.exists():
        print(f"  user_data.json не найден ({path}) — пропуск")
        return 0
    data = json.loads(path.read_text(encoding="utf-8") or "{}")
    n = 0
    with transaction() as c:
        for uid_str, udata in data.items():
            uid = int(uid_str)
            c.execute(
                "INSERT INTO users(user_id, model, defaults) VALUES(?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET model=excluded.model",
                (uid, udata.get("model"),
                 json.dumps(udata.get("defaults", {}), ensure_ascii=False)),
            )
            for g in udata.get("generations", []):
                if not g.get("id"):
                    continue
                c.execute(
                    "INSERT OR IGNORE INTO generations"
                    "(id, user_id, prompt, model, ts) VALUES(?,?,?,?,?)",
                    (g["id"], uid, g.get("prompt"), g.get("model"),
                     g.get("timestamp")),
                )
            # Легаси: selected_loras хранил display_name с эмодзи.
            # Конвертируем тем же slugify, что и реестр LoRA.
            for raw in udata.get("selected_loras", []):
                c.execute(
                    "INSERT OR IGNORE INTO user_loras(user_id, lora_name) "
                    "VALUES(?,?)", (uid, slugify_lora(raw)),
                )
            n += 1
    print(f"  перенесено пользователей: {n}")
    return n


def migrate_loras(path: Path) -> int:
    if not path.exists():
        print(f"  loras_metadata.json не найден ({path}) — пропуск")
        return 0
    blob = json.loads(path.read_text(encoding="utf-8") or "{}")
    loras = blob.get("loras", [])
    if isinstance(loras, dict):  # код иногда хранил dict вместо list
        loras = list(loras.values())
    n = 0
    with transaction() as c:
        for l in loras:
            display = l.get("display_name") or l.get("name") or "lora"
            slug = slugify_lora(l.get("name") or display)
            c.execute(
                "INSERT INTO loras(name, display_name, owner_id, is_private, "
                " base_model, trigger_word, file_path, scale, description) "
                "VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET "
                " display_name=excluded.display_name",
                (slug, display, l.get("owner_id") or l.get("user_id"),
                 int(l.get("is_private", True)), l.get("base_model"),
                 l.get("trigger_word"), l.get("file_path"),
                 float(l.get("scale", 1.0)), l.get("description")),
            )
            n += 1
    print(f"  перенесено LoRA: {n}")
    return n


def main():
    print("Инициализация БД...")
    init_db()
    print("Миграция user_data.json...")
    migrate_user_data(BASE_DIR / "user_data.json")
    print("Миграция loras_metadata.json...")
    migrate_loras(MODELS_DIR / "loras_metadata.json")
    print("Готово.")


if __name__ == "__main__":
    sys.exit(main())
