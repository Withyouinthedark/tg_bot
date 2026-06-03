
import json
from typing import Any, Dict, List, Optional

from bot.storage.db import get_connection, transaction
from bot.storage.lora_names import slugify_lora

DEFAULT_MODEL = "juggernautXL_ragnarok"


class UserRepo:
    """Настройки пользователей, история генераций, выбранные LoRA."""

    def get_model(self, user_id: int) -> str:
        row = get_connection().execute(
            "SELECT model FROM users WHERE user_id=?", (user_id,)
        ).fetchone()
        return row["model"] if row and row["model"] else DEFAULT_MODEL

    def set_model(self, user_id: int, model: str):
        with transaction() as c:
            c.execute(
                "INSERT INTO users(user_id, model) VALUES(?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET model=excluded.model",
                (user_id, model),
            )

    def get_defaults(self, user_id: int) -> Dict[str, Any]:
        row = get_connection().execute(
            "SELECT defaults FROM users WHERE user_id=?", (user_id,)
        ).fetchone()
        if row and row["defaults"]:
            return json.loads(row["defaults"])
        return {}

    def set_defaults(self, user_id: int, defaults: Dict[str, Any]):
        with transaction() as c:
            c.execute(
                "INSERT INTO users(user_id, defaults) VALUES(?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET defaults=excluded.defaults",
                (user_id, json.dumps(defaults, ensure_ascii=False)),
            )

    def add_generation(self, user_id: int, gen_id: str,
                        metadata: Dict[str, Any]):
        with transaction() as c:
            c.execute("INSERT OR IGNORE INTO users(user_id) VALUES(?)",
                      (user_id,))
            c.execute(
                "INSERT OR REPLACE INTO generations"
                "(id, user_id, prompt, model, ts) VALUES(?,?,?,?,?)",
                (gen_id, user_id, metadata.get("prompt"),
                 metadata.get("model"), metadata.get("timestamp")),
            )

    def get_generations(self, user_id: int, limit: int = 10) -> List[Dict]:
        rows = get_connection().execute(
            "SELECT id, prompt, model, ts FROM generations "
            "WHERE user_id=? ORDER BY ts DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


    def get_selected_loras(self, user_id: int) -> List[str]:
        rows = get_connection().execute(
            "SELECT lora_name FROM user_loras WHERE user_id=?", (user_id,)
        ).fetchall()
        return [r["lora_name"] for r in rows]

    def set_selected_loras(self, user_id: int, loras: List[str]):
        with transaction() as c:
            c.execute("DELETE FROM user_loras WHERE user_id=?", (user_id,))
            c.executemany(
                "INSERT OR IGNORE INTO user_loras(user_id, lora_name) "
                "VALUES(?,?)",
                [(user_id, name) for name in loras],
            )

    def add_selected_lora(self, user_id: int, lora_name: str):
        with transaction() as c:
            c.execute(
                "INSERT OR IGNORE INTO user_loras(user_id, lora_name) "
                "VALUES(?,?)", (user_id, lora_name),
            )

    def remove_selected_lora(self, user_id: int, lora_name: str):
        with transaction() as c:
            c.execute(
                "DELETE FROM user_loras WHERE user_id=? AND lora_name=?",
                (user_id, lora_name),
            )

    def clear_selected_loras(self, user_id: int):
        with transaction() as c:
            c.execute("DELETE FROM user_loras WHERE user_id=?", (user_id,))


class LoraRepo:
    """Реестр LoRA с владельцами и видимостью (правка 1.11)."""

    def upsert(self, *, display_name: str, owner_id: int,
               is_private: bool = True, base_model: str = None,
               trigger_word: str = None, file_path: str = None,
               scale: float = 1.0, description: str = None,
               name: str = None) -> str:
        slug = name or slugify_lora(display_name)
        with transaction() as c:
            c.execute(
                "INSERT INTO loras(name, display_name, owner_id, is_private, "
                " base_model, trigger_word, file_path, scale, description) "
                "VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET "
                " display_name=excluded.display_name, "
                " owner_id=excluded.owner_id, "
                " is_private=excluded.is_private, "
                " base_model=excluded.base_model, "
                " trigger_word=excluded.trigger_word, "
                " file_path=excluded.file_path, "
                " scale=excluded.scale, "
                " description=excluded.description",
                (slug, display_name, owner_id, int(is_private), base_model,
                 trigger_word, file_path, scale, description),
            )
        return slug

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        row = get_connection().execute(
            "SELECT * FROM loras WHERE name=?", (name,)
        ).fetchone()
        return dict(row) if row else None

    def public_for_model(self, base_model: str) -> List[Dict[str, Any]]:
        rows = get_connection().execute(
            "SELECT * FROM loras WHERE base_model=? AND is_private=0",
            (base_model,),
        ).fetchall()
        return [dict(r) for r in rows]

    def owned_by(self, owner_id: int) -> List[Dict[str, Any]]:
        rows = get_connection().execute(
            "SELECT * FROM loras WHERE owner_id=?", (owner_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def available_for_user(self, base_model: str,
                           user_id: int) -> List[Dict[str, Any]]:
        """Публичные для модели + личные пользователя (правка 1.11)."""
        by_name: Dict[str, Dict] = {
            l["name"]: l for l in self.public_for_model(base_model)
        }
        for l in self.owned_by(user_id):
            if l.get("base_model") == base_model:
                by_name[l["name"]] = l
        return list(by_name.values())

    def set_privacy(self, name: str, is_private: bool,
                    user_id: int) -> bool:
        with transaction() as c:
            cur = c.execute(
                "UPDATE loras SET is_private=? "
                "WHERE name=? AND owner_id=?",
                (int(is_private), name, user_id),
            )
            return cur.rowcount > 0

    def trigger_word_exists(self, trigger_word: str) -> bool:

        row = get_connection().execute(
            "SELECT 1 FROM loras WHERE trigger_word=? LIMIT 1",
            (trigger_word,),
        ).fetchone()
        return row is not None


user_repo = UserRepo()
lora_repo = LoraRepo()
