from typing import Any, Dict, List

from bot.storage.db import init_db
from bot.storage.repositories import user_repo


class UserDataManager:
    def __init__(self):
        init_db()

    def get_user_model(self, user_id: int) -> str:
        return user_repo.get_model(user_id)

    def set_user_model(self, user_id: int, model_name: str):
        user_repo.set_model(user_id, model_name)

    def get_user_defaults(self, user_id: int) -> Dict[str, Any]:
        return user_repo.get_defaults(user_id)

    def set_user_defaults(self, user_id: int, defaults: Dict[str, Any]):
        user_repo.set_defaults(user_id, defaults)

    def add_generation_record(self, user_id: int, gen_id: str,
                              metadata: Dict[str, Any]):
        user_repo.add_generation(user_id, gen_id, metadata)

    def get_user_generations(self, user_id: int, limit: int = 10) -> list:
        return user_repo.get_generations(user_id, limit)

    # --- LoRA ---

    def set_user_loras(self, user_id: int, loras: List[str]):
        user_repo.set_selected_loras(user_id, loras)

    def get_user_loras(self, user_id: int) -> List[str]:
        return user_repo.get_selected_loras(user_id)

    def add_user_lora(self, user_id: int, lora_name: str):
        user_repo.add_selected_lora(user_id, lora_name)

    def remove_user_lora(self, user_id: int, lora_name: str):
        user_repo.remove_selected_lora(user_id, lora_name)

    def clear_user_loras(self, user_id: int):
        user_repo.clear_selected_loras(user_id)


user_data_manager = UserDataManager()
