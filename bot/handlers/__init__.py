from .start import router as start_router
from .generate import router as generate_router
from .model_selection import router as model_router
from .status import router as status_router
from .lora_selection import router as lora_router
from .lora_create import router as lora_create_router

routers_list = [
    start_router,
    generate_router,
    model_router,
    status_router,
    lora_router,
    lora_create_router,
]
