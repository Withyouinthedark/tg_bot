
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from config import DB_PATH


_local = threading.local()


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id      INTEGER PRIMARY KEY,
    model        TEXT,
    defaults     TEXT,                       -- JSON
    created_at   TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS loras (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT UNIQUE NOT NULL,       -- стабильный слаг (без эмодзи)
    display_name TEXT NOT NULL,              -- что видит пользователь
    owner_id     INTEGER,                    -- 1.11: владелец
    is_private   INTEGER NOT NULL DEFAULT 1, -- 1.11: видимость
    base_model   TEXT,
    trigger_word TEXT,
    file_path    TEXT,
    scale        REAL NOT NULL DEFAULT 1.0,
    description  TEXT,
    created_at   TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS user_loras (
    user_id   INTEGER NOT NULL,
    lora_name TEXT NOT NULL,
    PRIMARY KEY (user_id, lora_name)
);

CREATE TABLE IF NOT EXISTS generations (
    id        TEXT PRIMARY KEY,
    user_id   INTEGER NOT NULL,
    prompt    TEXT,
    model     TEXT,
    ts        TEXT
);

CREATE INDEX IF NOT EXISTS idx_loras_owner   ON loras(owner_id);
CREATE INDEX IF NOT EXISTS idx_loras_base    ON loras(base_model);
CREATE INDEX IF NOT EXISTS idx_gen_user      ON generations(user_id, ts);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")    # параллельные читатели
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def get_connection() -> sqlite3.Connection:
    """Возвращает соединение, привязанное к текущему потоку."""
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = _connect()
        _local.conn = conn
    return conn


@contextmanager
def transaction():
    """Контекст транзакции с автокоммитом/откатом (правка 2.5)."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def init_db():
    """Создаёт таблицы, если их ещё нет."""
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.commit()
