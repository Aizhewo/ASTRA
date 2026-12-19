"""ASTRA runtime settings. Secrets are intentionally kept outside the repository."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
KNOWLEDGE_DIR = ROOT / "knowledge_base"
KEY_FILE = Path.home() / ".config" / "astra" / "api_key"
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = os.getenv("ASTRA_MODEL", "deepseek-flash")
TIMEOUT = 45
MAX_QUESTION = 1000
MAX_HISTORY_TURNS = 10
MAX_HISTORY_CHARS = 8000
MAX_HISTORY_ANSWER = 1500
MAX_REQUEST_BYTES = 64000
HOST = "127.0.0.1"
PORT = 8765

def get_api_key():
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        try:
            key = KEY_FILE.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise RuntimeError("未配置 DeepSeek API Key，请检查本地密钥文件。") from None
    if len(key) <= 3 or not key.startswith("sk-") or not key.isascii() or any(not c.isprintable() or c.isspace() for c in key):
        raise RuntimeError("DeepSeek API Key 格式不正确。")
    return key
