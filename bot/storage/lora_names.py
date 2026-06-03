
import re
import unicodedata

_EMOJI_RE = re.compile(
    "[" "\U0001F000-\U0001FAFF" "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF" "\U00002190-\U000021FF"
    "\U00002B00-\U00002BFF" "\uFE0F" "]+",
    flags=re.UNICODE,
)


def slugify_lora(raw: str) -> str:

    if not raw:
        return "lora"
    text = _EMOJI_RE.sub("", raw)
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"[\s-]+", "_", text).strip("_")
    return text or "lora"
