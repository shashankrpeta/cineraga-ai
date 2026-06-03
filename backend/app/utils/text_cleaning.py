"""app/utils/text_cleaning.py — Text normalization helpers."""
import re
import unicodedata


def normalize(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def clean_for_embedding(text: str) -> str:
    if not text:
        return ""
    text = normalize(text)
    text = re.sub(r"[^\w\s,.\-'()]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_year(text: str) -> int | None:
    match = re.search(r"\b(19|20)\d{2}\b", text)
    return int(match.group()) if match else None


def split_tags(tags_str: str) -> list[str]:
    if not tags_str:
        return []
    return [t.strip() for t in re.split(r"[,;|]", tags_str) if t.strip()]
