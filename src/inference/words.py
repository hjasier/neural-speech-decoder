"""Limpieza de palabras común al WER, al LLM y a la demo."""

from __future__ import annotations

import re


def word_tokens(text: str) -> list[str]:
    """Usa la limpieza inglesa de las etiquetas: minúsculas, apóstrofos y guiones."""
    return re.sub(r"[^a-zA-Z\- ']", "", text.strip()).replace("--", "").lower().split()


def target_text(text: str) -> str:
    """Texto objetivo con la misma limpieza que el WER: minúsculas y sin puntuación."""
    return " ".join(word_tokens(text))
