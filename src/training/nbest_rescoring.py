"""Línea A: reordenamiento con un LLM de las N mejores frases del trigrama.

Cada frase de val trae sus candidatas del WFST con la puntuación acústica y
la del trigrama. Se les añade la log-probabilidad de un LLM (sin condicionar y,
opcionalmente, condicionada a los fonemas voraces con el adaptador LoRA) y se
elige la candidata de mayor combinación lineal. Los pesos se ajustan en val,
también por pliegues de sesiones para dar una cifra no optimista.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np

from src.inference.llm_rescoring import (  # noqa: F401  (se reexportan para los scripts de val)
    WEIGHTS, conditional_sequence, llm_text, sequence_log_probs, unconditional_sequence,
)
from src.inference.words import word_tokens
from src.training.speech_trigram_evaluation import word_error_counts


def oracle_word_errors(row: dict[str, Any]) -> int:
    """Errores de la mejor candidata de la lista: el mínimo alcanzable reordenando."""
    return min(word_error_counts(row["reference_text"], candidate["sentence"])[0] for candidate in row["candidates"])


class CandidateTable:
    """Rasgos y errores de todas las candidatas, precalculados para probar muchos pesos.

    `features[r, c]` = (acústica, trigrama, LLM, condicionada, palabras); las
    posiciones vacías valen -inf en la puntuación y nunca se eligen.
    """

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        """Calcula una vez los errores de palabra de cada candidata frente a su referencia."""
        if not rows or any(not row["candidates"] for row in rows):
            raise ValueError("Cada frase necesita al menos una candidata.")
        width = max(len(row["candidates"]) for row in rows)
        self.features = np.zeros((len(rows), width, 5), dtype=np.float64)
        self.errors = np.zeros((len(rows), width), dtype=np.int64)
        self.valid = np.zeros((len(rows), width), dtype=bool)
        self.words = np.zeros(len(rows), dtype=np.int64)
        for index, row in enumerate(rows):
            for column, candidate in enumerate(row["candidates"]):
                errors, words = word_error_counts(row["reference_text"], candidate["sentence"])
                self.errors[index, column] = errors
                self.words[index] = words
                self.valid[index, column] = True
                self.features[index, column] = (candidate["acoustic_score"], candidate["language_score"],
                                                candidate.get("llm", 0.0), candidate.get("condicionada", 0.0),
                                                len(word_tokens(candidate["sentence"])))

    def choose(self, weights: dict[str, float], subset: np.ndarray | None = None) -> np.ndarray:
        """Candidata elegida por frase; en empate, la de mejor rango del WFST (la primera)."""
        vector = np.array([1.0, *(weights[key] for key in WEIGHTS)])
        features = self.features if subset is None else self.features[subset]
        valid = self.valid if subset is None else self.valid[subset]
        return np.where(valid, features @ vector, -np.inf).argmax(axis=1)

    def errors_for(self, weights: dict[str, float], subset: np.ndarray | None = None) -> np.ndarray:
        """Errores de palabra de la candidata elegida en cada frase."""
        errors = self.errors if subset is None else self.errors[subset]
        return errors[np.arange(len(errors)), self.choose(weights, subset)]

    def oracle_errors(self) -> np.ndarray:
        """Errores de la mejor candidata de cada lista."""
        return np.where(self.valid, self.errors, np.iinfo(np.int64).max).min(axis=1)


def weight_grid(grid: dict[str, list[float]]) -> list[dict[str, float]]:
    """Producto cartesiano de los pesos; el trigrama solo (1, 0, 0, 0) va primero."""
    if set(grid) != set(WEIGHTS) or any(not values for values in grid.values()):
        raise ValueError(f"La rejilla debe declarar valores para {list(WEIGHTS)}.")
    start = {"ngrama": 1.0, "llm": 0.0, "condicionada": 0.0, "palabras": 0.0}
    combinations = [dict(zip(WEIGHTS, map(float, values))) for values in product(*(grid[key] for key in WEIGHTS))]
    return [start, *(item for item in combinations if item != start)]


def tune_weights(
    table: CandidateTable, grid: Sequence[dict[str, float]], subset: np.ndarray | None = None,
) -> tuple[int, list[float]]:
    """Índice de la combinación de menor WER agregado (la primera en empate) y el WER de todas."""
    words = (table.words if subset is None else table.words[subset]).sum()
    rates = [float(table.errors_for(weights, subset).sum() / words) for weights in grid]
    return min(range(len(rates)), key=lambda index: rates[index]), rates


def session_folds(sessions: Sequence[str], folds: int) -> list[set[str]]:
    """Reparte las sesiones ordenadas en pliegues alternos; cada frase cae en el de su sesión."""
    ordered = sorted(set(sessions))
    if not 2 <= folds <= len(ordered):
        raise ValueError("Hacen falta al menos dos pliegues y no más que sesiones.")
    return [{session for index, session in enumerate(ordered) if index % folds == fold} for fold in range(folds)]


def cross_validated_errors(
    table: CandidateTable, sessions: Sequence[str], grid: Sequence[dict[str, float]], folds: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Ajusta los pesos sin cada pliegue de sesiones y los aplica a ese pliegue.

    Todas las semillas de una misma frase caen en el mismo pliegue, así que
    ninguna frase evaluada interviene en el ajuste de sus propios pesos.
    """
    labels = np.asarray(sessions)
    errors = np.full(len(labels), -1, dtype=np.int64)
    chosen = []
    for held in session_folds(sessions, folds):
        inside = np.isin(labels, sorted(held))
        best, _ = tune_weights(table, grid, np.flatnonzero(~inside))
        chosen.append(grid[best])
        errors[inside] = table.errors_for(grid[best], np.flatnonzero(inside))
    return errors, chosen
