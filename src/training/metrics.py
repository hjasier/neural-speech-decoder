"""Decodificación CTC y distancia de edición para el PER de habla."""

from __future__ import annotations

from typing import Any, Sequence

from torch import Tensor

from src.data.combined_dataset import SELECTION_METRIC as CORPUS_MEAN_METRIC
from src.inference.ctc import decode_ctc


def edit_distance(reference: Sequence[int], hypothesis: Sequence[int]) -> int:
    """Cuenta inserciones, borrados y sustituciones con memoria lineal."""
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, predicted in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j] + 1, current[j - 1] + 1,
                previous[j - 1] + (expected != predicted),
            ))
        previous = current
    return previous[-1]


def phoneme_errors(
    hypotheses: Sequence[Sequence[int]], targets: Tensor, target_lengths: Tensor,
) -> tuple[int, int]:
    """Devuelve errores y fonemas de referencia para agregar PER por corpus."""
    references = targets.detach().cpu().split(target_lengths.tolist())
    errors = sum(
        edit_distance(reference.tolist(), hypothesis)
        for reference, hypothesis in zip(references, hypotheses, strict=True)
    )
    return errors, targets.numel()


def corpus_metrics(totals: dict[str, dict[str, int]]) -> dict[str, float | int]:
    """PER, errores, fonemas y frases por corpus, y la media de sus PER."""
    metrics: dict[str, float | int] = {}
    for name, total in totals.items():
        if not total["frases"] or not total["fonemas"]:
            raise ValueError(f"La evaluación no contiene frases de {name}.")
        metrics.update({f"per_{name}": total["errores"] / total["fonemas"], f"errores_{name}": total["errores"],
                        f"fonemas_{name}": total["fonemas"], f"frases_{name}": total["frases"]})
    metrics[CORPUS_MEAN_METRIC] = sum(metrics[f"per_{name}"] for name in totals) / len(totals)
    return metrics


def empty_corpus_totals(dataset: Any) -> dict[str, dict[str, int]] | None:
    """Contadores por corpus si el dataset es el común; None en otro caso."""
    corpora = getattr(dataset, "session_corpus", None)
    if corpora is None:
        return None
    return {name: {"errores": 0, "fonemas": 0, "frases": 0} for name in dict.fromkeys(corpora)}


def add_corpus_errors(
    totals: dict[str, dict[str, int]], corpora: tuple[str, ...], session_ids: Tensor,
    references: Sequence[Tensor], hypotheses: Sequence[Sequence[int]],
) -> tuple[int, int]:
    """Suma errores por corpus frase a frase y devuelve el total del microlote."""
    errors = phones = 0
    for session_id, reference, hypothesis in zip(session_ids.tolist(), references, hypotheses, strict=True):
        total = totals[corpora[session_id]]
        distance = edit_distance(reference.tolist(), hypothesis)
        total["errores"] += distance
        total["fonemas"] += len(reference)
        total["frases"] += 1
        errors += distance
        phones += len(reference)
    return errors, phones
