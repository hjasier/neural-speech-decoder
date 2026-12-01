"""Ensamblado de modelos CTC con la misma rejilla temporal."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def average_log_probabilities(logits: Sequence[Tensor]) -> Tensor:
    """Media de las log-probabilidades por paso y clase de varios modelos.

    Equivale a la media geométrica de sus distribuciones, sin renormalizar:
    el decodificado voraz no lo necesita y el trigrama aplica su propio
    log_softmax. Exige mismo número de pasos y de clases en todos.
    """
    if not logits:
        raise ValueError("El ensamblado necesita al menos un modelo.")
    shape = logits[0].shape
    if len(shape) != 2 or any(member.shape != shape for member in logits):
        raise ValueError("Los logits del ensamblado deben compartir pasos y clases.")
    return torch.stack([member.float().log_softmax(dim=-1) for member in logits]).mean(dim=0)
