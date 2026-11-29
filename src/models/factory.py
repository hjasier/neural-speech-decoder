"""Construcción del modelo elegido en la configuración."""

from __future__ import annotations

from torch import Tensor
import torch.nn as nn


class ModeloSmoke(nn.Module):
    """Clasificador pequeño usado únicamente por el smoke sintético."""

    def __init__(self, dim_entrada: int = 32, clases: int = 10) -> None:
        """Crea las dos capas del clasificador sintético."""
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(dim_entrada, 64),
            nn.ReLU(),
            nn.Linear(64, clases),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Devuelve los logits de clase del lote sintético."""
        return self.red(x)


def construir_modelo(cfg: dict) -> nn.Module:
    """Construye la GRU de habla o el clasificador de la prueba sintética."""
    nombre = cfg["modelo"]["nombre"]
    if nombre == "speech_gru":
        from src.models.speech_gru import SpeechGRU

        mcfg = cfg["modelo"]
        sessions = cfg["datos"]["sesiones"]
        phones = cfg["datos"]["fonemas"]
        if not sessions or len(set(sessions)) != len(sessions):
            raise ValueError(
                "Las sesiones deben ser una lista no vacía sin duplicados."
            )
        if not phones or len(set(phones)) != len(phones):
            raise ValueError("El vocabulario de fonemas está vacío o tiene duplicados.")
        if mcfg["bidireccional"]:
            raise ValueError("El baseline TensorFlow replicado es unidireccional.")
        from src.data.combined_dataset import is_combined, session_features

        return SpeechGRU(
            input_features=mcfg["entrada"],
            input_size=mcfg["capa_dia"],
            hidden_size=mcfg["unidades"],
            num_layers=mcfg["capas"],
            num_sessions=len(sessions),
            num_classes=len(phones) + 1,
            kernel_size=mcfg["kernel"],
            stride=mcfg["stride"],
            input_dropout=mcfg["dropout_entrada"],
            gru_dropout=mcfg["dropout_gru"],
            intermediate_layers=mcfg.get("salidas_intermedias", ()),
            layer_norm=mcfg.get("layer_norm", False),
            # Modelo común: cada sesión usa solo los rasgos reales de su corpus.
            session_features=session_features(cfg) if is_combined(cfg) else None,
        )
    if nombre == "mi_modelo":
        return ModeloSmoke()
    raise ValueError(f"modelo desconocido: {nombre}")
