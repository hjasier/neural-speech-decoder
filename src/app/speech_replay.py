"""Muestras crudas de val o test para el emisor HTTP; sin decodificar ni entrenar."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from src.data.preprocessing import (
    TrialNormalization, extract_model_features, normalization_spec, session_trial_normalizations,
)
from src.data.speech import BIN_SECONDS, load_session
from src.data.speech_dataset import SpeechDataset, file_sha256, preparation_signature
from src.data.speech_protocol import read_speech_protocol
from src.inference.checkpoints import SpeechCheckpoint
from src.utils.seed import crear_generador_numpy


@dataclass(frozen=True)
class ReplaySample:
    """Señal del emisor y referencia de pantalla, separadas de la inferencia."""

    id: str
    session: str
    trial_index: int
    raw: NDArray[np.float32]
    reference: str
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    split: str = "val"
    # Estadísticas de la frase con normalización por bloque o rodante; None con la fija de train.
    normalization: TrialNormalization | None = None

    @property
    def sha256(self) -> str:
        """Identifica todos los bins crudos, en su orden de transmisión."""
        return hashlib.sha256(self.raw.astype('<f4', copy=False).tobytes()).hexdigest()

    def payload(self) -> dict[str, Any]:
        """Entrega al navegador los bins originales y las estadísticas de la vista."""
        return {**self.metadata(), "features": self.raw.tolist()}

    def metadata(self) -> dict[str, Any]:
        """Describe la vista sin entregar señal futura a los observadores."""
        return {"id": self.id, "session": self.session, "trial_index": self.trial_index,
                "split": self.split, "bins": len(self.raw), "bin_ms": BIN_SECONDS * 1000,
                "sha256": self.sha256, "reference": self.reference,
                "view_mean": self.mean.tolist(), "view_scale": self.scale.tolist()}


class DemoSamples:
    """Selecciona uniformemente entre las frases de un split y comprueba la señal contra la caché.

    Con normalización por bloque o rodante calcula las estadísticas de la frase
    con la misma función que la preparación y la evaluación: solo señal, y en
    `rodante` solo de frases anteriores. Las devuelve para el receptor.
    """

    def __init__(self, checkpoint: SpeechCheckpoint, seed: int, splits: tuple[str, ...] = ("val",)) -> None:
        """Reutiliza la partición y las estadísticas guardadas al entrenar."""
        self.checkpoint = checkpoint
        cfg = checkpoint.config
        if not splits or set(splits) - {"val", "test"}:
            raise ValueError("El visor solo reproduce frases de val o de test.")
        self.fixed = normalization_spec(cfg)["modo"] == "train_fija"
        self.datasets = {split: SpeechDataset(cfg, split) for split in splits}
        if (any(dataset.sessions != checkpoint.sessions for dataset in self.datasets.values())
                or preparation_signature(cfg) != checkpoint.data_signature):
            raise ValueError("Las muestras no corresponden al checkpoint online.")
        manifest = json.loads((next(iter(self.datasets.values())).root / "manifest.json").read_text())
        self.sources = {(entry["split"], entry["session"]): entry for entry in manifest["files"]}
        protocol = read_speech_protocol(cfg)
        self.partitions = {entry["session"]: entry["train"] for entry in protocol["sessions"]} if protocol else {}
        self._verified: dict[Path, tuple[int, int]] = {}
        self._statistics: dict[tuple[str, str], list[TrialNormalization]] = {}
        self._rng = crear_generador_numpy(seed)

    @property
    def dataset(self) -> SpeechDataset:
        """Primer split disponible; se conserva para los usos que solo leen val."""
        return next(iter(self.datasets.values()))

    def load(self, split: str | None = None) -> ReplaySample:
        """Carga una frase aleatoria del split sin normalizar la señal enviada por HTTP."""
        split = split or next(iter(self.datasets))
        if split not in self.datasets:
            raise ValueError(f"El visor no tiene preparado el split {split}.")
        dataset = self.datasets[split]
        source = "train" if split == "val" else "test"
        index = int(self._rng.integers(len(dataset)))
        sample = dataset[index]
        name = dataset.sessions[sample.session_id]
        path = Path(self.checkpoint.config["datos"]["raiz"]) / source / f"{name}.mat"
        stat = path.stat()
        identity = (stat.st_size, stat.st_mtime_ns)
        if self._verified.get(path) != identity:
            if file_sha256(path) != self.sources[source, name]["source_sha256"]:
                raise ValueError(f"La grabación original ha cambiado: {name}")
            self._verified[path] = identity
        recording = load_session(path)
        trial = recording.trials[sample.trial_index]
        raw = extract_model_features(trial)
        statistics = None
        if not self.fixed:
            if (source, name) not in self._statistics:
                self._statistics[source, name] = session_trial_normalizations(
                    self.checkpoint.config, name, train_indices=self.partitions.get(name))[source]
            statistics = self._statistics[source, name][sample.trial_index]
        normalization = statistics or self.checkpoint.normalization[name]
        if (trial.index != sample.trial_index or trial.block != sample.block
                or not np.array_equal(normalization.transform_features(raw, name), sample.features.numpy())):
            raise ValueError("La muestra cruda no reproduce la señal preparada del checkpoint.")
        return ReplaySample(uuid4().hex, name, trial.index, raw, sample.reference,
                            normalization.mean, normalization.std + normalization.epsilon, split, statistics)
