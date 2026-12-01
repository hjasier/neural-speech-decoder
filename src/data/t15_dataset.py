"""Dataset de T15 sobre las señales preparadas por scripts/prepare_t15_data.py.

Expone la misma interfaz que SpeechDataset (split, sesiones, índices por
sesión, normalización y SpeechSample), así que el entrenamiento, el muestreo
por sesión y la selección por val no cambian. La partición es la de los
autores, fijada por el SHA-256 de su inventario en `protocolo`. Test no tiene
etiquetas y no se abre.

Con `datos.frases_por_dia: k` (curva de calibración), train conserva solo
las k primeras frases de cada día en el orden de su archivo, o todas si tiene
menos; val no
cambia. Los subconjuntos de distintos k están anidados.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.speech_dataset import SpeechSample, file_sha256

T15_SPLITS = ("train", "val")
T15_METHOD = "particion_autores"


def is_t15(cfg: dict[str, Any]) -> bool:
    """Indica si la configuración usa solo T15; sin `datos.corpus` es T12."""
    corpus = cfg["datos"].get("corpus", "t12")
    if corpus not in ("t12", "t15", "comun"):
        raise ValueError("datos.corpus debe ser t12, t15 o comun.")
    return corpus == "t15"


def read_t15_inventory(cfg: dict[str, Any]) -> dict[str, Any]:
    """Lee el inventario fijado por SHA-256 y exige las sesiones configuradas."""
    spec = cfg.get("protocolo")
    if (not isinstance(spec, dict) or spec.get("metodo") != T15_METHOD
            or spec.get("seleccion_checkpoint") != "per"):
        raise ValueError("T15 requiere protocolo con metodo particion_autores y selección por PER.")
    payload = Path(spec["manifiesto"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError("El inventario de T15 ha cambiado: no coincide su SHA-256 fijado.")
    inventory = json.loads(payload)
    if (inventory.get("key") != spec["nombre"] or inventory.get("format_version") != 1
            or [entry["session"] for entry in inventory["sessions"]] != cfg["datos"]["sesiones"]):
        raise ValueError("El inventario de T15 no corresponde a las sesiones configuradas.")
    return inventory


def read_t15_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    """Lee el manifiesto preparado y lo contrasta con inventario, vocabulario y modelo."""
    inventory = read_t15_inventory(cfg)
    path = Path(cfg["datos"]["preparados"]) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Faltan las señales de T15: ejecuta scripts/prepare_t15_data.py.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("format_version") != 1
            or manifest["inventory_sha256"] != cfg["protocolo"]["sha256"]
            or manifest["fonemas"] != cfg["datos"]["fonemas"]
            or manifest["blank_id"] != len(cfg["datos"]["fonemas"])
            or manifest["rasgos"] != cfg["modelo"]["entrada"]
            or not manifest["verificacion_superada"]
            or any(manifest["totals"].get(split) != inventory["totals"][split] for split in T15_SPLITS)):
        raise ValueError("Las señales preparadas de T15 no corresponden a esta configuración.")
    return manifest


def train_sentences_per_day(cfg: dict[str, Any]) -> int | None:
    """Frases de train por día de la curva de calibración, o None para todas."""
    value = cfg["datos"].get("frases_por_dia")
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError("datos.frases_por_dia debe ser un entero positivo o null.")
    return value


def t15_preparation_signature(cfg: dict[str, Any]) -> str:
    """Firma de los datos preparados de T15, tras validar su manifiesto."""
    return read_t15_manifest(cfg)["signature"]


class T15Dataset(Dataset[SpeechSample]):
    """Frases de T15 en disco, con objetivos verificados y lectura por memmap."""

    def __init__(self, cfg: dict[str, Any], split: str) -> None:
        """Verifica hashes y objetivos de cada sesión antes de exponer sus frases.

        Las sesiones sin val conservan su posición con un rango vacío, para
        que el ID de sesión del modelo sea el mismo en train y val.
        """
        if split not in T15_SPLITS:
            raise ValueError("T15 admite train y val: su test no tiene etiquetas.")
        if cfg["datos"].get("pliegue") is not None:
            raise ValueError("datos.pliegue no está disponible para T15.")
        manifest = read_t15_manifest(cfg)
        per_day = train_sentences_per_day(cfg)
        self._limit = per_day if split == "train" else None
        self.split = split
        self.source_split = split
        self.root = Path(cfg["datos"]["preparados"])
        self.sessions = tuple(cfg["datos"]["sesiones"])
        self.normalization_states = {
            session: {"modo": manifest["normalizacion"]} for session in self.sessions
        }
        self._rows: list[dict[str, Any]] = []
        self._arrays: dict[str, np.memmap] = {}
        self.session_indices: list[range] = []
        self._expected = 0
        files = {(entry["split"], entry["session"]): entry for entry in manifest["files"]}
        for session_id, session in enumerate(self.sessions):
            start = len(self._rows)
            entry = files.get((split, session))
            if entry is not None:
                self._add_session(cfg, entry, session_id)
            elif split == "train":
                raise ValueError(f"Falta train de la sesión {session}.")
            self.session_indices.append(range(start, len(self._rows)))
        if self._limit is None:
            self._expected = manifest["totals"][split]
        if len(self) != self._expected:
            raise ValueError("El número de frases no coincide con el manifiesto de T15.")

    def _add_session(self, cfg: dict[str, Any], entry: dict[str, Any], session_id: int) -> None:
        signals = self.root / entry["path"]
        labels = self.root / entry["labels"]
        if file_sha256(signals) != entry["sha256"] or file_sha256(labels) != entry["labels_sha256"]:
            raise ValueError(f"Las señales o etiquetas de T15 han cambiado: {entry['session']}/{entry['split']}")
        targets = json.loads(labels.read_text(encoding="utf-8"))
        records, offsets = targets["targets"], entry["offsets"]
        array = np.load(signals, mmap_mode="r", allow_pickle=False)
        if (targets["session"] != entry["session"] or targets["split"] != entry["split"]
                or array.ndim != 2 or array.shape[1] != cfg["modelo"]["entrada"] or array.dtype != np.float32
                or len(offsets) != len(records) + 1 or offsets[0] != 0 or offsets[-1] != len(array)):
            raise ValueError(f"Metadatos de T15 no válidos: {signals}")
        blank_id = len(cfg["datos"]["fonemas"])
        kept = len(records) if self._limit is None else min(self._limit, len(records))
        self._expected += kept
        for index, target in enumerate(records):
            length = offsets[index + 1] - offsets[index]
            ids = tuple(target["ids"])
            steps = (length - cfg["modelo"]["kernel"]) // cfg["modelo"]["stride"] + 1
            minimum = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            if (target["trial_index"] != index or not ids or any(not 0 <= value < blank_id for value in ids)
                    or minimum != target["minimum_ctc_steps"] or steps < minimum):
                raise ValueError(f"Frase no compatible con CTC: {entry['split']}/{entry['session']}, índice {index}")
            if index >= kept:
                continue  # Se verifica, pero queda fuera de la curva de calibración.
            self._rows.append({
                "path": entry["path"], "start": offsets[index], "stop": offsets[index + 1],
                "targets": ids, "session_id": session_id, "reference": target["reference"],
                "trial_index": index, "block": target["block"],
            })

    def __len__(self) -> int:
        """Devuelve el número de frases de la partición."""
        return len(self._rows)

    def __getitem__(self, index: int) -> SpeechSample:
        """Lee solo una frase y devuelve una copia modificable de su señal."""
        row = self._rows[index]
        if row["path"] not in self._arrays:
            self._arrays[row["path"]] = np.load(self.root / row["path"], mmap_mode="r", allow_pickle=False)
        features = self._arrays[row["path"]][row["start"]:row["stop"]].copy()
        return SpeechSample(
            features=torch.from_numpy(features),
            targets=torch.tensor(row["targets"], dtype=torch.int64),
            session_id=row["session_id"], reference=row["reference"],
            trial_index=row["trial_index"], block=row["block"],
        )

    def __getstate__(self) -> dict[str, Any]:
        """Reabre los memmaps en cada proceso en vez de serializar sus matrices."""
        return {**self.__dict__, "_arrays": {}}
