"""Modelo común T12 + T15: configuración por corpus y dataset concatenado.

Con `datos.corpus: comun`, `datos.componentes` declara cada corpus con sus
propias claves de datos, etiquetas, normalización, protocolo y número de
rasgos. Cada componente se abre con su dataset original (SpeechDataset o
T15Dataset), sobre una configuración derivada que reproduce la de su
baseline, así que se reutilizan sus cachés preparadas y sus comprobaciones.

Las sesiones se concatenan en el orden de `componentes`. Las señales con
menos rasgos que `modelo.entrada` se rellenan con ceros a la derecha; el
modelo enmascara esas columnas por sesión, así que el relleno no aprende.
"""

from __future__ import annotations

import copy
import hashlib
import json
from math import isclose
from typing import Any

from torch.nn import functional as F
from torch.utils.data import Dataset

from src.data.speech_dataset import SpeechSample


CORPORA = ("t12", "t15")
COMPONENT_KEYS = {"etiquetas", "preprocesamiento", "protocolo", "entrada"}
SELECTION_METRIC = "per_media_corpus"


def is_combined(cfg: dict[str, Any]) -> bool:
    """Indica si la configuración entrena el modelo común de varios corpus."""
    return cfg["datos"].get("corpus") == "comun"


def selection_metric(cfg: dict[str, Any]) -> str:
    """Métrica de val que elige mejor_val.pt: PER, o su media por corpus."""
    return SELECTION_METRIC if is_combined(cfg) else "per"


def combined_spec(cfg: dict[str, Any]) -> dict[str, Any]:
    """Valida los componentes, el muestreo y las sesiones del modelo común."""
    data = cfg["datos"]
    components = data.get("componentes")
    if not isinstance(components, dict) or list(components) != list(CORPORA):
        raise ValueError("datos.componentes debe declarar t12 y t15, en ese orden.")
    weights = data.get("muestreo_corpus")
    if (not isinstance(weights, dict) or list(weights) != list(components)
            or any(type(value) is not float or value <= 0 for value in weights.values())
            or not isclose(sum(weights.values()), 1.0)):
        raise ValueError("datos.muestreo_corpus necesita una probabilidad positiva por corpus que sume 1.")
    sessions = [name for component in components.values() for name in component["sesiones"]]
    if data["sesiones"] != sessions or len(set(sessions)) != len(sessions):
        raise ValueError("datos.sesiones debe concatenar sin repetir las sesiones de cada componente.")
    widths = [component["entrada"] for component in components.values()]
    if (any(type(width) is not int or width <= 0 for width in widths)
            or cfg["modelo"]["entrada"] != max(widths)):
        raise ValueError("modelo.entrada debe ser el mayor número de rasgos de los componentes.")
    if cfg["modelo"].get("salidas_intermedias") or data.get("pliegue") is not None:
        raise ValueError("El modelo común no admite salidas intermedias ni pliegues.")
    protocol = cfg.get("protocolo")
    if (not isinstance(protocol, dict) or protocol.get("metodo") != "componentes"
            or protocol.get("seleccion_checkpoint") != SELECTION_METRIC):
        raise ValueError(f"El modelo común requiere protocolo con metodo componentes y selección {SELECTION_METRIC}.")
    return components


def component_config(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """Configuración de un corpus tal como la vería su baseline por separado."""
    component = combined_spec(cfg)[name]
    sub = copy.deepcopy(cfg)
    data = {key: value for key, value in cfg["datos"].items()
            if key not in ("corpus", "componentes", "muestreo_corpus", "sesiones")}
    data.update({key: value for key, value in component.items() if key not in COMPONENT_KEYS})
    data["corpus"] = name
    sub["datos"] = copy.deepcopy(data)
    sub["modelo"]["entrada"] = component["entrada"]
    sub["protocolo"] = copy.deepcopy(component["protocolo"])
    sub["preprocesamiento"] = {**copy.deepcopy(cfg["preprocesamiento"]),
                               **copy.deepcopy(component.get("preprocesamiento", {}))}
    if "etiquetas" in component:
        sub["etiquetas"] = copy.deepcopy(component["etiquetas"])
    else:
        sub.pop("etiquetas", None)
    return sub


def session_features(cfg: dict[str, Any]) -> list[int]:
    """Número de rasgos reales de cada sesión, en el orden del modelo."""
    return [component["entrada"] for component in combined_spec(cfg).values()
            for _ in component["sesiones"]]


def protocol_hashes(cfg: dict[str, Any]) -> dict[str, str]:
    """SHA-256 de la partición congelada de cada corpus."""
    return {name: component["protocolo"]["sha256"] for name, component in combined_spec(cfg).items()}


def combined_preparation_signature(cfg: dict[str, Any]) -> str:
    """Firma de los datos del modelo común a partir de la de cada componente."""
    from src.data.speech_dataset import preparation_signature

    state = {"format_version": 1, "componentes": {
        name: preparation_signature(component_config(cfg, name)) for name in combined_spec(cfg)
    }}
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()


class CombinedSpeechDataset(Dataset[SpeechSample]):
    """Concatena los datasets de cada corpus con IDs de sesión globales.

    Expone la interfaz de SpeechDataset y, además, el corpus de cada sesión
    (`session_corpus`) y los grupos de sesiones por corpus para el muestreo.
    """

    def __init__(self, cfg: dict[str, Any], split: str) -> None:
        """Abre cada componente con su dataset y su comprobación de datos."""
        from src.data.speech_dataset import SpeechDataset
        from src.data.t15_dataset import T15Dataset

        if split not in ("train", "val"):
            raise ValueError("El modelo común admite train y val; test queda para la Fase 5.")
        components = combined_spec(cfg)
        self.split = split
        self.width = cfg["modelo"]["entrada"]
        self.parts: list[Dataset[SpeechSample]] = []
        self.sessions: tuple[str, ...] = ()
        self.session_corpus: tuple[str, ...] = ()
        self.session_indices: list[range] = []
        self.corpus_groups: dict[str, list[int]] = {}
        self.normalization_states: dict[str, Any] = {}
        self._offsets: list[tuple[int, int]] = []
        start = 0
        for name in components:
            dataset_class = T15Dataset if name == "t15" else SpeechDataset
            part = dataset_class(component_config(cfg, name), split)
            first_session = len(self.sessions)
            self.corpus_groups[name] = list(range(first_session, first_session + len(part.sessions)))
            self.sessions += tuple(part.sessions)
            self.session_corpus += (name,) * len(part.sessions)
            self.session_indices.extend(range(start + r.start, start + r.stop) for r in part.session_indices)
            self.normalization_states.update(part.normalization_states)
            self._offsets.append((start, first_session))
            self.parts.append(part)
            start += len(part)
        if list(self.sessions) != cfg["datos"]["sesiones"]:
            raise ValueError("Las sesiones de los componentes no coinciden con datos.sesiones.")
        self._length = start

    def __len__(self) -> int:
        """Devuelve el número total de frases de todos los corpus."""
        return self._length

    def __getitem__(self, index: int) -> SpeechSample:
        """Lee la frase del componente, rellena sus rasgos y desplaza su sesión."""
        if not 0 <= index < self._length:
            raise IndexError(index)
        part_index = max(i for i, (start, _) in enumerate(self._offsets) if start <= index)
        start, first_session = self._offsets[part_index]
        sample = self.parts[part_index][index - start]
        missing = self.width - sample.features.shape[1]
        features = F.pad(sample.features, (0, missing)) if missing else sample.features
        return SpeechSample(
            features=features, targets=sample.targets, session_id=first_session + sample.session_id,
            reference=sample.reference, trial_index=sample.trial_index, block=sample.block,
        )
