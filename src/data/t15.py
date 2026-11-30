"""Lectura de los HDF5 de T15 (Card et al. 2024) y paso a nuestro vocabulario.

Cada sesión es una carpeta `t15.AAAA.MM.DD` con `data_train.hdf5`,
`data_val.hdf5` y `data_test.hdf5`; cuatro sesiones solo tienen train. Cada
frase es un grupo `trial_NNNN` con `input_features` (T × 512) y, fuera de
test, `seq_class_ids` rellenado hasta 500, cuya longitud útil es `seq_len`.
Las señales ya vienen normalizadas por los autores; este módulo no las cambia.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

SESSION_PATTERN = re.compile(r"t15\.\d{4}\.\d{2}\.\d{2}")
TRIAL_PATTERN = re.compile(r"trial_\d{4,}")


@dataclass(frozen=True)
class T15Trial:
    """Una frase de T15 tal como está en el HDF5, con las clases recortadas."""

    key: str
    session: str
    block: int
    trial_num: int
    features: NDArray[np.float32]
    class_ids: tuple[int, ...] | None
    sentence: str | None


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def read_t15_file(path: Path, *, labeled: bool, num_features: int) -> list[T15Trial]:
    """Lee todas las frases de un HDF5 en orden de clave y valida su forma.

    `labeled` exige `seq_class_ids`, `seq_len` y `sentence_label`; en test no
    se leen aunque existieran. La sesión del atributo debe coincidir con la
    carpeta y el número de bins con la matriz de rasgos.
    """
    import h5py

    session = path.parent.name
    trials = []
    with h5py.File(path, "r") as handle:
        keys = sorted(handle.keys())
        if not keys or any(not TRIAL_PATTERN.fullmatch(key) for key in keys):
            raise ValueError(f"Grupos inesperados en {path}")
        for key in keys:
            group = handle[key]
            features = np.asarray(group["input_features"], dtype=np.float32)
            attrs = group.attrs
            if (features.ndim != 2 or features.shape[1] != num_features or features.shape[0] == 0
                    or int(attrs["n_time_steps"]) != features.shape[0]):
                raise ValueError(f"Rasgos con forma no válida: {path}/{key}")
            if _text(attrs["session"]) != session:
                raise ValueError(f"La sesión de {path}/{key} no coincide con su carpeta.")
            if not np.isfinite(features).all():
                raise ValueError(f"Rasgos con NaN o infinito: {path}/{key}")
            class_ids = sentence = None
            if labeled:
                length = int(attrs["seq_len"])
                padded = np.asarray(group["seq_class_ids"])
                if not 0 < length <= len(padded) or padded[length:].any():
                    raise ValueError(f"seq_len no corresponde al relleno: {path}/{key}")
                class_ids = tuple(int(value) for value in padded[:length])
                sentence = _text(attrs["sentence_label"])
            trials.append(T15Trial(
                key=key, session=session, block=int(attrs["block_num"]),
                trial_num=int(attrs["trial_num"]), features=features,
                class_ids=class_ids, sentence=sentence,
            ))
    return trials


def class_mapping(source_classes: Sequence[str], phones: Sequence[str], blank: str) -> dict[int, int]:
    """Relaciona cada clase de los autores con nuestro ID por nombre de fonema.

    El blank de los autores no tiene ID de destino: nunca debe aparecer en
    un objetivo. Exige que los dos vocabularios tengan los mismos fonemas.
    """
    if len(set(source_classes)) != len(source_classes) or blank not in source_classes:
        raise ValueError("Las clases de los autores deben ser únicas e incluir el blank.")
    named = [name for name in source_classes if name != blank]
    if sorted(named) != sorted(phones) or len(set(phones)) != len(phones):
        raise ValueError("Las clases de T15 y nuestro vocabulario no tienen los mismos fonemas.")
    target = {phone: index for index, phone in enumerate(phones)}
    return {index: target[name] for index, name in enumerate(source_classes) if name != blank}


def map_class_ids(class_ids: Sequence[int], mapping: dict[int, int]) -> tuple[int, ...]:
    """Pasa una secuencia de clases de T15 a nuestros IDs; rechaza el blank."""
    if not class_ids or any(value not in mapping for value in class_ids):
        raise ValueError("La secuencia contiene el blank, una clase desconocida o está vacía.")
    return tuple(mapping[value] for value in class_ids)


def minimum_ctc_steps(ids: Sequence[int]) -> int:
    """Pasos mínimos de CTC: longitud más separaciones entre IDs repetidos."""
    return len(ids) + sum(left == right for left, right in zip(ids, ids[1:]))


def session_files(root: Path, splits: Sequence[str]) -> dict[str, dict[str, Path]]:
    """Inventaría las carpetas de sesión y sus HDF5 de los splits pedidos.

    Ignora archivos sueltos en la raíz, pero rechaza carpetas o HDF5 con
    nombres inesperados para no leer en silencio otra versión del dataset.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"No existe {root}; descomprime primero los datos de T15.")
    result: dict[str, dict[str, Path]] = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if not SESSION_PATTERN.fullmatch(folder.name):
            raise ValueError(f"Entrada inesperada en {root}: {folder.name}")
        names = {path.name for path in folder.iterdir()}
        if not names or not names <= {"data_train.hdf5", "data_val.hdf5", "data_test.hdf5"}:
            raise ValueError(f"Archivos inesperados en {folder}: {sorted(names)}")
        result[folder.name] = {
            split: folder / f"data_{split}.hdf5" for split in splits if f"data_{split}.hdf5" in names
        }
    return result
