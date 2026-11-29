"""Prepara las señales y etiquetas de T15 en NPY y JSON, como las de T12.

    python scripts/prepare_t15_data.py --config configs/final/t15_datos.yaml

Inventaría los HDF5 de los autores con su SHA-256 y número de frases en
`datos.inventario`. Si ese archivo ya existe, exige que coincida y nunca lo
sobrescribe. Después escribe por sesión y split las señales concatenadas
(T × 512, sin normalizar de nuevo) y los objetivos con los IDs de los
autores pasados a nuestro vocabulario. Test no tiene etiquetas y solo se
inventaría. Como comprobación del mapeo, codifica cada frase con nuestro
g2p y mide el PER entre ambas etiquetas; falla por encima del máximo.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Sequence

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.phoneme_noise import phone_error_rate
from src.data.speech_dataset import file_sha256
from src.data.t15 import class_mapping, map_class_ids, minimum_ctc_steps, read_t15_file, session_files

SPLITS = ("train", "val", "test")
EJEMPLOS_DISCREPANCIA = 20


def write_json(path: Path, data: dict[str, Any]) -> str:
    """Escribe un JSON mediante un archivo parcial y devuelve su SHA-256."""
    payload = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(payload)
    partial.replace(path)
    return hashlib.sha256(payload).hexdigest()


def t15_spec(cfg: dict[str, Any]) -> dict[str, Any]:
    """Valida las claves de la preparación y devuelve la sección de datos."""
    data = cfg["datos"]
    if set(data) != {"raiz", "inventario", "preparados", "splits", "rasgos", "fonemas"}:
        raise ValueError("datos necesita raiz, inventario, preparados, splits, rasgos y fonemas.")
    if not data["splits"] or not set(data["splits"]) <= {"train", "val"}:
        raise ValueError("Solo se preparan train y val: test no tiene etiquetas.")
    if type(data["rasgos"]) is not int or data["rasgos"] <= 0:
        raise ValueError("datos.rasgos debe ser un entero positivo.")
    maximum = cfg["verificacion"]["per_maximo_g2p"]
    if type(maximum) is not float or not 0 <= maximum < 1:
        raise ValueError("verificacion.per_maximo_g2p debe estar entre 0 y 1.")
    return data


def build_inventory(cfg: dict[str, Any]) -> dict[str, Any]:
    """Hashes y número de frases de cada HDF5 de los autores, sin leer señales."""
    import h5py

    data = t15_spec(cfg)
    root = Path(data["raiz"])
    sessions = []
    totals = dict.fromkeys(SPLITS, 0)
    for session, files in session_files(root, SPLITS).items():
        if "train" not in files:
            raise ValueError(f"La sesión {session} no tiene train.")
        entry: dict[str, Any] = {"session": session, "files": {}}
        for split, path in files.items():
            with h5py.File(path, "r") as handle:
                trials = len(handle.keys())
            entry["files"][split] = {
                "path": path.relative_to(root).as_posix(), "sha256": file_sha256(path), "trials": trials,
            }
            totals[split] += trials
        sessions.append(entry)
    return {
        "key": "t15_particion_autores", "format_version": 1,
        "fuente": cfg["t15"]["fuente"], "sessions": sessions, "totals": totals,
    }


def check_inventory(cfg: dict[str, Any], inventory: dict[str, Any]) -> str:
    """Escribe el inventario si falta; si existe, exige que sea idéntico."""
    path = Path(cfg["datos"]["inventario"])
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != inventory:
            raise ValueError(f"Los HDF5 no coinciden con el inventario congelado {path}.")
        return file_sha256(path)
    return write_json(path, inventory)


def preparation_signature(cfg: dict[str, Any], inventory_sha256: str) -> str:
    """Identifica inventario, vocabulario, mapeo y etiquetas de la preparación."""
    state = {
        "format_version": 1, "inventory_sha256": inventory_sha256,
        "splits": cfg["datos"]["splits"], "rasgos": cfg["datos"]["rasgos"],
        "fonemas": cfg["datos"]["fonemas"], "t15": cfg["t15"], "etiquetas": cfg["etiquetas"],
    }
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()


def g2p_encoder(cfg: dict[str, Any]) -> Callable[[str], tuple[str, ...]]:
    """Codificador g2p del proyecto con los recursos verificados de la config."""
    from src.data.phonemes import PhonemeEncoder

    encoder = PhonemeEncoder(cfg)
    return lambda text: encoder.encode(text).phones


def clean_text(text: str) -> str:
    """Misma limpieza que el codificador de fonemas, sin cargar g2p."""
    return re.sub(r"[^a-zA-Z\- ']", "", text.strip()).replace("--", "").lower()


def prepare_t15(
    cfg: dict[str, Any], encode: Callable[[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Inventaría, convierte y escribe el manifiesto; devuelve el resumen."""
    data = t15_spec(cfg)
    inventory = build_inventory(cfg)
    inventory_sha256 = check_inventory(cfg, inventory)
    signature = preparation_signature(cfg, inventory_sha256)
    output = Path(data["preparados"])
    existing = output / "manifest.json"
    if existing.is_file() and json.loads(existing.read_text(encoding="utf-8"))["signature"] != signature:
        raise ValueError("La carpeta preparada contiene otra firma; utiliza una carpeta distinta.")
    phones = data["fonemas"]
    mapping = class_mapping(cfg["t15"]["clases"], phones, cfg["t15"]["blank"])
    encode = g2p_encoder(cfg) if encode is None else encode
    root = Path(data["raiz"])
    files, totals = [], dict.fromkeys(data["splits"], 0)
    comparison = {split: {"pares": [], "iguales": 0, "sin_codificar": 0, "ejemplos": []}
                  for split in data["splits"]}
    for entry in inventory["sessions"]:
        session = entry["session"]
        for split in data["splits"]:
            if split not in entry["files"]:
                continue
            source = entry["files"][split]
            trials = read_t15_file(root / source["path"], labeled=True, num_features=data["rasgos"])
            offsets, targets = [0], []
            for index, trial in enumerate(trials):
                ids = map_class_ids(trial.class_ids, mapping)
                authors = tuple(phones[value] for value in ids)
                stats = comparison[split]
                try:
                    ours = tuple(encode(trial.sentence))
                except ValueError:
                    stats["sin_codificar"] += 1
                    ours = ()
                stats["pares"].append((authors, ours))
                stats["iguales"] += ours == authors
                if ours != authors and len(stats["ejemplos"]) < EJEMPLOS_DISCREPANCIA:
                    stats["ejemplos"].append({"session": session, "trial": trial.key, "sentence": trial.sentence,
                                              "autores": " ".join(authors), "g2p": " ".join(ours)})
                offsets.append(offsets[-1] + len(trial.features))
                targets.append({
                    "trial_index": index, "key": trial.key, "trial_num": trial.trial_num,
                    "block": trial.block, "reference": trial.sentence, "text": clean_text(trial.sentence),
                    "phones": authors, "ids": ids, "minimum_ctc_steps": minimum_ctc_steps(ids),
                })
            signal_path = output / "senales" / split / f"{session}.npy"
            signal_path.parent.mkdir(parents=True, exist_ok=True)
            partial = signal_path.with_suffix(".npy.part")
            array = np.lib.format.open_memmap(
                partial, mode="w+", dtype=np.float32, shape=(offsets[-1], data["rasgos"]),
            )
            for index, trial in enumerate(trials):
                array[offsets[index]:offsets[index + 1]] = trial.features
            array.flush()
            del array, trials
            partial.replace(signal_path)
            label_path = output / "etiquetas" / split / f"{session}.json"
            label_sha256 = write_json(label_path, {"session": session, "split": split, "targets": targets})
            files.append({
                "split": split, "session": session,
                "path": signal_path.relative_to(output).as_posix(), "sha256": file_sha256(signal_path),
                "labels": label_path.relative_to(output).as_posix(), "labels_sha256": label_sha256,
                "source": source["path"], "source_sha256": source["sha256"],
                "offsets": offsets, "blocks": [target["block"] for target in targets],
            })
            totals[split] += len(targets)
        print(f"T15 preparado: {session}", flush=True)
    if any(totals[split] != inventory["totals"][split] for split in totals):
        raise ValueError("El número de frases preparadas no coincide con el inventario.")
    agreement = {}
    for split, stats in comparison.items():
        agreement[split] = {
            "frases": len(stats["pares"]), "iguales": stats["iguales"], "sin_codificar": stats["sin_codificar"],
            "per_g2p_frente_autores": phone_error_rate(stats["pares"]), "ejemplos": stats["ejemplos"],
        }
    worst = max(item["per_g2p_frente_autores"] for item in agreement.values())
    passed = worst <= cfg["verificacion"]["per_maximo_g2p"]
    manifest = {
        "format_version": 1, "signature": signature, "inventory_sha256": inventory_sha256,
        "fonemas": phones, "blank_id": len(phones), "rasgos": data["rasgos"],
        "normalizacion": cfg["t15"]["normalizacion"], "totals": totals,
        "sesiones": {split: [f["session"] for f in files if f["split"] == split] for split in data["splits"]},
        "concordancia_g2p": agreement, "verificacion_superada": passed,
        "versions": {name: version(name) for name in ("h5py", "numpy", "g2p-en")},
        "files": files,
    }
    write_json(existing, manifest)
    if not passed:
        raise ValueError(f"PER entre g2p y las etiquetas de los autores {worst:.2%}: revisa el mapeo "
                         f"en {existing} (concordancia_g2p).")
    return {"totals": totals, "concordancia_g2p": {
        split: {key: value for key, value in item.items() if key != "ejemplos"} for split, item in agreement.items()
    }}


def main() -> int:
    """Carga la configuración y prepara train y val de T15."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    try:
        summary = prepare_t15(cfg)
    except (OSError, ValueError, LookupError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
