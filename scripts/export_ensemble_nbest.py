"""Exporta en val las N mejores frases del trigrama para el ensamblado de semillas.

    python scripts/export_ensemble_nbest.py --dry-run
    python scripts/export_ensemble_nbest.py

Toma los logits de cada semilla de la caché de scripts/evaluate_ensemble.py,
los ensambla y los decodifica con una de sus búsquedas pidiendo `nbest`
candidatas. Escribe las listas con el formato de scripts/export_trigram_nbest.py
y los fonemas voraces del ensamblado con el de los pares, para que
scripts/rescore_nbest.py los puntúe sin cambios. No entrena ni usa test.
Necesita el runtime y el grafo del trigrama.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import torch
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_ensemble import ENSEMBLE, load_setup, member_logits
from scripts.export_trigram_nbest import nbest_rows, render_markdown, summarize_rows
from src.data.speech_dataset import file_sha256
from src.inference.ctc import decode_ctc
from src.inference.trigram import TrigramDecoder

SPEC_KEYS = {"ensamblado", "busqueda", "nbest", "bootstrap", "salida", "pares", "tabla"}
LISTING = f"{ENSEMBLE}.jsonl"


def ensemble_nbest_spec(path: Path) -> dict[str, Any]:
    """Lee el perfil; al menos dos candidatas."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError(f"El perfil debe declarar exactamente: {sorted(SPEC_KEYS)}.")
    if type(spec["nbest"]) is not int or spec["nbest"] < 2:
        raise ValueError("nbest debe ser un entero mayor que 1.")
    if set(spec["bootstrap"]) != {"remuestreos", "confianza", "semilla"}:
        raise ValueError("bootstrap necesita remuestreos, confianza y semilla.")
    return spec


def greedy_pairs(items: list[dict[str, Any]], phones: tuple[str, ...], blank_id: int) -> list[dict[str, Any]]:
    """Fonemas del decodificado voraz CTC por frase, con el formato de los pares de val."""
    rows = []
    for item in items:
        logits = item["logits"]
        hypothesis = decode_ctc(logits[None], torch.tensor([logits.shape[0]]), blank_id)[0]
        rows.append({"split": "val", "model": ENSEMBLE, "session": item["session"],
                     "source_trial_index": item["source_trial_index"],
                     "phones": " ".join(phones[phone] for phone in hypothesis),
                     "reference_phones": " ".join(phones[phone] for phone in item["reference_ids"]),
                     "reference_text": item["reference_text"]})
    return rows


def _write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    partial.replace(path)


def main() -> int:
    """Exporta las listas y los fonemas que falten y escribe sus manifiestos y la tabla."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final/nbest_ensamblado.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="comprueba perfiles y caché sin decodificar")
    args = parser.parse_args()
    language = None
    try:
        spec = ensemble_nbest_spec(args.config)
        ensemble_path = Path(spec["ensamblado"])
        setup = load_setup(ensemble_path)
        searches = setup["spec"]["busquedas"]
        if spec["busqueda"] not in searches:
            raise ValueError(f"La búsqueda {spec['busqueda']} no está en {ensemble_path}.")
        search = {**setup["base"], **searches[spec["busqueda"]], "nbest": spec["nbest"]}
        output, pairs_root = Path(spec["salida"]), Path(spec["pares"])
        cache = Path(setup["spec"]["salida"]) / "logits"
        for job, checkpoint in setup["jobs"]:
            state = "en caché" if (cache / f"{job.name}.pt").is_file() else "sin caché, se calculará"
            print(f"{job.name}: {state} ({checkpoint})")
        print(f"listas: {'exportadas' if (output / LISTING).is_file() else 'pendientes'}; búsqueda {search}")
        if args.dry_run:
            return 0
        items, (phones, blank_id) = member_logits(setup)
        combined = items[ENSEMBLE]
        if not (output / LISTING).is_file():
            started = perf_counter()
            language = TrigramDecoder(setup["language_spec"], phones, blank_id, log_path=output / "trigram_worker.log")
            language.configure(search)
            _write_lines(output / LISTING, nbest_rows(language, combined, ENSEMBLE, None))
            print(f"[nbest] {ENSEMBLE}: {len(combined)} frases en {perf_counter() - started:.0f} s.", flush=True)
        _write_lines(pairs_root / "val.jsonl", greedy_pairs(combined, phones, blank_id))
        checkpoints = {job.name: file_sha256(checkpoint) for job, checkpoint in setup["jobs"]}
        origin = {"config": spec, "config_sha256": file_sha256(args.config),
                  "ensamblado_config_sha256": file_sha256(ensemble_path), "checkpoints_sha256": checkpoints}
        (pairs_root / "manifest.json").write_text(json.dumps(
            {"format_version": 1, "scope": "fonemas voraces del ensamblado en val; sin test",
             "files": {"val.jsonl": file_sha256(pairs_root / "val.jsonl")}, **origin},
            indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rows = [json.loads(line) for line in (output / LISTING).read_text(encoding="utf-8").splitlines() if line]
        summary = {"split": "val", "test_evaluated": False, "nbest": spec["nbest"], "busqueda": search,
                   "por_modelo": {ENSEMBLE: summarize_rows(rows, spec)},
                   "files": {LISTING: file_sha256(output / LISTING)}, **origin}
        (output / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
                                              + "\n", encoding="utf-8")
        prefix = Path(spec["tabla"])
        prefix.parent.mkdir(parents=True, exist_ok=True)
        markdown = render_markdown(summary, f"la búsqueda {spec['busqueda']} sobre el ensamblado")
        prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
        prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
                                               + "\n", encoding="utf-8")
    except (OSError, ValueError, LookupError, RuntimeError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if language is not None:
            language.close()
    print(markdown)
    print(f"Listas: {output}. Fonemas: {pairs_root}. Tabla: {prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
