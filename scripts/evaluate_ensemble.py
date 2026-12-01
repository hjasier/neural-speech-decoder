"""Evalúa en val el ensamblado de las semillas de una variante causal de la cola.

    python scripts/evaluate_ensemble.py --dry-run
    python scripts/evaluate_ensemble.py

Calcula una vez por semilla los logits causales por bloques de val, los guarda
en caché y promedia sus log-probabilidades frase a frase. Mide el PER voraz y
el WER del trigrama de cada semilla y del ensamblado con cada búsqueda del
perfil, sobre los mismos logits. No entrena ni usa test. Cada decodificación se
guarda al terminarla, así que se puede relanzar tras un corte. Necesita el
runtime y el grafo del trigrama.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_queue import Job
from scripts.tune_speech_trigram import tuning_jobs
from src.data.speech_dataset import SpeechDataset, file_sha256
from src.inference.ctc import decode_ctc
from src.inference.ensemble import average_log_probabilities
from src.inference.speech import OnlineSpeechDecoder
from src.inference.trigram import TrigramDecoder
from src.training.bootstrap import bootstrap_rate_interval
from src.training.metrics import edit_distance
from src.training.speech_online_evaluation import iter_online_trials
from src.training.speech_trigram_evaluation import collect_final_logits, search_word_errors
from src.utils.seed import fijar_seed
from src.utils.tracking import abrir_run, registrar

SPEC_KEYS = {"plan", "variante", "semillas", "split", "evaluacion", "lenguaje", "busquedas",
             "bootstrap", "salida", "tabla"}
ENSEMBLE = "ensamblado"


def ensemble_spec(path: Path, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Lee el perfil; solo val, dos semillas o más y búsquedas que cambian claves conocidas."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError(f"El perfil debe declarar exactamente: {sorted(SPEC_KEYS)}.")
    if spec["split"] != "val":
        raise ValueError("El ensamblado se evalúa en val; test se reserva para la evaluación final.")
    if len(spec["semillas"]) < 2:
        raise ValueError("El ensamblado necesita dos semillas o más.")
    searches = spec["busquedas"]
    if not isinstance(searches, dict) or not searches or ENSEMBLE in searches:
        raise ValueError("busquedas necesita al menos una búsqueda con nombre.")
    allowed = set(base or {}) - {"nbest"}
    for name, changes in searches.items():
        if not isinstance(changes, dict) or (base is not None and set(changes) - allowed) or any(
                type(value) not in (int, float) or not math.isfinite(value) for value in changes.values()):
            raise ValueError(f"La búsqueda {name} solo puede cambiar claves numéricas de la de partida, salvo nbest.")
    if set(spec["bootstrap"]) != {"remuestreos", "confianza", "semilla"}:
        raise ValueError("bootstrap necesita remuestreos, confianza y semilla.")
    return spec


def combine(members: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Ensambla frase a frase; exige las mismas frases, en el mismo orden, en todas las semillas."""
    if len({len(items) for items in members}) != 1:
        raise ValueError("Las semillas no recorren el mismo número de frases.")
    combined = []
    for rows in zip(*members, strict=True):
        first = rows[0]
        keys = ("session", "source_trial_index", "reference_text", "reference_ids")
        if any(any(row[key] != first[key] for key in keys) for row in rows):
            raise ValueError("Las semillas no recorren las mismas frases en el mismo orden.")
        combined.append({**{key: first[key] for key in keys},
                         "logits": average_log_probabilities([row["logits"] for row in rows])})
    return combined


def phone_errors(items: list[dict[str, Any]], blank_id: int) -> tuple[list[int], list[int]]:
    """Errores del decodificado voraz CTC frente a la referencia de fonemas, por frase."""
    errors, totals = [], []
    for item in items:
        logits = item["logits"]
        hypothesis = decode_ctc(logits[None], torch.tensor([logits.shape[0]]), blank_id)[0]
        errors.append(edit_distance(item["reference_ids"], hypothesis))
        totals.append(len(item["reference_ids"]))
    return errors, totals


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _cached_logits(
    job: Job, checkpoint: Path, evaluation: dict[str, Any], split: str, folder: Path, device: torch.device,
) -> tuple[list[dict[str, Any]], tuple[tuple[str, ...], int]]:
    """Logits de val de una semilla; se recalculan si cambian el checkpoint o la evaluación."""
    signature = _hash({"checkpoint": file_sha256(checkpoint), "evaluacion": evaluation})
    path = folder / f"{job.name}.pt"
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["firma"] == signature:
            return state["items"], (tuple(state["phones"]), state["blank_id"])
    decoder = OnlineSpeechDecoder.from_checkpoint(checkpoint, device)
    fijar_seed(decoder.checkpoint.config["experimento"]["seed"])
    dataset = SpeechDataset(copy.deepcopy(decoder.checkpoint.config), split)
    started = perf_counter()
    items = collect_final_logits(decoder, iter_online_trials(dataset, decoder), evaluation,
                                 expected_trials=len(dataset))
    print(f"[ensamblado] {job.name}: logits de {len(items)} frases en {perf_counter() - started:.0f} s.", flush=True)
    vocabulary = (tuple(decoder.checkpoint.phones), decoder.checkpoint.blank_id)
    folder.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"firma": signature, "items": items, "phones": list(vocabulary[0]), "blank_id": vocabulary[1]},
               temporary)
    temporary.replace(path)
    return items, vocabulary


def summarize(
    rows: list[dict[str, Any]], phones: dict[str, tuple[list[int], list[int]]], members: list[str],
    searches: list[str], bootstrap: dict[str, Any],
) -> dict[str, Any]:
    """PER y WER con intervalo por miembro, media entre semillas y diferencia del ensamblado."""
    table = {(row["miembro"], row["busqueda"]): row for row in rows}
    interval = dict(resamples=bootstrap["remuestreos"], confidence=bootstrap["confianza"], seed=bootstrap["semilla"])
    entries = {}
    for member in [*members, ENSEMBLE]:
        if any((member, search) not in table for search in searches):
            raise ValueError("Faltan decodificaciones; relanza el ensamblado para completarlas.")
        entries[member] = {"per": bootstrap_rate_interval(*phones[member], **interval),
                           "wer": {search: bootstrap_rate_interval(table[member, search]["errores_por_frase"],
                                                                   table[member, search]["palabras_por_frase"],
                                                                   **interval) for search in searches}}

    def spread(values: list[float]) -> dict[str, float]:
        return {"media": statistics.mean(values), "desviacion": statistics.stdev(values)}

    seeds = {"per": spread([entries[member]["per"]["rate"] for member in members]),
             "wer": {search: spread([entries[member]["wer"][search]["rate"] for member in members])
                     for search in searches}}
    ensemble = entries[ENSEMBLE]
    return {"scope": "val; ensamblado de log-probabilidades medias, sin ajustar nada sobre él",
            "miembros": members, "busquedas": searches, "frases": ensemble["per"]["trials"],
            "resultados": entries, "semillas": seeds,
            "diferencia_con_media": {"per": ensemble["per"]["rate"] - seeds["per"]["media"],
                                     "wer": {search: ensemble["wer"][search]["rate"] - seeds["wer"][search]["media"]
                                             for search in searches}}}


def _percent(value: float) -> str:
    return f"{100 * value:.2f}".replace(".", ",")


def _cell(result: dict[str, Any]) -> str:
    return f"{_percent(result['rate'])} [{_percent(result['low'])}, {_percent(result['high'])}]"


def render_markdown(summary: dict[str, Any]) -> str:
    """Una fila por semilla, la media entre semillas y el ensamblado; tasas en porcentaje."""
    searches = summary["busquedas"]
    confidence = round(100 * summary["resultados"][ENSEMBLE]["per"]["confidence"])
    lines = ["# Ensamblado de semillas en val", "",
             "Generada por `scripts/evaluate_ensemble.py`; no editar a mano. Media de las log-probabilidades",
             f"de {', '.join(summary['miembros'])}; {summary['frases']} frases. Entre corchetes, intervalo del "
             f"{confidence} % por bootstrap de frases. PER del decodificado voraz CTC.", "",
             "| Modelo | PER (%) | " + " | ".join(f"WER {search} (%)" for search in searches) + " |",
             "|---|" + "---:|" * (len(searches) + 1)]
    for member in summary["miembros"]:
        result = summary["resultados"][member]
        lines.append(f"| {member} | {_cell(result['per'])} | "
                     + " | ".join(_cell(result["wer"][search]) for search in searches) + " |")
    seeds = summary["semillas"]

    def spread(value: dict[str, float]) -> str:
        return f"{_percent(value['media'])} ± {_percent(value['desviacion'])}"

    lines.append(f"| Media de semillas | {spread(seeds['per'])} | "
                 + " | ".join(spread(seeds["wer"][search]) for search in searches) + " |")
    result = summary["resultados"][ENSEMBLE]
    lines.append(f"| **Ensamblado** | {_cell(result['per'])} | "
                 + " | ".join(_cell(result["wer"][search]) for search in searches) + " |")
    difference = summary["diferencia_con_media"]
    lines.append(f"| Ensamblado − media | {_percent(difference['per'])} | "
                 + " | ".join(_percent(difference["wer"][search]) for search in searches) + " |")
    return "\n".join(lines) + "\n"


def load_setup(path: Path) -> dict[str, Any]:
    """Perfil del ensamblado con su evaluación por bloques, su trigrama y sus checkpoints."""
    evaluation_path, language_path = (Path(yaml.safe_load(path.read_text(encoding="utf-8"))[key])
                                      for key in ("evaluacion", "lenguaje"))
    language_spec = yaml.safe_load(language_path.read_text(encoding="utf-8"))
    spec = ensemble_spec(path, language_spec["busqueda"])
    evaluation = yaml.safe_load(evaluation_path.read_text(encoding="utf-8"))
    evaluation["split"] = spec["split"]
    return {"spec": spec, "base": language_spec["busqueda"], "language_spec": language_spec,
            "language_path": language_path, "evaluation": evaluation, "jobs": tuning_jobs(spec)}


def member_logits(setup: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], tuple[tuple[str, ...], int]]:
    """Logits de cada semilla (de la caché si siguen valiendo) y su ensamblado, con el vocabulario común."""
    evaluation, spec = setup["evaluation"], setup["spec"]
    torch.backends.cuda.matmul.allow_tf32 = evaluation["permitir_tf32"]
    torch.backends.cudnn.allow_tf32 = evaluation["permitir_tf32"]
    torch.set_num_threads(evaluation["hilos_cpu"])
    device = torch.device(evaluation["dispositivo"])
    items, vocabularies = {}, set()
    for job, checkpoint in setup["jobs"]:
        items[job.name], vocabulary = _cached_logits(job, checkpoint, evaluation, spec["split"],
                                                     Path(spec["salida"]) / "logits", device)
        vocabularies.add(vocabulary)
    if len(vocabularies) != 1:
        raise ValueError("Las semillas no comparten vocabulario de fonemas.")
    items[ENSEMBLE] = combine([items[job.name] for job, _ in setup["jobs"]])
    return items, vocabularies.pop()


def main() -> int:
    """Calcula o reutiliza los logits, decodifica lo que falte y escribe la tabla en W&B."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final/ensamblado.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="muestra semillas y decodificaciones pendientes")
    args = parser.parse_args()
    try:
        setup = load_setup(args.config)
    except (OSError, ValueError, LookupError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    spec, base, language_spec, evaluation, jobs = (setup[key] for key in
                                                   ("spec", "base", "language_spec", "evaluation", "jobs"))
    language_path = setup["language_path"]
    members = [job.name for job, _ in jobs]
    searches = list(spec["busquedas"])
    output = Path(spec["salida"])
    results_path = output / "resultados.jsonl"
    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line] \
        if results_path.is_file() else []
    signature = _hash({"checkpoints": [file_sha256(checkpoint) for _, checkpoint in jobs],
                       "evaluacion": evaluation, "lenguaje": language_spec, "busquedas": spec["busquedas"]})
    if any(row["firma"] != signature for row in rows):
        print(f"error: {results_path} es de otros checkpoints o perfiles; usa otra salida.", file=sys.stderr)
        return 2
    done = {(row["miembro"], row["busqueda"]) for row in rows}
    pending = [(member, search) for member in [*members, ENSEMBLE] for search in searches
               if (member, search) not in done]
    if args.dry_run:
        for job, checkpoint in jobs:
            print(f"{job.name}: {checkpoint}")
        print(f"decodificaciones pendientes: {len(pending)} de {(len(members) + 1) * len(searches)}")
        return 0
    output.mkdir(parents=True, exist_ok=True)
    language = None
    try:
        items, (phones_vocabulary, blank_id) = member_logits(setup)
        phones = {member: phone_errors(items[member], blank_id) for member in [*members, ENSEMBLE]}
        with results_path.open("a", encoding="utf-8") as stream:
            for member, search in pending:
                if language is None:
                    language = TrigramDecoder(language_spec, phones_vocabulary, blank_id,
                                              log_path=output / "trigram_worker.log")
                language.configure({**base, **spec["busquedas"][search]})
                started = perf_counter()
                errors, words = search_word_errors(language, items[member])
                row = {"firma": signature, "miembro": member, "busqueda": search,
                       "parametros": {**base, **spec["busquedas"][search]}, "errores": sum(errors),
                       "palabras": sum(words), "segundos": perf_counter() - started,
                       "errores_por_frase": errors, "palabras_por_frase": words}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
                print(f"[ensamblado] {member} {search}: WER={row['errores'] / row['palabras']:.2%} "
                      f"en {row['segundos']:.0f} s.", flush=True)
    except (OSError, ValueError, LookupError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if language is not None:
            language.close()
    summary = summarize(rows, phones, members, searches, spec["bootstrap"])
    summary.update(config=spec, busqueda_base=base, results_sha256=file_sha256(results_path),
                   config_sha256=file_sha256(args.config), language_config_sha256=file_sha256(language_path),
                   checkpoints={job.name: str(checkpoint) for job, checkpoint in jobs})
    prefix = Path(spec["tabla"])
    prefix.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(summary)
    # Un relanzamiento sin decodificaciones nuevas no abre otro run de W&B.
    if pending or not prefix.with_suffix(".json").is_file():
        cfg = copy.deepcopy(jobs[0][0].config)
        cfg["experimento"]["nombre"] = f"{spec['variante']}_ensamblado_{spec['split']}"
        cfg["ensamblado"] = {"perfil": spec, "busqueda_base": base}
        run = abrir_run(cfg)
        try:
            ensemble = summary["resultados"][ENSEMBLE]
            registrar(run, {"ensamblado/per": ensemble["per"]["rate"],
                            **{f"ensamblado/wer_{search}": ensemble["wer"][search]["rate"] for search in searches}})
            run.summary.update({"ensamblado/miembros": len(members), "ensamblado/actualizaciones": 0,
                                "ensamblado/test_evaluado": False})
            summary["wandb_run_id"] = run.id
        except BaseException:
            run.finish(exit_code=1)
            raise
        run.finish()
    else:
        summary["wandb_run_id"] = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8")).get("wandb_run_id")
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Tabla: {prefix.with_suffix('.json')} y {prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
