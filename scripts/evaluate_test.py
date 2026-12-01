"""Evalúa una sola vez en test de T12 los sistemas fijados en val.

    python scripts/evaluate_test.py --dry-run
    python scripts/evaluate_test.py --evaluar-test

Para cada checkpoint calcula una vez los logits causales por bloques de test y
los guarda en caché. Mide el PER voraz y el WER del trigrama de cada sistema del
perfil: semillas sueltas, su ensamblado y el ensamblado reordenado con el LLM,
con los pesos elegidos en val. Añade las diferencias pareadas declaradas en el
perfil. No elige nada sobre test ni imprime cifras hasta el final. Se puede
relanzar tras un corte; al terminar sella la carpeta de salida y no vuelve a
evaluar. Necesita el runtime y el grafo del trigrama, y GPU para el LLM.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_ensemble import _cached_logits, combine, phone_errors
from scripts.export_trigram_nbest import nbest_rows
from scripts.rescore_nbest import load_language_model, rescoring_spec, score_lists
from scripts.train_text_decoder import load_config
from scripts.tune_speech_trigram import tuning_jobs
from src.data.speech_dataset import file_sha256
from src.inference.ctc import decode_ctc
from src.inference.trigram import TrigramDecoder
from src.training.bootstrap import bootstrap_rate_interval, paired_rate_difference
from src.training.nbest_rescoring import WEIGHTS, CandidateTable
from src.training.speech_trigram_evaluation import search_word_errors
from src.utils.seed import fijar_seed
from src.utils.tracking import abrir_run, registrar

SPEC_KEYS = {"split", "evaluacion", "lenguaje", "busquedas", "modelos", "sistemas", "comparaciones", "bootstrap",
             "salida", "tabla", "wandb"}
MODEL_KEYS = {"plan", "variante", "semillas"}
SYSTEM_KEYS = {"nombre", "modelo", "busqueda", "ensamblado", "reordenamiento"}
SEALED = "sellado.json"


def read_test_spec(path: Path) -> dict[str, Any]:
    """Lee el perfil: solo test, sistemas con nombre único y comparaciones entre ellos."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError(f"El perfil debe declarar exactamente: {sorted(SPEC_KEYS)}.")
    if spec["split"] != "test":
        raise ValueError("Este evaluador es solo para test; val tiene sus propios scripts.")
    searches = spec["busquedas"]
    if not isinstance(searches, dict) or not searches or any(
            not isinstance(changes, dict) or any(key == "nbest" or type(value) not in (int, float)
                                                 or not math.isfinite(value) for key, value in changes.items())
            for changes in searches.values()):
        raise ValueError("Cada búsqueda cambia claves numéricas de la de partida, salvo nbest.")
    models = spec["modelos"]
    if not isinstance(models, dict) or not models or any(
            not isinstance(model, dict) or set(model) != MODEL_KEYS or not model["semillas"]
            for model in models.values()):
        raise ValueError(f"Cada modelo declara exactamente: {sorted(MODEL_KEYS)}.")
    systems = spec["sistemas"]
    names = [system.get("nombre") for system in systems] if isinstance(systems, list) else []
    if not names or len(set(names)) != len(names):
        raise ValueError("sistemas necesita una lista con nombres únicos.")
    for system in systems:
        if set(system) != SYSTEM_KEYS or system["modelo"] not in models or system["busqueda"] not in searches:
            raise ValueError(f"El sistema {system['nombre']} declara {sorted(SYSTEM_KEYS)} con modelo y búsqueda "
                             "del perfil.")
        if type(system["ensamblado"]) is not bool or (system["ensamblado"]
                                                      and len(models[system["modelo"]]["semillas"]) < 2):
            raise ValueError(f"El sistema {system['nombre']} solo ensambla con dos semillas o más.")
        rescoring = system["reordenamiento"]
        if rescoring is not None and (not system["ensamblado"] or not isinstance(rescoring, dict)
                                      or set(rescoring) != {"perfil", "pesos"}):
            raise ValueError(f"El reordenamiento de {system['nombre']} va sobre un ensamblado, con perfil y pesos.")
    if not spec["comparaciones"] or any(
            not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1] or set(pair) - set(names)
            for pair in spec["comparaciones"]):
        raise ValueError("Cada comparación es [sistema, frente a] entre dos sistemas distintos del perfil.")
    if set(spec["bootstrap"]) != {"remuestreos", "confianza", "semilla"}:
        raise ValueError("bootstrap necesita remuestreos, confianza y semilla.")
    return spec


def rescoring_setup(system: dict[str, Any]) -> dict[str, Any]:
    """Perfil del LLM y pesos elegidos en val con ese mismo perfil, sin tocar test."""
    profile = Path(system["reordenamiento"]["perfil"])
    spec = rescoring_spec(profile)
    chosen = json.loads(Path(system["reordenamiento"]["pesos"]).read_text(encoding="utf-8"))
    if chosen.get("split") != "val" or chosen.get("test_evaluated") is not False:
        raise ValueError(f"Los pesos de {system['nombre']} deben venir de val.")
    if chosen.get("config_sha256") != file_sha256(profile):
        raise ValueError(f"Los pesos de {system['nombre']} no se eligieron con {profile} tal como está ahora.")
    if set(chosen["pesos_elegidos"]) != set(WEIGHTS):
        raise ValueError(f"Los pesos de {system['nombre']} deben declarar {list(WEIGHTS)}.")
    adapter = None
    if spec["adaptador"] is not None:
        adapter = {path.name: file_sha256(path) for path in sorted(Path(spec["adaptador"]).glob("adapter_*"))}
        if not adapter:
            raise ValueError(f"No hay adaptador en {spec['adaptador']}.")
    return {"spec": spec, "weights": {key: float(chosen["pesos_elegidos"][key]) for key in WEIGHTS},
            "nbest": int(chosen["nbest"]), "profile_sha256": file_sha256(profile), "adapter": adapter}


def members(system: dict[str, Any], jobs: dict[str, list[tuple[Any, Path]]]) -> list[str]:
    """Nombres de lo que se mide en un sistema: cada semilla, o el ensamblado de todas."""
    if system["ensamblado"]:
        return [f"{system['modelo']}_ensamblado"]
    return [job.name for job, _ in jobs[system["modelo"]]]


def greedy_phones(items: list[dict[str, Any]], phones: tuple[str, ...], blank_id: int) -> list[str]:
    """Fonemas del decodificado voraz CTC de cada frase, separados por espacios."""
    output = []
    for item in items:
        logits = item["logits"]
        hypothesis = decode_ctc(logits[None], torch.tensor([logits.shape[0]]), blank_id)[0]
        output.append(" ".join(phones[phone] for phone in hypothesis))
    return output


def _interval(errors: list[int], totals: list[int], bootstrap: dict[str, Any]) -> dict[str, Any]:
    return bootstrap_rate_interval(errors, totals, resamples=bootstrap["remuestreos"],
                                   confidence=bootstrap["confianza"], seed=bootstrap["semilla"])


def summarize_test(
    spec: dict[str, Any], names: dict[str, list[str]], words: dict[tuple[str, str], dict[str, list[int]]],
    phones: dict[str, tuple[list[int], list[int]]],
) -> dict[str, Any]:
    """PER y WER de cada sistema y de sus semillas, y las diferencias pareadas del perfil."""
    boot = spec["bootstrap"]
    references = {tuple(row["palabras_por_frase"]) for row in words.values()}
    phone_totals = {tuple(totals) for _, totals in phones.values()}
    if len(references) != 1 or len(phone_totals) != 1:
        raise ValueError("Todos los sistemas deben recorrer las mismas frases de test.")
    word_totals, phone_total = list(references.pop()), list(phone_totals.pop())
    systems = {}
    for system in spec["sistemas"]:
        name = system["nombre"]
        rescored = system["reordenamiento"] is not None
        rows = {}
        for member in names[name]:
            rows[member] = {"wer": _interval(words[name, member]["errores_por_frase"], word_totals, boot),
                            "per": _interval(phones[member][0], phone_total, boot)}
        entry = {"modelo": system["modelo"], "busqueda": system["busqueda"], "ensamblado": system["ensamblado"],
                 "reordenado": rescored, "por_miembro": rows}
        for metric in ("wer", "per"):
            rates = [row[metric]["rate"] for row in rows.values()]
            entry[metric] = {"media": statistics.mean(rates),
                             "desviacion": statistics.stdev(rates) if len(rates) > 1 else None}
        systems[name] = entry

    def errors(name: str, metric: str) -> list[list[int]]:
        if metric == "wer":
            return [words[name, member]["errores_por_frase"] for member in names[name]]
        return [phones[member][0] for member in names[name]]

    comparisons = []
    for system, reference in spec["comparaciones"]:
        result = {"sistema": system, "frente_a": reference}
        for metric, totals in (("per", phone_total), ("wer", word_totals)):
            result[metric] = paired_rate_difference(errors(system, metric), errors(reference, metric), totals,
                                                    resamples=boot["remuestreos"], confidence=boot["confianza"],
                                                    seed=boot["semilla"])
        comparisons.append(result)
    return {"split": "test", "test_evaluated": True, "frases": len(word_totals), "palabras": sum(word_totals),
            "fonemas": sum(phone_total), "sistemas": systems, "comparaciones": comparisons, "bootstrap": boot}


def _percent(value: float) -> str:
    return f"{100 * value:.2f}".replace(".", ",")


def _points(value: float) -> str:
    return f"{100 * value:+.2f}".replace(".", ",").replace("-", "−")


def _cell(entry: dict[str, Any], metric: str) -> str:
    if entry["ensamblado"]:
        (row,) = entry["por_miembro"].values()
        value = row[metric]
        return f"{_percent(value['rate'])} [{_percent(value['low'])}, {_percent(value['high'])}]"
    summary = entry[metric]
    return f"{_percent(summary['media'])} ± {_percent(summary['desviacion'] or 0.0)}"


def render_markdown(summary: dict[str, Any]) -> str:
    """Tabla principal, semillas y diferencias pareadas; sin interpretación."""
    confidence = f"{summary['bootstrap']['confianza'] * 100:.0f} %"
    lines = ["# Evaluación de test de T12", "",
             "Generada por `scripts/evaluate_test.py`; no editar a mano. Evaluación única de los sistemas",
             f"fijados en val, {summary['frases']} frases de test. Con varias semillas, media ± desviación;",
             f"con un modelo, intervalo del {confidence} por bootstrap de frases. PER del decodificado voraz CTC:",
             "el reordenamiento con el LLM cambia las palabras, no los fonemas.", "",
             "| Sistema | Modelo | Búsqueda | Ensamblado | LLM | PER (%) | WER (%) |",
             "|---|---|---|---|---|---:|---:|"]
    for name, entry in summary["sistemas"].items():
        lines.append(f"| {name} | {entry['modelo']} | {entry['busqueda']} | {'sí' if entry['ensamblado'] else 'no'} | "
                     f"{'sí' if entry['reordenado'] else 'no'} | {_cell(entry, 'per')} | {_cell(entry, 'wer')} |")
    lines += ["", "## Por semilla", "", "| Sistema | Semilla | PER (%) | WER (%) |", "|---|---|---:|---:|"]
    for name, entry in summary["sistemas"].items():
        if entry["ensamblado"]:
            continue
        for member, row in entry["por_miembro"].items():
            lines.append(f"| {name} | {member} | "
                         + " | ".join(f"{_percent(row[metric]['rate'])} [{_percent(row[metric]['low'])}, "
                                      f"{_percent(row[metric]['high'])}]" for metric in ("per", "wer")) + " |")
    lines += ["", "## Diferencias pareadas", "",
              f"Sistema menos referencia, en puntos; negativo favorece al sistema. Intervalo del {confidence} por",
              "bootstrap pareado de frases; entre paréntesis, fracción de remuestreos con diferencia negativa.", "",
              "| Sistema | Frente a | PER | WER |", "|---|---|---:|---:|"]
    for result in summary["comparaciones"]:
        cells = [f"{_points(result[metric]['difference'])} [{_points(result[metric]['low'])}, "
                 f"{_points(result[metric]['high'])}] ({result[metric]['negative_fraction']:.3f})".replace(".", ",")
                 for metric in ("per", "wer")]
        lines.append(f"| {result['sistema']} | {result['frente_a']} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def main() -> int:
    """Comprueba el perfil, evalúa lo que falte, escribe la tabla, la registra en W&B y sella la salida."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final/test.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="comprueba perfiles y checkpoints sin abrir test")
    parser.add_argument("--evaluar-test", action="store_true", help="confirma que se evalúa test")
    args = parser.parse_args()
    try:
        spec = read_test_spec(args.config)
        output = Path(spec["salida"])
        if (output / SEALED).is_file():
            sealed = json.loads((output / SEALED).read_text(encoding="utf-8"))
            print(f"Test ya se evaluó el {sealed['fecha']}; tabla en {sealed['tabla']}. No se repite.")
            return 0 if args.dry_run else 3
        evaluation = yaml.safe_load(Path(spec["evaluacion"]).read_text(encoding="utf-8"))
        evaluation["split"] = spec["split"]
        language_spec = yaml.safe_load(Path(spec["lenguaje"]).read_text(encoding="utf-8"))
        base = language_spec["busqueda"]
        for name, changes in spec["busquedas"].items():
            if set(changes) - set(base):
                raise ValueError(f"La búsqueda {name} cambia claves que no tiene la de partida.")
        jobs = {name: tuning_jobs(model) for name, model in spec["modelos"].items()}
        rescorings = {system["nombre"]: rescoring_setup(system) for system in spec["sistemas"]
                      if system["reordenamiento"] is not None}
        names = {system["nombre"]: members(system, jobs) for system in spec["sistemas"]}
        signature = _hash({"perfil": {key: spec[key] for key in SPEC_KEYS - {"salida", "tabla", "wandb"}},
                           "checkpoints": {name: [file_sha256(path) for _, path in model_jobs]
                                           for name, model_jobs in jobs.items()},
                           "evaluacion": evaluation, "lenguaje": language_spec,
                           "reordenamiento": {name: {key: value for key, value in setup.items() if key != "spec"}
                                              for name, setup in rescorings.items()}})
        stored = output / "firma.json"
        if stored.is_file() and json.loads(stored.read_text(encoding="utf-8"))["firma"] != signature:
            raise ValueError(f"{output} tiene una evaluación a medias con otros sistemas o checkpoints; no se mezcla.")
        results_path = output / "decodificaciones.jsonl"
        rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line] \
            if results_path.is_file() else []
        done = {(row["sistema"], row["miembro"]) for row in rows}
        pending = [(name, member) for name, group in names.items() for member in group if (name, member) not in done]
        for name, model_jobs in jobs.items():
            for job, path in model_jobs:
                print(f"{name}: {job.name} ({path})")
        for system in spec["sistemas"]:
            extra = (f", LLM con pesos {rescorings[system['nombre']]['weights']}"
                     if system["reordenamiento"] is not None else "")
            print(f"sistema {system['nombre']}: {', '.join(names[system['nombre']])}; búsqueda "
                  f"{system['busqueda']}{extra}")
        print(f"decodificaciones pendientes: {len(pending)} de {sum(map(len, names.values()))}")
        if args.dry_run:
            return 0
        if not args.evaluar_test:
            raise ValueError("Falta --evaluar-test: test se evalúa una sola vez, con los sistemas ya fijados.")
    except (OSError, ValueError, LookupError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    torch.backends.cuda.matmul.allow_tf32 = evaluation["permitir_tf32"]
    torch.backends.cudnn.allow_tf32 = evaluation["permitir_tf32"]
    torch.set_num_threads(evaluation["hilos_cpu"])
    device = torch.device(evaluation["dispositivo"])
    output.mkdir(parents=True, exist_ok=True)
    stored.write_text(json.dumps({"firma": signature}) + "\n", encoding="utf-8")
    language = None
    try:
        items, vocabularies = {}, set()
        for model_jobs in jobs.values():
            for job, path in model_jobs:
                items[job.name], vocabulary = _cached_logits(job, path, evaluation, spec["split"],
                                                             output / "logits", device)
                vocabularies.add(vocabulary)
        if len(vocabularies) != 1:
            raise ValueError("Los modelos no comparten vocabulario de fonemas.")
        (phone_symbols, blank_id), = vocabularies
        for system in spec["sistemas"]:
            if system["ensamblado"]:
                items[names[system["nombre"]][0]] = combine([items[job.name] for job, _ in jobs[system["modelo"]]])
        phones = {member: phone_errors(items[member], blank_id) for group in names.values() for member in group}
        with results_path.open("a", encoding="utf-8") as stream:
            for name, member in pending:
                system = next(system for system in spec["sistemas"] if system["nombre"] == name)
                if language is None:
                    language = TrigramDecoder(language_spec, phone_symbols, blank_id,
                                              log_path=output / "trigram_worker.log")
                search = {**base, **spec["busquedas"][system["busqueda"]]}
                started = perf_counter()
                if system["reordenamiento"] is None:
                    language.configure(search)
                    errors, words = search_word_errors(language, items[member])
                else:
                    errors, words = _rescored_errors(language, search, rescorings[name], items[member], member,
                                                     phone_symbols, blank_id, output / name)
                row = {"firma": signature, "sistema": name, "miembro": member, "busqueda": search,
                       "segundos": perf_counter() - started, "errores_por_frase": errors, "palabras_por_frase": words}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
                print(f"[test] {name} / {member}: hecho en {row['segundos']:.0f} s.", flush=True)
    except (OSError, ValueError, LookupError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if language is not None:
            language.close()
    words_by_member = {(row["sistema"], row["miembro"]): row for row in rows}
    summary = summarize_test(spec, names, words_by_member, phones)
    summary.update(config=spec, config_sha256=file_sha256(args.config), firma=signature,
                   results_sha256=file_sha256(results_path),
                   checkpoints={name: {job.name: str(path) for job, path in model_jobs}
                                for name, model_jobs in jobs.items()},
                   reordenamiento={name: {key: value for key, value in setup.items() if key != "spec"}
                                   for name, setup in rescorings.items()})
    cfg = {"experimento": {"nombre": "t12_final_test"}, "modelo": {"nombre": "evaluacion_test"},
           "wandb": spec["wandb"], "test": spec}
    run = abrir_run(cfg)
    if run is not None:
        try:
            registrar(run, {f"test/{name}/{metric}": entry[metric]["media"] for name, entry in summary["sistemas"].items()
                            for metric in ("per", "wer")})
            run.summary.update({"test/frases": summary["frases"], "test/actualizaciones": 0, "test/evaluado": True})
            summary["wandb_run_id"] = run.id
        except BaseException:
            run.finish(exit_code=1)
            raise
        run.finish()
    prefix = Path(spec["tabla"])
    prefix.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(summary)
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
    (output / SEALED).write_text(json.dumps(
        {"fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"), "firma": signature,
         "tabla": str(prefix.with_suffix(".md")), "tabla_sha256": file_sha256(prefix.with_suffix(".json")),
         "wandb_run_id": summary.get("wandb_run_id")}, indent=2) + "\n", encoding="utf-8")
    print(markdown)
    print(f"Tabla: {prefix.with_suffix('.json')} y {prefix.with_suffix('.md')}. Salida sellada en {output / SEALED}.")
    return 0


def _rescored_errors(
    language: TrigramDecoder, search: dict[str, Any], setup: dict[str, Any], items: list[dict[str, Any]],
    member: str, phone_symbols: tuple[str, ...], blank_id: int, folder: Path,
) -> tuple[list[int], list[int]]:
    """N mejores del trigrama, puntuadas con el LLM y elegidas con los pesos de val."""
    folder.mkdir(parents=True, exist_ok=True)
    lists_path, scores_path = folder / "nbest.jsonl", folder / "puntuaciones.jsonl"
    if lists_path.is_file():
        rows = [json.loads(line) for line in lists_path.read_text(encoding="utf-8").splitlines() if line]
    else:
        language.configure({**search, "nbest": setup["nbest"]})
        rows = nbest_rows(language, items, member, None, split="test")
        partial = lists_path.with_name(lists_path.name + ".part")
        partial.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
        partial.replace(lists_path)
    spec = setup["spec"]
    if scores_path.is_file():
        scores = [json.loads(line) for line in scores_path.read_text(encoding="utf-8").splitlines() if line]
    else:
        device = torch.device(spec["ejecucion"]["dispositivo"])
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("El LLM pide CUDA, pero no está disponible.")
        fijar_seed(spec["experimento"]["seed"])
        decoder = load_config(Path(spec["decodificador"]))
        model, tokenizer, _ = load_language_model(spec, decoder, device)
        greedy = dict(zip(((member, item["session"], item["source_trial_index"]) for item in items),
                          greedy_phones(items, phone_symbols, blank_id)))
        scores = score_lists(model, tokenizer, rows, greedy, spec, decoder, device, {})
        del model
        partial = scores_path.with_name(scores_path.name + ".part")
        partial.write_text("".join(json.dumps(item) + "\n" for item in scores), encoding="utf-8")
        partial.replace(scores_path)
    for row, values in zip(rows, scores, strict=True):
        for candidate, (llm, conditional) in zip(row["candidates"], values, strict=True):
            candidate["llm"], candidate["condicionada"] = llm or 0.0, conditional or 0.0
    table = CandidateTable(rows)
    return table.errors_for(setup["weights"]).tolist(), table.words.tolist()


if __name__ == "__main__":
    raise SystemExit(main())
