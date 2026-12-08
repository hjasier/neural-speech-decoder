"""Exporta las N mejores frases del trigrama en val para reordenarlas con un LLM.

    python scripts/export_trigram_nbest.py --dry-run
    python scripts/export_trigram_nbest.py

Por cada semilla de la variante calcula los logits causales de val, como el
ajuste del trigrama, y los decodifica con la búsqueda de partida pidiendo
`nbest` candidatas, con sus puntuaciones acústica y del trigrama. Guarda cada
semilla al terminarla, así que se puede relanzar tras un corte. No entrena ni
usa test. Necesita el runtime y el grafo del trigrama.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.tune_speech_trigram import tuning_jobs
from src.data.speech_dataset import SpeechDataset, file_sha256
from src.inference.speech import OnlineSpeechDecoder
from src.inference.trigram import TrigramDecoder
from src.training.bootstrap import bootstrap_rate_interval
from src.training.nbest_rescoring import oracle_word_errors
from src.training.speech_online_evaluation import iter_online_trials
from src.training.speech_trigram_evaluation import collect_final_logits, word_error_counts
from src.utils.seed import fijar_seed

SPEC_KEYS = {"plan", "variante", "semillas", "split", "evaluacion", "lenguaje", "nbest", "bootstrap", "salida", "tabla"}


def nbest_spec(path: Path) -> dict[str, Any]:
    """Lee el perfil; solo val y al menos dos candidatas."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError(f"El perfil debe declarar exactamente: {sorted(SPEC_KEYS)}.")
    if spec["split"] != "val":
        raise ValueError("Las listas se exportan solo de val; test se reserva para la evaluación final.")
    if type(spec["nbest"]) is not int or spec["nbest"] < 2:
        raise ValueError("nbest debe ser un entero mayor que 1.")
    return spec


def nbest_rows(
    language: TrigramDecoder, items: list[dict[str, Any]], job_name: str, seed: int | None, split: str = "val",
) -> list[dict[str, Any]]:
    """Candidatas de cada frase en el orden del WFST, con sus dos puntuaciones."""
    rows = []
    for item in items:
        stream = language.start()
        stream.push(item["logits"])
        stream.finish()
        candidates = [{"sentence": hypothesis.sentence, "acoustic_score": hypothesis.acoustic_score,
                       "language_score": hypothesis.language_score} for hypothesis in stream.candidates]
        if not candidates:
            candidates = [{"sentence": "", "acoustic_score": 0.0, "language_score": 0.0}]
        rows.append({"split": split, "model": job_name, "seed": seed, "session": item["session"],
                     "source_trial_index": item["source_trial_index"], "reference_text": item["reference_text"],
                     "candidates": candidates})
    return rows


def summarize_rows(rows: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    """WER de la primera candidata y del oráculo, con intervalo, y otras comprobaciones."""
    top = [word_error_counts(row["reference_text"], row["candidates"][0]["sentence"]) for row in rows]
    words = [item[1] for item in top]
    oracle = [oracle_word_errors(row) for row in rows]
    boot = spec["bootstrap"]

    def interval(errors: list[int]) -> dict[str, Any]:
        return bootstrap_rate_interval(errors, words, resamples=boot["remuestreos"], confidence=boot["confianza"],
                                       seed=boot["semilla"])

    first_is_best = sum(max(range(len(row["candidates"])), key=lambda index: (
        row["candidates"][index]["acoustic_score"] + row["candidates"][index]["language_score"], -index)) == 0
        for row in rows)
    return {"frases": len(rows), "palabras": sum(words), "wer_primera": interval([item[0] for item in top]),
            "wer_oraculo": interval(oracle),
            "candidatas_media": sum(len(row["candidates"]) for row in rows) / len(rows),
            "primera_maximiza_suma": first_is_best / len(rows)}


def render_markdown(summary: dict[str, Any], search: str = "la búsqueda de partida") -> str:
    """Una fila por semilla; sin interpretación."""
    def percent(value: float) -> str:
        return f"{100 * value:.2f}".replace(".", ",")

    lines = ["# Línea A: N mejores frases del trigrama en val", "",
             f"N = {summary['nbest']} con {search}. Primera: la que devuelve el trigrama. "
             "Oráculo: la candidata de menos errores, el mínimo alcanzable reordenando.", "",
             "| Semilla | WER primera (%) | WER oráculo (%) | Candidatas por frase | Primera = máx. acústica + trigrama |",
             "|---|---:|---:|---:|---:|"]
    for name, value in summary["por_modelo"].items():
        top, oracle = value["wer_primera"], value["wer_oraculo"]
        lines.append(f"| {name} | {percent(top['rate'])} [{percent(top['low'])}; {percent(top['high'])}] | "
                     f"{percent(oracle['rate'])} [{percent(oracle['low'])}; {percent(oracle['high'])}] | "
                     f"{value['candidatas_media']:.1f} | {percent(value['primera_maximiza_suma'])} % |")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Exporta lo que falte, escribe el manifiesto y la tabla."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final/nbest_trigrama.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="muestra semillas pendientes sin decodificar")
    args = parser.parse_args()
    language = None
    try:
        spec = nbest_spec(args.config)
        evaluation = yaml.safe_load(Path(spec["evaluacion"]).read_text(encoding="utf-8"))
        language_spec = yaml.safe_load(Path(spec["lenguaje"]).read_text(encoding="utf-8"))
        evaluation["split"] = spec["split"]
        search = {**language_spec["busqueda"], "nbest": spec["nbest"]}
        jobs = tuning_jobs(spec)
        output = Path(spec["salida"])
        pending = [(job, checkpoint) for job, checkpoint in jobs if not (output / f"{job.name}.jsonl").is_file()]
        for job, checkpoint in jobs:
            print(f"{job.name}: {'pendiente' if (job, checkpoint) in pending else 'exportada'} ({checkpoint})")
        if args.dry_run:
            return 0
        torch.backends.cuda.matmul.allow_tf32 = evaluation["permitir_tf32"]
        torch.backends.cudnn.allow_tf32 = evaluation["permitir_tf32"]
        torch.set_num_threads(evaluation["hilos_cpu"])
        device = torch.device(evaluation["dispositivo"])
        output.mkdir(parents=True, exist_ok=True)
        for job, checkpoint in pending:
            decoder = OnlineSpeechDecoder.from_checkpoint(checkpoint, device)
            fijar_seed(decoder.checkpoint.config["experimento"]["seed"])
            dataset = SpeechDataset(copy.deepcopy(decoder.checkpoint.config), spec["split"])
            started = perf_counter()
            items = collect_final_logits(decoder, iter_online_trials(dataset, decoder), evaluation,
                                         expected_trials=len(dataset))
            if language is None:
                language = TrigramDecoder(language_spec, tuple(decoder.checkpoint.phones), decoder.checkpoint.blank_id,
                                          log_path=output / "trigram_worker.log")
                language.configure(search)
            del decoder
            rows = nbest_rows(language, items, job.name, job.seed)
            partial = output / f"{job.name}.jsonl.part"
            with partial.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            partial.replace(output / f"{job.name}.jsonl")
            print(f"[nbest] {job.name}: {len(rows)} frases en {perf_counter() - started:.0f} s.", flush=True)
        files = {f"{job.name}.jsonl": file_sha256(output / f"{job.name}.jsonl") for job, _ in jobs}
        by_model = {}
        for job, _ in jobs:
            rows = [json.loads(line) for line in (output / f"{job.name}.jsonl").read_text(encoding="utf-8").splitlines()]
            by_model[job.name] = summarize_rows(rows, spec)
        summary = {"split": "val", "test_evaluated": False, "nbest": spec["nbest"], "busqueda": search,
                   "por_modelo": by_model, "files": files, "config": spec, "config_sha256": file_sha256(args.config),
                   "language_config_sha256": file_sha256(Path(spec["lenguaje"]))}
        (output / "manifest.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        prefix = Path(spec["tabla"])
        prefix.parent.mkdir(parents=True, exist_ok=True)
        markdown = render_markdown(summary)
        prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
        prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, LookupError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        if language is not None:
            language.close()
    print(markdown)
    print(f"Listas: {output}. Tabla: {prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
