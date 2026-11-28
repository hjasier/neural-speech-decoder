"""Reordena con un LLM las N mejores frases del trigrama en val y mide el WER.

    python scripts/rescore_nbest.py --dry-run
    python scripts/rescore_nbest.py

Puntúa cada candidata de scripts/export_trigram_nbest.py con la
log-probabilidad del LLM base (adaptador desactivado) y, si se pide, con la
del adaptador LoRA condicionada a los fonemas voraces de esa semilla. Combina
las puntuaciones con pesos ajustados en val: sobre todo val (optimista) y por
pliegues de sesiones (cada pliegue con pesos ajustados sin él). Guarda las
puntuaciones por semilla, así que se puede relanzar tras un corte. No entrena
ni usa test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_text_decoder import load_config
from src.data.speech_dataset import file_sha256
from src.training.bootstrap import bootstrap_rate_interval
from src.training.nbest_rescoring import (
    WEIGHTS, CandidateTable, conditional_sequence, cross_validated_errors, sequence_log_probs, tune_weights,
    unconditional_sequence, weight_grid,
)
from src.training.text_decoder import read_pair_split
from src.utils.seed import fijar_seed
from src.utils.tracking import abrir_run, registrar

SPEC_KEYS = {"experimento", "nbest", "pares", "decodificador", "adaptador", "puntuaciones", "texto_llm", "batch_size",
             "rejilla", "pliegues_sesion", "bootstrap", "ejecucion", "salida", "tabla", "wandb"}


def rescoring_spec(path: Path) -> dict[str, Any]:
    """Lee el perfil y comprueba que la rejilla no use puntuaciones que no se calculan."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError(f"El perfil debe declarar exactamente: {sorted(SPEC_KEYS)}.")
    scores = spec["puntuaciones"]
    if set(scores) != {"llm", "condicionada"}:
        raise ValueError("puntuaciones declara llm y condicionada.")
    for key in ("llm", "condicionada"):
        if not scores[key] and any(spec["rejilla"][key]):
            raise ValueError(f"La rejilla da peso a {key}, pero no se calcula.")
    if scores["condicionada"] and spec["adaptador"] is None:
        raise ValueError("La puntuación condicionada necesita el adaptador LoRA entrenado.")
    weight_grid(spec["rejilla"])
    return spec


def read_lists(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Listas por semilla, tras comprobar los hashes del manifiesto de la exportación."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    lists = {}
    for name, digest in manifest["files"].items():
        path = root / name
        if file_sha256(path) != digest:
            raise ValueError(f"Las listas han cambiado desde su exportación: {path}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if any(row["split"] != "val" for row in rows):
            raise ValueError(f"{path} debe contener solo frases de val.")
        lists[name.removesuffix(".jsonl")] = rows
    return lists, manifest


def _signature(spec: dict[str, Any], manifest: dict[str, Any], decoder: dict[str, Any], pairs: dict[str, Any]) -> str:
    adapter = None
    if spec["adaptador"] is not None:
        adapter = {path.name: file_sha256(path) for path in sorted(Path(spec["adaptador"]).glob("adapter_*"))}
        if not adapter:
            raise ValueError(f"No hay adaptador en {spec['adaptador']}.")
    payload = {"listas": manifest["files"], "pares": pairs, "adaptador": adapter, "puntuaciones": spec["puntuaciones"],
               "texto_llm": spec["texto_llm"], "base": decoder["modelo"]["base"],
               "revision": decoder["modelo"]["revision"], "formato": {key: decoder["datos"][key]
                                                                     for key in ("prefijo", "separador")}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_language_model(spec: dict[str, Any], decoder: dict[str, Any], device: torch.device) -> tuple[Any, Any, str | None]:
    """LLM base en el dtype del perfil, con el adaptador LoRA cargado si se declara."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, revision = decoder["modelo"]["base"], decoder["modelo"]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision,
                                                 torch_dtype=getattr(torch, decoder["modelo"]["dtype"]))
    commit = getattr(model.config, "_commit_hash", None)
    if spec["adaptador"] is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adaptador"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.to(device), tokenizer, commit


def score_lists(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], phones: dict[tuple[str, str, int], str],
    spec: dict[str, Any], decoder: dict[str, Any], device: torch.device, cache: dict[str, float],
) -> list[list[list[float | None]]]:
    """[llm, condicionada] por candidata; la puntuación sin condicionar se reutiliza entre semillas."""
    run = spec["ejecucion"]
    common = {"batch_size": spec["batch_size"], "pad_id": tokenizer.pad_token_id, "device": device, "bf16": run["bf16"]}
    if spec["puntuaciones"]["llm"]:
        missing = sorted({candidate["sentence"] for row in rows for candidate in row["candidates"]} - set(cache))
        if missing:
            sequences = [unconditional_sequence(tokenizer, sentence, spec["texto_llm"]) for sentence in missing]
            if spec["adaptador"] is not None:
                with model.disable_adapter():
                    values = sequence_log_probs(model, sequences, **common)
            else:
                values = sequence_log_probs(model, sequences, **common)
            cache.update(zip(missing, values))
    conditional: list[float] = []
    if spec["puntuaciones"]["condicionada"]:
        sequences = [conditional_sequence(tokenizer, phones[(row["model"], row["session"], row["source_trial_index"])],
                                          candidate["sentence"], decoder["datos"])
                     for row in rows for candidate in row["candidates"]]
        conditional = sequence_log_probs(model, sequences, **common)
    output, position = [], 0
    for row in rows:
        values = []
        for candidate in row["candidates"]:
            llm = cache[candidate["sentence"]] if spec["puntuaciones"]["llm"] else None
            cond = conditional[position] if spec["puntuaciones"]["condicionada"] else None
            position += 1
            values.append([llm, cond])
        output.append(values)
    return output


def _interval(errors: np.ndarray, words: np.ndarray, spec: dict[str, Any]) -> dict[str, Any]:
    boot = spec["bootstrap"]
    return bootstrap_rate_interval(errors.tolist(), words.tolist(), resamples=boot["remuestreos"],
                                   confidence=boot["confianza"], seed=boot["semilla"])


def evaluate(lists: dict[str, list[dict[str, Any]]], spec: dict[str, Any]) -> dict[str, Any]:
    """Ajusta pesos comunes a todas las semillas y mide cada semilla por separado."""
    names = list(lists)
    rows = [row for name in names for row in lists[name]]
    table = CandidateTable(rows)
    grid = weight_grid(spec["rejilla"])
    best, rates = tune_weights(table, grid)
    sessions = [row["session"] for row in rows]
    cross, fold_weights = cross_validated_errors(table, sessions, grid, spec["pliegues_sesion"])
    owners = np.array([name for name in names for _ in lists[name]])
    columns = {"primera": table.errors[:, 0], "oraculo": table.oracle_errors(),
               "ajustada": table.errors_for(grid[best]), "pliegues": cross}
    by_model = {}
    for name in names:
        chosen = owners == name
        by_model[name] = {key: _interval(values[chosen], table.words[chosen], spec) for key, values in columns.items()}
    means = {key: float(np.mean([value[key]["rate"] for value in by_model.values()])) for key in columns}
    deviations = {key: float(np.std([value[key]["rate"] for value in by_model.values()], ddof=1)) if len(names) > 1
                  else None for key in columns}
    return {"split": "val", "test_evaluated": False, "pesos_elegidos": grid[best], "wer_elegida": rates[best],
            "wer_partida": rates[0], "pesos_por_pliegue": fold_weights, "por_modelo": by_model,
            "media_modelos": means, "desviacion_modelos": deviations,
            "rejilla": [{**weights, "wer": rate} for weights, rate in zip(grid, rates)]}


def render_markdown(result: dict[str, Any]) -> str:
    """Una fila por semilla de la GRU con las cuatro cifras; sin interpretación."""
    def percent(value: float) -> str:
        return f"{100 * value:.2f}".replace(".", ",")

    def cell(value: dict[str, Any]) -> str:
        return f"{percent(value['rate'])} [{percent(value['low'])}; {percent(value['high'])}]"

    weights = ", ".join(f"{key} {result['pesos_elegidos'][key]:g}" for key in WEIGHTS)
    lines = ["# Línea A: reordenamiento de las N mejores del trigrama con un LLM", "",
             f"LLM `{result['modelo']['base']}` (commit `{result['modelo']['commit']}`), adaptador "
             f"`{result['adaptador']}`. Pesos elegidos en val: {weights}.",
             "Primera: la frase del trigrama. Ajustada: pesos elegidos y medidos en todo val (optimista). "
             f"Por pliegues: {result['pliegues_sesion']} pliegues de sesiones, cada uno con pesos ajustados sin él. "
             "Oráculo: la mejor candidata de la lista.", "",
             "| Fonemas de | Primera (%) | Ajustada (%) | Por pliegues (%) | Oráculo (%) |", "|---|---:|---:|---:|---:|"]
    for name, value in result["por_modelo"].items():
        lines.append(f"| {name} | {cell(value['primera'])} | {cell(value['ajustada'])} | {cell(value['pliegues'])} | "
                     f"{cell(value['oraculo'])} |")
    means, deviations = result["media_modelos"], result["desviacion_modelos"]
    lines.append("| Media ± desviación | " + " | ".join(
        f"{percent(means[key])} ± {'—' if deviations[key] is None else percent(deviations[key])}"
        for key in ("primera", "ajustada", "pliegues", "oraculo")) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Puntúa lo que falte, ajusta los pesos, escribe la tabla y la registra en W&B."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final/reordenamiento_llm.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="comprueba perfil, listas y pares sin cargar el LLM")
    args = parser.parse_args()
    try:
        spec = rescoring_spec(args.config)
        decoder = load_config(Path(spec["decodificador"]))
        lists, manifest = read_lists(Path(spec["nbest"]))
        pairs_root = Path(spec["pares"])
        pairs_manifest = json.loads((pairs_root / "manifest.json").read_text(encoding="utf-8"))
        phones = {(row["model"], row["session"], row["source_trial_index"]): row["phones"]
                  for row in read_pair_split(pairs_root, "val", pairs_manifest)}
        missing = [(row["model"], row["session"], row["source_trial_index"]) for rows in lists.values() for row in rows
                   if (row["model"], row["session"], row["source_trial_index"]) not in phones]
        if spec["puntuaciones"]["condicionada"] and missing:
            raise ValueError(f"Faltan fonemas voraces de {len(missing)} frases en {pairs_root}.")
        signature = _signature(spec, manifest, decoder, pairs_manifest["files"])
        output = Path(spec["salida"])
        stored = output / "firma.json"
        if stored.is_file() and json.loads(stored.read_text(encoding="utf-8"))["firma"] != signature:
            raise ValueError(f"{output} contiene puntuaciones de otras listas, adaptador o perfil; usa otra salida.")
        pending = [name for name in lists if not (output / f"{name}.jsonl").is_file()]
        print(f"Listas: {', '.join(f'{name} ({len(rows)})' for name, rows in lists.items())}. Pendientes: {pending}.")
        if args.dry_run:
            return 0
        device = torch.device(spec["ejecucion"]["dispositivo"])
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Se pidió CUDA pero no está disponible.")
        torch.set_num_threads(spec["ejecucion"]["hilos_cpu"])
        fijar_seed(spec["experimento"]["seed"])
        output.mkdir(parents=True, exist_ok=True)
        stored.write_text(json.dumps({"firma": signature}) + "\n", encoding="utf-8")
        loaded = output / "modelo.json"
        commit = json.loads(loaded.read_text(encoding="utf-8"))["commit"] if loaded.is_file() else None
        if pending:
            model, tokenizer, commit = load_language_model(spec, decoder, device)
            loaded.write_text(json.dumps({"commit": commit}) + "\n", encoding="utf-8")
            cache: dict[str, float] = {}
            for name in pending:
                started = perf_counter()
                values = score_lists(model, tokenizer, lists[name], phones, spec, decoder, device, cache)
                partial = output / f"{name}.jsonl.part"
                partial.write_text("".join(json.dumps(item) + "\n" for item in values), encoding="utf-8")
                partial.replace(output / f"{name}.jsonl")
                print(f"[reordenamiento] {name}: puntuado en {perf_counter() - started:.0f} s.", flush=True)
            del model
        for name, rows in lists.items():
            values = [json.loads(line) for line in (output / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            for row, scores in zip(rows, values, strict=True):
                for candidate, (llm, cond) in zip(row["candidates"], scores, strict=True):
                    candidate["llm"], candidate["condicionada"] = llm or 0.0, cond or 0.0
        result = evaluate(lists, spec)
        result.update(modelo={"base": decoder["modelo"]["base"], "revision": decoder["modelo"]["revision"],
                              "commit": commit}, adaptador=spec["adaptador"], pliegues_sesion=spec["pliegues_sesion"],
                      nbest=manifest["nbest"], firma=signature, config=spec, config_sha256=file_sha256(args.config),
                      listas_manifest_sha256=file_sha256(Path(spec["nbest"]) / "manifest.json"))
        cfg = {"experimento": {"nombre": spec["experimento"]["nombre"]}, "modelo": {"nombre": "reordenamiento_llm"},
               "wandb": spec["wandb"], "reordenamiento": spec}
        run = abrir_run(cfg)
        if run is not None:
            try:
                from wandb import Table

                registrar(run, {"reordenamiento/rejilla": Table(
                    columns=[*WEIGHTS, "wer"], data=[[*(row[key] for key in WEIGHTS), row["wer"]]
                                                     for row in result["rejilla"]])})
                run.summary.update({"reordenamiento/test_evaluado": False,
                                    **{f"reordenamiento/{key}": value for key, value in result["media_modelos"].items()},
                                    **{f"reordenamiento/pesos/{key}": value
                                       for key, value in result["pesos_elegidos"].items()}})
                result["wandb_run_id"] = run.id
            except BaseException:
                run.finish(exit_code=1)
                raise
            run.finish()
        prefix = Path(spec["tabla"])
        prefix.parent.mkdir(parents=True, exist_ok=True)
        markdown = render_markdown(result)
        prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
        prefix.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, LookupError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(markdown)
    print(f"Tabla: {prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
