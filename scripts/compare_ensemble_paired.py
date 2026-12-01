"""Intervalo pareado de la diferencia entre el ensamblado y sus semillas, en val.

    python scripts/compare_ensemble_paired.py

Lee lo que ya dejó scripts/evaluate_ensemble.py: los errores de palabras por
frase de resultados.jsonl y, si están, los logits en caché para el PER voraz.
Remuestrea las mismas frases para el ensamblado y las semillas, así que mide la
diferencia sobre las mismas 1.900 frases y no compara intervalos sueltos. No
carga modelos ni el trigrama, no entrena ni usa test; tarda segundos en CPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_ensemble import ENSEMBLE, combine, ensemble_spec, phone_errors
from src.data.speech_dataset import file_sha256
from src.training.bootstrap import paired_rate_difference

MEAN = "media de semillas"


def word_counts(rows: list[dict[str, Any]], searches: list[str], seeds: int) -> tuple[list[str], dict[str, Any]]:
    """Agrupa los errores por búsqueda y modelo; exige una sola firma y las mismas frases en todos."""
    if len({row["firma"] for row in rows}) != 1:
        raise ValueError("resultados.jsonl mezcla ejecuciones con firmas distintas.")
    table = {(row["miembro"], row["busqueda"]): row for row in rows}
    members = list(dict.fromkeys(row["miembro"] for row in rows if row["miembro"] != ENSEMBLE))
    if len(members) != seeds:
        raise ValueError(f"Se esperaban {seeds} semillas en resultados.jsonl y hay {len(members)}.")
    missing = [(member, search) for member in [*members, ENSEMBLE] for search in searches
               if (member, search) not in table]
    if missing:
        raise ValueError(f"Faltan decodificaciones en resultados.jsonl: {missing}.")
    counts = {}
    for search in searches:
        words = table[ENSEMBLE, search]["palabras_por_frase"]
        if any(table[member, search]["palabras_por_frase"] != words for member in members):
            raise ValueError(f"La búsqueda {search} no tiene las mismas frases en todos los modelos.")
        counts[search] = {"palabras": words, **{member: table[member, search]["errores_por_frase"]
                                                for member in [*members, ENSEMBLE]}}
    return members, counts


def cached_phone_counts(folder: Path, members: list[str]) -> dict[str, Any] | None:
    """Errores de fonemas del voraz por frase desde la caché de logits; None si falta alguna semilla."""
    paths = [folder / f"{member}.pt" for member in members]
    if not all(path.is_file() for path in paths):
        return None
    states = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    if len({state["blank_id"] for state in states}) != 1:
        raise ValueError("Las semillas en caché no comparten blank.")
    blank_id = states[0]["blank_id"]
    items = {member: state["items"] for member, state in zip(members, states, strict=True)}
    items[ENSEMBLE] = combine([items[member] for member in members])
    counts = {member: phone_errors(value, blank_id) for member, value in items.items()}
    totals = counts[ENSEMBLE][1]
    if any(value[1] != totals for value in counts.values()):
        raise ValueError("Las semillas en caché no tienen las mismas frases.")
    return {"palabras": totals, **{member: value[0] for member, value in counts.items()}}


def paired_differences(counts: dict[str, Any], members: list[str], bootstrap: dict[str, Any]) -> dict[str, Any]:
    """Ensamblado frente a la media de semillas y frente a cada una, con el mismo remuestreo."""
    options = {"resamples": bootstrap["remuestreos"], "confidence": bootstrap["confianza"],
               "seed": bootstrap["semilla"]}
    comparisons = {MEAN: members, **{member: [member] for member in members}}
    return {name: paired_rate_difference(counts[ENSEMBLE], [counts[member] for member in group],
                                         counts["palabras"], **options)
            for name, group in comparisons.items()}


def _points(value: float) -> str:
    return f"{value * 100:+.2f}".replace(".", ",").replace("-", "−")


def render_markdown(summary: dict[str, Any]) -> str:
    """Tabla en puntos porcentuales: diferencia, intervalo y fracción de remuestreos a favor."""
    metrics = list(summary["diferencias"])
    lines = ["# Ensamblado frente a sus semillas, diferencia pareada en val", "",
             "Generada por `scripts/compare_ensemble_paired.py`; no editar a mano. Ensamblado menos el",
             f"modelo de la fila, en puntos; negativo favorece al ensamblado. {summary['frases']} frases.",
             f"Entre corchetes, intervalo del {summary['bootstrap']['confianza'] * 100:.0f} % por bootstrap pareado de",
             "frases; entre paréntesis, fracción de remuestreos con diferencia negativa.", "",
             "| Frente a | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)]
    for name in summary["diferencias"][metrics[0]]:
        cells = []
        for metric in metrics:
            result = summary["diferencias"][metric][name]
            cells.append(f"{_points(result['difference'])} [{_points(result['low'])}, {_points(result['high'])}] "
                         f"({result['negative_fraction']:.3f})".replace(".", ","))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Calcula las diferencias pareadas y escribe la tabla junto a la del ensamblado."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final/ensamblado.yaml"))
    args = parser.parse_args()
    try:
        spec = ensemble_spec(args.config)
        output = Path(spec["salida"])
        results_path = output / "resultados.jsonl"
        rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line]
        searches = list(spec["busquedas"])
        members, words = word_counts(rows, searches, len(spec["semillas"]))
        phones = cached_phone_counts(output / "logits", members)
    except (OSError, ValueError, LookupError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    differences = {}
    if phones is None:
        print("aviso: falta la caché de logits; se omite el PER.", file=sys.stderr)
    else:
        differences["PER"] = paired_differences(phones, members, spec["bootstrap"])
    for search in searches:
        differences[f"WER {search}"] = paired_differences(words[search], members, spec["bootstrap"])
    summary = {"frases": len(words[searches[0]]["palabras"]), "miembros": members, "bootstrap": spec["bootstrap"],
               "diferencias": differences, "results_sha256": file_sha256(results_path),
               "config_sha256": file_sha256(args.config), "split": spec["split"], "test_evaluado": False}
    prefix = Path(f"{spec['tabla']}_pareado")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(summary)
    prefix.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Tabla: {prefix.with_suffix('.json')} y {prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
