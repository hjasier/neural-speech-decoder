"""Línea A: las N mejores del trigrama se reordenan con pesos ajustados en val, sin mirar test."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from scripts.export_trigram_nbest import nbest_rows, nbest_spec, render_markdown as nbest_markdown, summarize_rows  # noqa: E402
from scripts.rescore_nbest import evaluate, read_lists, render_markdown, rescoring_spec, score_lists  # noqa: E402
from src.data.speech_dataset import file_sha256  # noqa: E402
from src.inference.trigram import WordHypothesis  # noqa: E402
from src.training.nbest_rescoring import (  # noqa: E402
    CandidateTable, cross_validated_errors, sequence_log_probs, session_folds, tune_weights, weight_grid,
)
from tests.test_llm_decoder import _cfg, _model, _tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
START = {"ngrama": 1.0, "llm": 0.0, "condicionada": 0.0, "palabras": 0.0}


def _candidate(sentence: str, acoustic: float, language: float, llm: float = 0.0) -> dict:
    return {"sentence": sentence, "acoustic_score": acoustic, "language_score": language, "llm": llm,
            "condicionada": 0.0}


def _rows() -> list[dict]:
    # Frase 0: el trigrama prefiere la mala, el LLM la buena. Frase 1: ambos aciertan.
    return [{"model": "m", "session": "a", "source_trial_index": 0, "reference_text": "hello world",
             "candidates": [_candidate("hello word", -1.0, -1.0, -9.0), _candidate("hello world", -1.0, -2.0, -1.0)]},
            {"model": "m", "session": "b", "source_trial_index": 1, "reference_text": "good",
             "candidates": [_candidate("good", -1.0, -1.0, -1.0), _candidate("could", -2.0, -3.0, -5.0)]}]


def test_table_chooses_by_weighted_sum_and_breaks_ties_by_rank() -> None:
    table = CandidateTable(_rows())
    assert table.errors.tolist() == [[1, 0], [0, 1]] and table.words.tolist() == [2, 1]
    assert table.choose(START).tolist() == [0, 0]
    assert table.choose({**START, "llm": 1.0}).tolist() == [1, 0]
    assert table.choose({**START, "ngrama": 0.0}).tolist() == [0, 0]  # empate acústico: gana la primera
    assert table.oracle_errors().tolist() == [0, 0]
    grid = weight_grid({"ngrama": [1.0], "llm": [0.0, 1.0], "condicionada": [0.0], "palabras": [0.0]})
    assert grid[0] == START and len(grid) == 2
    best, rates = tune_weights(table, grid)
    assert best == 1 and rates == [1 / 3, 0.0]


# Con pliegues por sesión, una frase nunca ajusta los pesos que la evalúan.
def test_cross_validation_tunes_each_fold_without_it() -> None:
    rows = _rows() + [{**copy.deepcopy(row), "session": row["session"] + "2"} for row in _rows()]
    table = CandidateTable(rows)
    sessions = [row["session"] for row in rows]
    assert session_folds(sessions, 2) == [{"a", "b"}, {"a2", "b2"}]
    grid = weight_grid({"ngrama": [1.0], "llm": [0.0, 1.0], "condicionada": [0.0], "palabras": [0.0]})
    errors, chosen = cross_validated_errors(table, sessions, grid, 2)
    assert errors.tolist() == [0, 0, 0, 0] and chosen == [grid[1], grid[1]]
    with pytest.raises(ValueError, match="pliegues"):
        session_folds(["a"], 2)


def test_log_probs_ignore_padding_and_match_a_single_forward() -> None:
    tokenizer = _tokenizer()
    model = _model(tokenizer)
    sequences = [([0, 4, 5], [6, 0]), ([0], [7, 8, 9, 0]), ([0, 4], [5])]
    batched = sequence_log_probs(model, sequences, batch_size=3, pad_id=0, device=torch.device("cpu"), bf16=False)
    for (prompt, target), value in zip(sequences, batched):
        tokens = torch.tensor([prompt + target])
        log_probs = torch.log_softmax(model(input_ids=tokens).logits[0, :-1], dim=-1)
        expected = sum(log_probs[len(prompt) - 1 + offset, token] for offset, token in enumerate(target))
        assert value == pytest.approx(float(expected), abs=1e-4)


def _lists(tmp_path: Path) -> Path:
    root = tmp_path / "listas"
    root.mkdir()
    files = {}
    for seed in (0, 1):
        rows = [{"split": "val", **row, "model": f"t12_causal_seed{seed}", "seed": seed} for row in _rows()]
        for row in rows:
            for candidate in row["candidates"]:
                candidate.pop("llm"), candidate.pop("condicionada")
        path = root / f"t12_causal_seed{seed}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        files[path.name] = file_sha256(path)
    (root / "manifest.json").write_text(json.dumps({"files": files, "nbest": 2}))
    return root


def test_lists_are_scored_with_and_without_the_adapter(tmp_path: Path) -> None:
    from src.training.text_decoder import wrap_lora

    lists, _ = read_lists(_lists(tmp_path))
    tokenizer, cfg = _tokenizer(), _cfg()
    model = wrap_lora(_model(tokenizer), cfg)
    spec = rescoring_spec(ROOT / "configs/final/reordenamiento_llm.yaml")
    spec["ejecucion"]["dispositivo"] = "cpu"
    phones = {(row["model"], row["session"], row["source_trial_index"]): "HH AH L OW SIL"
              for rows in lists.values() for row in rows}
    cache: dict[str, float] = {}
    scores = score_lists(model, tokenizer, lists["t12_causal_seed0"], phones, spec, cfg, torch.device("cpu"), cache)
    assert len(scores) == 2 and all(len(item) == 2 and None not in item[0] for item in scores)
    assert set(cache) == {"hello word", "hello world", "good", "could"}
    again = score_lists(model, tokenizer, lists["t12_causal_seed1"], phones, spec, cfg, torch.device("cpu"), cache)
    assert [item[0] for item in again] == [item[0] for item in scores]  # misma frase, mismo LLM base

    for name, rows in lists.items():
        for row, values in zip(rows, scores):
            for candidate, (llm, cond) in zip(row["candidates"], values):
                candidate["llm"], candidate["condicionada"] = llm, cond
    spec["rejilla"] = {"ngrama": [1.0], "llm": [0.0, 1.0], "condicionada": [0.0], "palabras": [0.0]}
    spec["bootstrap"]["remuestreos"] = 200
    result = evaluate(lists, spec)
    assert set(result["por_modelo"]) == {"t12_causal_seed0", "t12_causal_seed1"}
    assert result["por_modelo"]["t12_causal_seed0"]["primera"]["errors"] == 1
    assert result["por_modelo"]["t12_causal_seed0"]["oraculo"]["errors"] == 0
    result.update(modelo={"base": "qwen-diminuto", "commit": None}, adaptador=None, pliegues_sesion=2)
    assert "| t12_causal_seed1 |" in render_markdown(result)


def test_profiles_are_valid_and_inconsistent_ones_rejected(tmp_path: Path) -> None:
    spec = nbest_spec(ROOT / "configs/final/nbest_trigrama.yaml")
    assert spec["nbest"] == 100 and spec["split"] == "val"
    rescoring = rescoring_spec(ROOT / "configs/final/reordenamiento_llm.yaml")
    assert rescoring["nbest"] == spec["salida"]
    broken = tmp_path / "perfil.yaml"
    text = (ROOT / "configs/final/reordenamiento_llm.yaml").read_text(encoding="utf-8")
    broken.write_text(text.replace("  condicionada: true", "  condicionada: false"), encoding="utf-8")
    with pytest.raises(ValueError, match="condicionada"):
        rescoring_spec(broken)
    broken.write_text((ROOT / "configs/final/nbest_trigrama.yaml").read_text(encoding="utf-8")
                      .replace("split: val", "split: test"), encoding="utf-8")
    with pytest.raises(ValueError, match="solo de val"):
        nbest_spec(broken)


class _Stream:
    def __init__(self, hypotheses: tuple) -> None:
        self.candidates, self._hypotheses = (), hypotheses

    def push(self, logits: torch.Tensor) -> None:
        self.candidates = self._hypotheses[:1]

    def finish(self) -> None:
        self.candidates = self._hypotheses


class _Language:
    def __init__(self) -> None:
        self.hypotheses = [(WordHypothesis("hello word", -1.0, -1.0), WordHypothesis("hello world", -1.0, -2.0)), ()]

    def start(self) -> _Stream:
        return _Stream(self.hypotheses.pop(0))


def test_export_keeps_every_candidate_and_reports_the_oracle() -> None:
    items = [{"session": "a", "source_trial_index": 0, "reference_text": "hello world", "logits": torch.zeros(2, 3)},
             {"session": "b", "source_trial_index": 1, "reference_text": "good", "logits": torch.zeros(2, 3)}]
    rows = nbest_rows(_Language(), items, "t12_causal_seed0", 0)
    assert [len(row["candidates"]) for row in rows] == [2, 1] and rows[1]["candidates"][0]["sentence"] == ""
    summary = summarize_rows(rows, {"bootstrap": {"remuestreos": 200, "confianza": 0.95, "semilla": 0}})
    assert summary["wer_primera"]["errors"] == 2 and summary["wer_oraculo"]["errors"] == 1
    assert summary["primera_maximiza_suma"] == 1.0 and np.isclose(summary["candidatas_media"], 1.5)
    assert "| t12_causal_seed0 |" in nbest_markdown({"nbest": 2, "por_modelo": {"t12_causal_seed0": summary}})
