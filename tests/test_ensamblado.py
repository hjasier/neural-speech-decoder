"""Ensamblado de semillas: media de log-probabilidades frase a frase y su evaluación."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

import scripts.evaluate_ensemble as ensemble_script
from scripts.evaluate_ensemble import ENSEMBLE, combine, ensemble_spec, phone_errors, render_markdown, summarize
from src.inference.ensemble import average_log_probabilities

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/final/ensamblado.yaml"
BASE = yaml.safe_load((ROOT / "configs/entrenos_online/speech_trigrama.yaml").read_text())["busqueda"]
BOOTSTRAP = {"remuestreos": 200, "confianza": 0.95, "semilla": 0}


def _item(trial: int, logits: torch.Tensor, ids: list[int] | None = None) -> dict:
    return {"session": "t12.dia", "source_trial_index": trial, "reference_text": "a b",
            "reference_ids": ids or [0, 1], "logits": logits}


# La media es de log-probabilidades: un modelo muy seguro no anula a los demás por la escala de sus logits.
def test_average_uses_log_probabilities_and_requires_the_same_grid() -> None:
    first, second = torch.randn(6, 4), torch.randn(6, 4)
    expected = (first.log_softmax(-1) + second.log_softmax(-1)) / 2
    assert torch.allclose(average_log_probabilities([first, second]), expected)
    assert torch.allclose(average_log_probabilities([first + 7.0]), first.log_softmax(-1), atol=1e-6)
    with pytest.raises(ValueError, match="pasos y clases"):
        average_log_probabilities([first, torch.randn(5, 4)])
    with pytest.raises(ValueError):
        average_log_probabilities([])


# Dos semillas que se ponen de acuerdo por mayoría corrigen a la tercera en el decodificado voraz.
def test_combined_sentences_keep_order_and_fix_a_minority_error() -> None:
    right = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]])  # 0, blank, 1
    wrong = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [5.0, 0.0, 0.0]])  # 0, blank, 0
    members = [[_item(0, right)], [_item(0, right.clone())], [_item(0, wrong)]]
    combined = combine(members)
    assert phone_errors(members[2], blank_id=2) == ([1], [2])
    assert phone_errors(combined, blank_id=2) == ([0], [2])
    with pytest.raises(ValueError, match="mismas frases"):
        combine([[_item(0, right)], [_item(1, right)]])
    with pytest.raises(ValueError, match="número de frases"):
        combine([[_item(0, right)], []])


def test_repository_profile_is_valid_and_rejects_test(tmp_path: Path) -> None:
    spec = ensemble_spec(PROFILE, BASE)
    assert spec["variante"] == "t12_causal_20k" and spec["semillas"] == [0, 1, 2, 3, 4]
    assert spec["busquedas"]["partida"] == {} and set(spec["busquedas"]["ajustada"]) == {"blank_penalty"}
    for change, message in (({"split": "test"}, "val"), ({"semillas": [0]}, "dos semillas"),
                            ({"busquedas": {"x": {"temperatura": 1.0}}}, "claves numéricas"),
                            ({"busquedas": {"x": {"nbest": 5}}}, "claves numéricas")):
        path = tmp_path / "perfil.yaml"
        path.write_text(yaml.safe_dump({**spec, **change}))
        with pytest.raises(ValueError, match=message):
            ensemble_spec(path, BASE)


def _row(member: str, search: str, errors: list[int], words: list[int]) -> dict:
    return {"miembro": member, "busqueda": search, "errores_por_frase": errors, "palabras_por_frase": words}


def test_summary_compares_the_ensemble_with_the_mean_of_seeds() -> None:
    rows = [_row("s0", "partida", [2, 2], [10, 10]), _row("s1", "partida", [4, 2], [10, 10]),
            _row(ENSEMBLE, "partida", [1, 1], [10, 10])]
    phones = {"s0": ([1, 1], [10, 10]), "s1": ([3, 1], [10, 10]), ENSEMBLE: ([0, 1], [10, 10])}
    summary = summarize(rows, phones, ["s0", "s1"], ["partida"], BOOTSTRAP)
    assert summary["semillas"]["wer"]["partida"]["media"] == pytest.approx(0.25)
    assert summary["resultados"][ENSEMBLE]["wer"]["partida"]["rate"] == pytest.approx(0.1)
    assert summary["diferencia_con_media"]["wer"]["partida"] == pytest.approx(-0.15)
    assert summary["diferencia_con_media"]["per"] == pytest.approx(0.05 - 0.15)
    markdown = render_markdown(summary)
    assert "| Media de semillas | 15,00 ± 7,07 | 25,00 ± 7,07 |" in markdown
    assert "| Ensamblado − media | -10,00 | -15,00 |" in markdown
    with pytest.raises(ValueError, match="Faltan"):
        summarize(rows[:-1], phones, ["s0", "s1"], ["partida"], BOOTSTRAP)


class _FakeLanguage:
    """Trigrama simulado: escribe 'a b' si el primer paso elige el fonema 0 y 'a' si no."""

    searches: list[dict] = []

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    def configure(self, search: dict) -> None:
        self.searches.append(search)

    def start(self) -> SimpleNamespace:
        state = {}

        def push(logits: torch.Tensor) -> str:
            state["text"] = "a b" if int(logits[0].argmax()) == 0 else "a"
            return state["text"]

        return SimpleNamespace(push=push, finish=lambda: state["text"])

    def close(self) -> None:
        pass


def test_main_caches_logits_resumes_and_writes_the_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = yaml.safe_load(PROFILE.read_text())
    spec.update(semillas=[0, 1], salida=str(tmp_path / "salida"), tabla=str(tmp_path / "tabla"), bootstrap=BOOTSTRAP)
    config = tmp_path / "ensamblado.yaml"
    config.write_text(yaml.safe_dump(spec))
    checkpoints = []
    for seed in (0, 1):
        path = tmp_path / f"seed{seed}.pt"
        path.write_bytes(bytes([seed]))
        checkpoints.append((SimpleNamespace(name=f"t12_causal_20k_seed{seed}",
                                            config={"experimento": {"nombre": "x", "seed": seed}}), path))
    good = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    bad = torch.tensor([[0.0, 5.0, 4.9], [0.0, 0.0, 5.0]])
    logits = {"t12_causal_20k_seed0": [_item(0, good, [0]), _item(1, bad, [0])],
              "t12_causal_20k_seed1": [_item(0, bad, [0]), _item(1, good, [0])]}
    computed = []

    def fake_cache(job, checkpoint, evaluation, split, folder, device):
        computed.append(job.name)
        return copy.deepcopy(logits[job.name]), (("A", "B"), 2)

    runs = []
    monkeypatch.setattr(ensemble_script, "tuning_jobs", lambda _spec: checkpoints)
    monkeypatch.setattr(ensemble_script, "_cached_logits", fake_cache)
    monkeypatch.setattr(ensemble_script, "TrigramDecoder", _FakeLanguage)
    monkeypatch.setattr(ensemble_script, "abrir_run", lambda cfg: runs.append(cfg) or SimpleNamespace(
        id="run", summary={}, finish=lambda **_kwargs: None))
    monkeypatch.setattr(ensemble_script, "registrar", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("sys.argv", ["evaluate_ensemble.py", "--config", str(config)])
    assert ensemble_script.main() == 0
    summary = json.loads((tmp_path / "tabla.json").read_text())
    # Cada semilla falla una frase; la media de ambas acierta las dos.
    assert summary["resultados"]["t12_causal_20k_seed0"]["wer"]["partida"]["rate"] == pytest.approx(0.25)
    assert summary["resultados"][ENSEMBLE]["wer"]["ajustada"]["rate"] == 0.0
    assert {search["blank_penalty"] for search in _FakeLanguage.searches} == {BASE["blank_penalty"], 2.70805020110221}
    assert runs[0]["experimento"]["nombre"] == "t12_causal_20k_ensamblado_val"
    rows = (tmp_path / "salida" / "resultados.jsonl").read_text().splitlines()
    assert len(rows) == 3 * 2
    # Relanzar no vuelve a decodificar ni abre otro run.
    _FakeLanguage.searches.clear()
    assert ensemble_script.main() == 0
    assert _FakeLanguage.searches == [] and len(runs) == 1
    assert len((tmp_path / "salida" / "resultados.jsonl").read_text().splitlines()) == 6


def test_logits_cache_is_reused_until_the_checkpoint_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    checkpoint = SimpleNamespace(config={"experimento": {"seed": 0}}, phones=("A", "B"), blank_id=2)
    monkeypatch.setattr(ensemble_script.OnlineSpeechDecoder, "from_checkpoint",
                        lambda *_args: SimpleNamespace(checkpoint=checkpoint))
    monkeypatch.setattr(ensemble_script, "SpeechDataset", lambda *_args: [None])
    monkeypatch.setattr(ensemble_script, "iter_online_trials", lambda *_args: iter(()))
    monkeypatch.setattr(ensemble_script, "collect_final_logits",
                        lambda *_args, **_kwargs: calls.append(1) or [_item(0, torch.ones(2, 3))])
    job, path = SimpleNamespace(name="seed0"), tmp_path / "seed0.pt"
    path.write_bytes(b"a")
    arguments = (job, path, {"bloque_bins": 4}, "val", tmp_path / "logits", torch.device("cpu"))
    items, vocabulary = ensemble_script._cached_logits(*arguments)
    again, _ = ensemble_script._cached_logits(*arguments)
    assert len(calls) == 1 and vocabulary == (("A", "B"), 2)
    assert torch.equal(again[0]["logits"], items[0]["logits"]) and again[0]["reference_ids"] == [0, 1]
    path.write_bytes(b"b")  # Otro checkpoint con el mismo nombre: se recalcula.
    ensemble_script._cached_logits(*arguments)
    assert len(calls) == 2


def test_paired_comparison_reads_the_results_and_the_logits_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.compare_ensemble_paired as paired_script

    spec = yaml.safe_load(PROFILE.read_text())
    spec.update(semillas=[0, 1], salida=str(tmp_path / "salida"), tabla=str(tmp_path / "tabla"), bootstrap=BOOTSTRAP)
    config = tmp_path / "ensamblado.yaml"
    config.write_text(yaml.safe_dump(spec))
    members = ["t12_causal_20k_seed0", "t12_causal_20k_seed1"]
    errors = {members[0]: [2, 1, 3, 0], members[1]: [1, 2, 2, 1], ENSEMBLE: [1, 1, 2, 0]}
    (tmp_path / "salida").mkdir()
    with (tmp_path / "salida" / "resultados.jsonl").open("w") as stream:
        for member in [*members, ENSEMBLE]:
            for search in ("partida", "ajustada"):
                stream.write(json.dumps({"firma": "f", **_row(member, search, errors[member], [5] * 4)}) + "\n")
    monkeypatch.setattr("sys.argv", ["compare_ensemble_paired.py", "--config", str(config)])
    assert paired_script.main() == 0
    summary = json.loads((tmp_path / "tabla_pareado.json").read_text())
    assert "PER" not in summary["diferencias"]
    assert summary["diferencias"]["WER partida"]["media de semillas"]["difference"] == pytest.approx(-0.1)
    assert summary["diferencias"]["WER ajustada"][members[0]]["difference"] == pytest.approx(-0.1)
    right = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]])
    wrong = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [3.0, 0.0, 0.0]])  # menos segura: gana la otra
    (tmp_path / "salida" / "logits").mkdir()
    for member, logits in zip(members, (right, wrong)):
        torch.save({"firma": "x", "items": [_item(0, logits)], "phones": ["A", "B"], "blank_id": 2},
                   tmp_path / "salida" / "logits" / f"{member}.pt")
    assert paired_script.main() == 0
    summary = json.loads((tmp_path / "tabla_pareado.json").read_text())
    assert summary["diferencias"]["PER"][members[1]]["difference"] == pytest.approx(-0.5)
    assert "| media de semillas |" in (tmp_path / "tabla_pareado.md").read_text()
    with (tmp_path / "salida" / "resultados.jsonl").open("a") as stream:
        stream.write(json.dumps({"firma": "otra", **_row(ENSEMBLE, "partida", [0] * 4, [5] * 4)}) + "\n")
    assert paired_script.main() == 2


class _FakeNbest:
    """Trigrama simulado con dos candidatas por frase."""

    searches: list[dict] = []

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    def configure(self, search: dict) -> None:
        self.searches.append(search)

    def start(self) -> SimpleNamespace:
        hypothesis = SimpleNamespace
        return SimpleNamespace(push=lambda _logits: "", finish=lambda: "a b", candidates=[
            hypothesis(sentence="a b", acoustic_score=-1.0, language_score=-2.0),
            hypothesis(sentence="a", acoustic_score=-1.5, language_score=-1.0)])

    def close(self) -> None:
        pass


# Las listas y los fonemas del ensamblado se leen con los mismos lectores que el reordenamiento de t12_causal.
def test_ensemble_nbest_feeds_the_rescoring_readers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.export_ensemble_nbest as nbest_script
    from scripts.rescore_nbest import read_lists, rescoring_spec
    from src.training.text_decoder import read_pair_split

    profile = yaml.safe_load((ROOT / "configs/final/nbest_ensamblado.yaml").read_text())
    profile.update(salida=str(tmp_path / "listas"), pares=str(tmp_path / "pares"), tabla=str(tmp_path / "tabla"),
                   bootstrap=BOOTSTRAP)
    config = tmp_path / "nbest.yaml"
    config.write_text(yaml.safe_dump(profile))
    right = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]])
    items = {ENSEMBLE: [_item(0, right), _item(1, right)]}
    checkpoint = tmp_path / "seed0.pt"
    checkpoint.write_bytes(b"a")
    setup = {"spec": {"busquedas": {"partida": {}, "ajustada": {"blank_penalty": 2.7}}, "salida": str(tmp_path)},
             "base": dict(BASE), "language_spec": {}, "jobs": [(SimpleNamespace(name="seed0"), checkpoint)]}
    monkeypatch.setattr(nbest_script, "load_setup", lambda _path: setup)
    monkeypatch.setattr(nbest_script, "member_logits", lambda _setup: (items, (("A", "B"), 2)))
    monkeypatch.setattr(nbest_script, "TrigramDecoder", _FakeNbest)
    monkeypatch.setattr("sys.argv", ["export_ensemble_nbest.py", "--config", str(config)])
    assert nbest_script.main() == 0
    assert _FakeNbest.searches == [{**BASE, "blank_penalty": 2.7, "nbest": 100}]
    lists, manifest = read_lists(tmp_path / "listas")
    assert list(lists) == [ENSEMBLE] and len(lists[ENSEMBLE][0]["candidates"]) == 2
    assert manifest["por_modelo"][ENSEMBLE]["wer_primera"]["rate"] == 0.0 and manifest["test_evaluated"] is False
    pairs_manifest = json.loads((tmp_path / "pares" / "manifest.json").read_text())
    pairs = read_pair_split(tmp_path / "pares", "val", pairs_manifest)
    assert pairs[0]["model"] == ENSEMBLE and pairs[0]["phones"] == "A B"
    # Relanzar reutiliza las listas: no vuelve a decodificar.
    _FakeNbest.searches.clear()
    assert nbest_script.main() == 0 and _FakeNbest.searches == []
    # El perfil del reordenamiento solo cambia las rutas respecto al de t12_causal.
    original = rescoring_spec(ROOT / "configs/final/reordenamiento_llm.yaml")
    ensemble = rescoring_spec(ROOT / "configs/final/reordenamiento_llm_ensamblado.yaml")
    changed = {key for key in original if original[key] != ensemble[key]}
    assert changed == {"experimento", "nbest", "pares", "salida", "tabla"}
    exported = yaml.safe_load((ROOT / "configs/final/nbest_ensamblado.yaml").read_text())
    assert (ensemble["nbest"], ensemble["pares"]) == (exported["salida"], exported["pares"])
