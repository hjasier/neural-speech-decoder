"""Evaluación única de test: perfil cerrado, pesos de val, reanudación y sellado."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

import scripts.evaluate_test as test_script
from scripts.evaluate_test import rescoring_setup, read_test_spec

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs/final/test.yaml"
BOOTSTRAP = {"remuestreos": 200, "confianza": 0.95, "semilla": 0}


def _write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_repository_profile_fixes_the_four_systems(tmp_path: Path) -> None:
    spec = read_test_spec(PROFILE)
    assert [system["nombre"] for system in spec["sistemas"]] == ["replica", "pasos_20k", "ensamblado", "ensamblado_llm"]
    assert spec["sistemas"][3]["reordenamiento"]["perfil"] == "configs/final/reordenamiento_llm_ensamblado.yaml"
    llm_on_seeds = yaml.safe_load(PROFILE.read_text())
    llm_on_seeds["sistemas"][1]["reordenamiento"] = llm_on_seeds["sistemas"][3]["reordenamiento"]
    unknown = yaml.safe_load(PROFILE.read_text())
    unknown["comparaciones"].append(["ensamblado", "otro"])
    for change, message in (({"split": "val"}, "solo para test"),
                            ({"busquedas": {"partida": {}, "ajustada": {"nbest": 5}}}, "salvo nbest")):
        with pytest.raises(ValueError, match=message):
            read_test_spec(_write(tmp_path / "perfil.yaml", {**yaml.safe_load(PROFILE.read_text()), **change}))
    with pytest.raises(ValueError, match="sobre un ensamblado"):
        read_test_spec(_write(tmp_path / "perfil.yaml", llm_on_seeds))
    with pytest.raises(ValueError, match="comparación"):
        read_test_spec(_write(tmp_path / "perfil.yaml", unknown))


# Los pesos solo valen si salen de val y del perfil del LLM tal como está.
def test_rescoring_weights_must_come_from_val_with_the_same_profile(tmp_path: Path) -> None:
    adapter = tmp_path / "adaptador"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    profile = yaml.safe_load((ROOT / "configs/final/reordenamiento_llm_ensamblado.yaml").read_text())
    profile["adaptador"] = str(adapter)
    profile_path = _write(tmp_path / "reordenamiento.yaml", profile)
    weights = {"ngrama": 0.5, "llm": 0.75, "condicionada": 0.25, "palabras": -1.0}
    chosen = {"split": "val", "test_evaluated": False, "config_sha256": test_script.file_sha256(profile_path),
              "pesos_elegidos": weights, "nbest": 100}
    system = {"nombre": "llm", "reordenamiento": {"perfil": str(profile_path), "pesos": str(tmp_path / "pesos.json")}}
    (tmp_path / "pesos.json").write_text(json.dumps(chosen))
    setup = rescoring_setup(system)
    assert setup["weights"] == weights and setup["nbest"] == 100 and list(setup["adapter"]) == ["adapter_config.json"]
    for change, message in (({"split": "test"}, "venir de val"), ({"config_sha256": "otro"}, "tal como está")):
        (tmp_path / "pesos.json").write_text(json.dumps({**chosen, **change}))
        with pytest.raises(ValueError, match=message):
            rescoring_setup(system)


class _FakeLanguage:
    """Trigrama simulado: 'a b' si el primer paso elige el fonema 0 y 'a' si no; dos candidatas."""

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

        stream = SimpleNamespace(push=push, finish=lambda: state["text"])

        def finish() -> str:
            other = "a" if state["text"] == "a b" else "a b"
            stream.candidates = [SimpleNamespace(sentence=state["text"], acoustic_score=0.0, language_score=0.0),
                                 SimpleNamespace(sentence=other, acoustic_score=-0.5, language_score=0.0)]
            return state["text"]

        stream.finish = finish
        return stream

    def close(self) -> None:
        pass


def _item(trial: int, logits: torch.Tensor) -> dict:
    return {"session": "t12.dia", "source_trial_index": trial, "reference_text": "a b", "reference_ids": [0, 1],
            "logits": logits}


def test_main_requires_confirmation_resumes_and_seals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = yaml.safe_load(PROFILE.read_text())
    for model in spec["modelos"].values():
        model["semillas"] = [0, 1]
    spec.update(salida=str(tmp_path / "salida"), tabla=str(tmp_path / "tabla"), bootstrap=BOOTSTRAP)
    spec["wandb"]["modo"] = "disabled"
    config = _write(tmp_path / "test.yaml", spec)
    good = torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]])  # A B: acierta
    bad = torch.tensor([[0.0, 3.0, 2.5], [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]])   # B B, poco seguro: falla
    logits = {"t12_causal_seed0": [_item(0, bad), _item(1, bad)], "t12_causal_seed1": [_item(0, bad), _item(1, good)],
              "t12_causal_20k_seed0": [_item(0, good), _item(1, bad)],
              "t12_causal_20k_seed1": [_item(0, good), _item(1, good)]}
    jobs = {}
    for model in ("t12_causal", "t12_causal_20k"):
        jobs[model] = []
        for seed in (0, 1):
            path = tmp_path / f"{model}_seed{seed}.pt"
            path.write_bytes(f"{model}{seed}".encode())
            jobs[model].append((SimpleNamespace(name=f"{model}_seed{seed}"), path))
    computed, scored = [], []

    def fake_cache(job, checkpoint, evaluation, split, folder, device):
        assert split == "test" and evaluation["split"] == "test"
        computed.append(job.name)
        return [dict(item) for item in logits[job.name]], (("A", "B"), 2)

    def fake_scores(model, tokenizer, rows, phones, rescoring, decoder, device, cache):
        scored.append(len(rows))
        assert all(key in phones for key in ((row["model"], row["session"], row["source_trial_index"]) for row in rows))
        return [[[0.0 if candidate["sentence"] == "a b" else -9.0, 0.0] for candidate in row["candidates"]]
                for row in rows]

    weights = {"ngrama": 1.0, "llm": 1.0, "condicionada": 0.0, "palabras": 0.0}
    monkeypatch.setattr(test_script, "tuning_jobs", lambda model: jobs[model["variante"]])
    monkeypatch.setattr(test_script, "rescoring_setup", lambda _system: {
        "spec": {"ejecucion": {"dispositivo": "cpu"}, "experimento": {"seed": 0}, "decodificador": "x"},
        "weights": weights, "nbest": 2, "profile_sha256": "p", "adapter": None})
    monkeypatch.setattr(test_script, "_cached_logits", fake_cache)
    monkeypatch.setattr(test_script, "TrigramDecoder", _FakeLanguage)
    monkeypatch.setattr(test_script, "load_config", lambda _path: {})
    monkeypatch.setattr(test_script, "load_language_model", lambda *_args: (None, None, None))
    monkeypatch.setattr(test_script, "score_lists", fake_scores)

    def run(*flags: str) -> int:
        monkeypatch.setattr("sys.argv", ["evaluate_test.py", "--config", str(config), *flags])
        return test_script.main()

    assert run() == 2 and computed == []  # sin confirmar no abre test
    assert run("--dry-run") == 0 and computed == []
    assert run("--evaluar-test") == 0
    summary = json.loads((tmp_path / "tabla.json").read_text())
    systems = summary["sistemas"]
    assert systems["replica"]["wer"]["media"] == pytest.approx(0.375)
    assert systems["pasos_20k"]["wer"]["media"] == pytest.approx(0.125)
    # Ensamblado de 20k: en la frase 1, la semilla segura corrige a la que duda.
    ensemble = systems["ensamblado"]["por_miembro"]["pasos_20k_ensamblado"]
    assert ensemble["wer"]["rate"] == pytest.approx(0.0) and ensemble["per"]["rate"] == pytest.approx(0.0)
    assert systems["ensamblado_llm"]["por_miembro"]["pasos_20k_ensamblado"]["wer"]["rate"] == pytest.approx(0.0)
    assert scored == [2] and summary["test_evaluated"] is True
    comparison = next(item for item in summary["comparaciones"]
                      if item["sistema"] == "pasos_20k" and item["frente_a"] == "replica")
    assert comparison["wer"]["difference"] == pytest.approx(-0.25)
    assert {2.70805020110221} <= {search.get("blank_penalty") for search in _FakeLanguage.searches}
    assert any(search.get("nbest") == 2 for search in _FakeLanguage.searches)
    markdown = (tmp_path / "tabla.md").read_text()
    assert "| ensamblado_llm | pasos_20k | ajustada | sí | sí |" in markdown and "## Diferencias pareadas" in markdown
    # Sellado: no se vuelve a evaluar; el dry-run solo informa.
    assert run("--evaluar-test") == 3 and run("--dry-run") == 0


def test_a_half_run_with_other_systems_is_not_mixed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = yaml.safe_load(PROFILE.read_text())
    spec.update(salida=str(tmp_path / "salida"), tabla=str(tmp_path / "tabla"))
    config = _write(tmp_path / "test.yaml", spec)
    path = tmp_path / "seed.pt"
    path.write_bytes(b"a")
    monkeypatch.setattr(test_script, "tuning_jobs", lambda model: [
        (SimpleNamespace(name=f"{model['variante']}_seed{seed}"), path) for seed in model["semillas"]])
    monkeypatch.setattr(test_script, "rescoring_setup", lambda _system: {
        "spec": {}, "weights": {}, "nbest": 100, "profile_sha256": "p", "adapter": None})
    (tmp_path / "salida").mkdir()
    (tmp_path / "salida" / "firma.json").write_text(json.dumps({"firma": "otra"}))
    monkeypatch.setattr("sys.argv", ["evaluate_test.py", "--config", str(config), "--dry-run"])
    assert test_script.main() == 2
