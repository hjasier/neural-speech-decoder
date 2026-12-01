"""Curva de calibración: k frases por día de T15 y tronco inicializado desde T12."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

pytest.importorskip("h5py")

from scripts.prepare_speech_data import prepare_signals
from scripts.run_queue import queue_jobs
from tests.test_lineaB_t15 import _training_cfg as _t15_cfg
from tests.test_speech_normalization import ROLLING, _fixture as _t12_fixture


def _train(cfg: dict, name: str) -> tuple[dict, SimpleNamespace]:
    from src.training.speech import ejecutar_habla

    run = SimpleNamespace(id=name, summary={}, log=lambda *_args, **_kwargs: None)
    return ejecutar_habla(cfg, run, checkpoint=None, solo_evaluar=False), run


def _t12_source(tmp_path: Path, t15: dict) -> Path:
    """Checkpoint T12 sintético con el tronco del perfil T15 reducido y 256 rasgos."""
    cfg = _t12_fixture(tmp_path, ROLLING)
    cfg["preprocesamiento"]["suavizado"] = copy.deepcopy(t15["preprocesamiento"]["suavizado"])
    prepare_signals(cfg)
    for key in ("modelo", "entrenamiento", "evaluacion", "ejecucion"):
        cfg[key] = copy.deepcopy(t15[key])
    cfg["modelo"]["entrada"] = 256
    cfg["datos"]["batch_size"] = 2
    cfg["salida"] = {"directorio": str(tmp_path / "checkpoints_t12")}
    cfg.pop("reanudacion", None)
    _train(cfg, "fuente")
    return tmp_path / "checkpoints_t12"


def test_t15_keeps_the_first_k_train_sentences_of_each_day(tmp_path: Path) -> None:
    from src.data.t15_dataset import T15Dataset

    cfg = _t15_cfg(tmp_path)
    cfg["datos"]["frases_por_dia"] = 2
    train, val = T15Dataset(cfg, "train"), T15Dataset(cfg, "val")
    assert [len(r) for r in train.session_indices] == [2, 2]
    assert [len(r) for r in val.session_indices] == [0, 1]  # val no cambia.
    cfg["datos"]["frases_por_dia"] = 1
    first = T15Dataset(cfg, "train")
    assert [first[i].trial_index for i in range(len(first))] == [0, 0]
    assert first[1].reference == train[2].reference  # Subconjuntos anidados.
    for wrong in (0, 1.5, True):
        cfg["datos"]["frases_por_dia"] = wrong
        with pytest.raises(ValueError, match="frases_por_dia"):
            T15Dataset(cfg, "train")


def test_backbone_comes_from_t12_and_day_layers_are_new(tmp_path: Path) -> None:
    from src.data.t15_dataset import T15Dataset
    from src.inference.checkpoints import read_speech_checkpoint
    from src.models.factory import construir_modelo
    from src.training.checkpoints import initialize_backbone, resolve_initialization

    t15 = _t15_cfg(tmp_path)
    folder = _t12_source(tmp_path, t15)
    cfg = copy.deepcopy(t15)
    cfg["entrenamiento"]["inicializacion"] = {"checkpoint": str(folder)}
    path = resolve_initialization(cfg)
    assert path == folder / "fuente" / "mejor_val.pt"
    source = read_speech_checkpoint(path)["model_state"]

    model = construir_modelo(cfg)
    fresh = {name: value.clone() for name, value in model.state_dict().items()}
    origin = initialize_backbone(path, model, cfg, T15Dataset(cfg, "train"))
    state = model.state_dict()
    assert origin["paso"] >= 1 and len(origin["sha256"]) == 64
    for name, value in state.items():
        expected = fresh[name] if name.startswith("input_layers.") else source[name]
        assert torch.equal(value, expected), name
    assert source["input_layers.0.weight"].shape[1] == 256 and state["input_layers.0.weight"].shape[1] == 4

    # Arquitectura distinta del tronco o sesiones compartidas: no es la misma red ni otra persona.
    wrong = copy.deepcopy(cfg)
    wrong["modelo"]["unidades"] = 6
    with pytest.raises(ValueError, match="no es compatible"):
        initialize_backbone(path, construir_modelo(wrong), wrong, T15Dataset(wrong, "train"))
    own_metrics, _ = _train(copy.deepcopy(t15), "propio")
    own = Path(t15["salida"]["directorio"]) / "propio" / "mejor_val.pt"
    with pytest.raises(ValueError, match="sesiones compartidas"):
        initialize_backbone(own, construir_modelo(cfg), cfg, T15Dataset(cfg, "train"))
    assert own_metrics["completo"] == 1


def test_initialized_run_trains_and_records_the_origin(tmp_path: Path) -> None:
    t15 = _t15_cfg(tmp_path)
    folder = _t12_source(tmp_path, t15)
    cfg = copy.deepcopy(t15)
    cfg["datos"]["frases_por_dia"] = 1
    cfg["entrenamiento"]["inicializacion"] = {"checkpoint": str(folder)}
    metrics, run = _train(cfg, "calibrado")
    assert metrics["completo"] == 1
    assert run.summary["train/frases_disponibles"] == 2
    assert run.summary["inicializacion/checkpoint"].endswith("fuente/mejor_val.pt")
    # Una carpeta con dos runs no decide por sí sola cuál usar.
    (folder / "otro").mkdir()
    (folder / "otro" / "mejor_val.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="único"):
        _train(cfg, "ambiguo")


def test_queue_fills_the_seed_and_builds_every_point() -> None:
    jobs = {job.name: job.config for job in queue_jobs(Path("configs/final/cola_calibracion.yaml"))}
    assert len(jobs) == 11 * 3
    k5 = jobs["calib_t12_k5_seed2"]
    assert k5["datos"]["frases_por_dia"] == 5
    assert k5["entrenamiento"]["inicializacion"]["checkpoint"].endswith("t12_causal_20k/seed2")
    assert "inicializacion" not in jobs["calib_cero_k5_seed2"]["entrenamiento"]
    assert jobs["calib_t12_todas_seed0"]["datos"].get("frases_por_dia") is None
    base = yaml.safe_load(Path("configs/final/t15_causal.yaml").read_text(encoding="utf-8"))
    assert all(cfg["entrenamiento"]["pasos"] == base["entrenamiento"]["pasos"] for cfg in jobs.values())


def test_t12_rejects_sentences_per_day(tmp_path: Path) -> None:
    from src.data.speech_dataset import SpeechDataset

    cfg = _t12_fixture(tmp_path, ROLLING)
    prepare_signals(cfg)
    cfg["datos"]["frases_por_dia"] = 2
    with pytest.raises(ValueError, match="solo está disponible para T15"):
        SpeechDataset(cfg, "train")
