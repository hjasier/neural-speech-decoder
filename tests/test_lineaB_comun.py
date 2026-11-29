"""Modelo común T12 + T15 con datos sintéticos pequeños de ambos corpus."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

pytest.importorskip("h5py")

from scripts.prepare_speech_data import prepare_signals
from src.data.speech_dataset import SessionBatchSampler
from src.models.speech_gru import SpeechGRU
from tests.test_lineaB_t15 import _training_cfg as _t15_cfg
from tests.test_speech_normalization import ROLLING, _fixture as _t12_cfg

PROFILE = Path("configs/final/comun_t12_t15.yaml")


def _model(**options) -> SpeechGRU:
    return SpeechGRU(input_features=4, input_size=2, hidden_size=3, num_layers=1, num_sessions=2,
                     num_classes=3, kernel_size=2, stride=1, input_dropout=0.0, gru_dropout=0.0, **options)


def test_padded_columns_start_at_zero_and_never_receive_gradient() -> None:
    model = _model(session_features=[2, 4])
    first, second = model.input_layers
    # Ancho real igual a la salida: identidad, como la capa 256 → 256 de T12.
    assert torch.equal(first.weight[:, :2], torch.eye(2)) and not first.weight[:, 2:].any()
    assert second.weight.abs().sum() > 0
    features = torch.randn(2, 5, 4)  # El ruido también cae sobre las columnas de relleno.
    model(features, torch.tensor([0, 1])).sum().backward()
    assert not first.weight.grad[:, 2:].any() and first.weight.grad[:, :2].abs().sum() > 0
    assert second.weight.grad[:, 2:].abs().sum() > 0
    # Sin session_features no se añade el buffer: pesos anteriores compatibles.
    assert "feature_mask" in model.state_dict() and "feature_mask" not in _model().state_dict()
    with pytest.raises(ValueError, match="session_features"):
        _model(session_features=[2, 5])


def test_sampler_draws_the_corpus_first_and_skips_empty_sessions() -> None:
    sessions = [range(0, 4), range(4, 4), range(4, 8), range(8, 12), range(12, 16)]
    sampler = SessionBatchSampler(sessions, 2, 4000, torch.Generator().manual_seed(0),
                                  groups=[(0.5, [0]), (0.5, [1, 2, 3, 4])])
    first = sum(batch[0] < 4 for batch in sampler)
    assert abs(first / 4000 - 0.5) < 0.03  # Sin grupos sería 1/4.
    assert sampler.state_dict()["groups"] == [[0.5, [0]], [0.5, [1, 2, 3]]]
    assert "groups" not in SessionBatchSampler(sessions, 2, 1, torch.Generator()).state_dict()
    with pytest.raises(ValueError, match="grupo"):
        SessionBatchSampler(sessions, 2, 1, torch.Generator(), groups=[(1.0, [1])])


def _common_cfg(tmp_path: Path) -> dict:
    """Perfil común reducido: un día sintético de T12 y dos de T15."""
    t12 = _t12_cfg(tmp_path, ROLLING)
    prepare_signals(t12)
    t15 = _t15_cfg(tmp_path)
    cfg = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
    components = cfg["datos"]["componentes"]
    components["t12"].update(
        raiz=t12["datos"]["raiz"], preparados=t12["datos"]["preparados"], sesiones=t12["datos"]["sesiones"],
        etiquetas=t12["etiquetas"], protocolo=t12["protocolo"],
        preprocesamiento={key: value for key, value in t12["preprocesamiento"].items() if key != "suavizado"},
    )
    components["t15"].update(preparados=t15["datos"]["preparados"], sesiones=t15["datos"]["sesiones"],
                             protocolo=t15["protocolo"], entrada=4)
    cfg["datos"].update(batch_size=2, sesiones=t12["datos"]["sesiones"] + t15["datos"]["sesiones"])
    for key in ("modelo", "entrenamiento", "evaluacion", "ejecucion", "salida"):
        cfg[key] = copy.deepcopy(t15[key])
    cfg["modelo"]["entrada"] = 256
    cfg.pop("reanudacion")
    return cfg


def test_combined_dataset_offsets_sessions_and_pads_features(tmp_path: Path) -> None:
    from src.data.combined_dataset import CombinedSpeechDataset, component_config
    from src.data.speech_dataset import SpeechDataset, preparation_signature

    cfg = _common_cfg(tmp_path)
    train, val = CombinedSpeechDataset(cfg, "train"), CombinedSpeechDataset(cfg, "val")
    assert train.sessions == ("t12.fixture", "t15.2023.08.11", "t15.2023.08.13")
    assert train.corpus_groups == {"t12": [0], "t15": [1, 2]}
    assert [len(r) for r in train.session_indices] == [16, 2, 3]
    assert [len(r) for r in val.session_indices] == [4, 0, 1]
    t12_sample, t15_sample = val[0], val[4]
    assert t12_sample.features.shape[1] == 256 and t12_sample.session_id == 0
    reference = SpeechDataset(component_config(cfg, "t12"), "val")[0]
    assert torch.equal(t12_sample.features, reference.features)
    assert t15_sample.session_id == 2 and t15_sample.features.shape[1] == 256
    assert not t15_sample.features[:, 4:].any()
    assert preparation_signature(cfg) != preparation_signature(component_config(cfg, "t12"))
    with pytest.raises(ValueError, match="test"):
        CombinedSpeechDataset(cfg, "test")
    wrong = copy.deepcopy(cfg)
    wrong["datos"]["muestreo_corpus"]["t12"] = 0.6
    with pytest.raises(ValueError, match="muestreo_corpus"):
        CombinedSpeechDataset(wrong, "train")


def test_common_model_trains_and_selects_by_the_mean_corpus_per(tmp_path: Path) -> None:
    from src.inference.checkpoints import read_speech_checkpoint
    from src.training.speech import ejecutar_habla

    cfg = _common_cfg(tmp_path)
    run = SimpleNamespace(id="comun_prueba", summary={}, log=lambda *_args, **_kwargs: None)
    metrics = ejecutar_habla(cfg, run, checkpoint=None, solo_evaluar=False)
    assert (metrics["frases_t12"], metrics["frases_t15"], metrics["frases"]) == (4, 1, 5)
    assert metrics["per_media_corpus"] == pytest.approx((metrics["per_t12"] + metrics["per_t15"]) / 2)
    assert metrics["errores"] == metrics["errores_t12"] + metrics["errores_t15"]
    assert run.summary["seleccion/metrica"] == "val/per_media_corpus"
    assert set(run.summary) >= {"protocolo/sha256_t12", "protocolo/sha256_t15"}
    state = read_speech_checkpoint(tmp_path / "checkpoints" / "comun_prueba" / "mejor_val.pt")
    assert state["streaming"]["corpora"]["t15"]["normalization"] == "authors_previous_20_sentences"
    assert state["streaming"]["corpora"]["t12"]["normalization"] == "rolling_previous_sentences"
    assert state["model_state"]["feature_mask"][0].sum() == 256 and state["model_state"]["feature_mask"][1].sum() == 4


def test_profile_reproduces_each_baseline_component() -> None:
    from src.data.combined_dataset import component_config, session_features

    cfg = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
    for name in ("t12", "t15"):
        base = yaml.safe_load(Path(f"configs/final/{name}_causal.yaml").read_text(encoding="utf-8"))
        sub = component_config(cfg, name)
        for key in ("preprocesamiento", "protocolo", "modelo"):
            assert sub[key] == base[key]
        assert {k: v for k, v in sub["datos"].items() if k != "corpus"} == {
            k: v for k, v in base["datos"].items() if k != "corpus"}
        assert sub.get("etiquetas") == base.get("etiquetas")
    assert session_features(cfg).count(256) == 24 and session_features(cfg).count(512) == 45
    assert cfg["entrenamiento"]["pasos"] == 20001 and cfg["entrenamiento"]["learning_rate"]["decay_pasos"] == 20000
