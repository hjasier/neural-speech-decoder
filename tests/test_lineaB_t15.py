"""Lector y preparación de T15 con HDF5 sintéticos pequeños."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from scripts.prepare_t15_data import prepare_t15
from src.data.t15 import class_mapping, map_class_ids, read_t15_file, session_files

CONFIG = Path("configs/final/t15_datos.yaml")
SENTENCES = {"Bring it closer.": "B R IH NG SIL IH T SIL K L OW S ER SIL", "Yes.": "Y EH S SIL"}


def _cfg(tmp_path: Path) -> dict:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["datos"].update({
        "raiz": str(tmp_path / "hdf5_data_final"),
        "inventario": str(tmp_path / "docs" / "particion.json"),
        "preparados": str(tmp_path / "preparados"),
        "rasgos": 4,
    })
    return cfg


def _authors_ids(cfg: dict, phones: str) -> list[int]:
    return [cfg["t15"]["clases"].index(phone) for phone in phones.split()]


def _write_file(path: Path, cfg: dict, sentences: list[str] | None, *, rng: np.random.Generator,
                session: str | None = None, block: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for index, sentence in enumerate(sentences or ["Yes."]):
            group = handle.create_group(f"trial_{index:04d}")
            steps = 30 + 5 * index
            group.create_dataset("input_features", data=rng.standard_normal((steps, 4)).astype(np.float32))
            group.attrs.update({"n_time_steps": steps, "session": session or path.parent.name,
                                "block_num": block, "trial_num": index})
            if sentences is not None:
                ids = _authors_ids(cfg, SENTENCES[sentence])
                padded = np.zeros(500, dtype=np.int32)
                padded[:len(ids)] = ids
                group.create_dataset("seq_class_ids", data=padded)
                group.create_dataset("transcription", data=np.zeros(500, dtype=np.int32))
                group.attrs.update({"seq_len": len(ids), "sentence_label": sentence})


def _dataset(tmp_path: Path, cfg: dict) -> None:
    rng = np.random.default_rng(0)
    root = Path(cfg["datos"]["raiz"])
    _write_file(root / "t15.2023.08.11" / "data_train.hdf5", cfg, ["Bring it closer.", "Yes."], rng=rng)
    first = root / "t15.2023.08.13"
    _write_file(first / "data_train.hdf5", cfg, ["Yes.", "Yes.", "Bring it closer."], rng=rng)
    _write_file(first / "data_val.hdf5", cfg, ["Bring it closer."], rng=rng, block=4)
    _write_file(first / "data_test.hdf5", cfg, None, rng=rng, block=5)


def _fake_encoder(text: str) -> tuple[str, ...]:
    return tuple(SENTENCES[text].split())


def test_class_mapping_moves_blank_out_and_shifts_phones() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mapping = class_mapping(cfg["t15"]["clases"], cfg["datos"]["fonemas"], cfg["t15"]["blank"])
    assert 0 not in mapping
    assert mapping == {index: index - 1 for index in range(1, 41)}
    assert cfg["datos"]["fonemas"][mapping[40]] == "SIL"
    with pytest.raises(ValueError):
        map_class_ids([3, 0, 5], mapping)
    with pytest.raises(ValueError):
        class_mapping(cfg["t15"]["clases"][:-1], cfg["datos"]["fonemas"], "BLANK")


def test_reader_trims_padding_and_rejects_wrong_session(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    path = tmp_path / "t15.2023.08.13" / "data_train.hdf5"
    _write_file(path, cfg, ["Bring it closer.", "Yes."], rng=np.random.default_rng(1))
    trials = read_t15_file(path, labeled=True, num_features=4)
    assert [trial.key for trial in trials] == ["trial_0000", "trial_0001"]
    assert trials[0].class_ids == tuple(_authors_ids(cfg, SENTENCES["Bring it closer."]))
    assert trials[1].features.shape == (35, 4) and trials[1].sentence == "Yes."
    wrong = tmp_path / "t15.2023.08.14" / "data_train.hdf5"
    _write_file(wrong, cfg, ["Yes."], rng=np.random.default_rng(1), session="t15.2023.08.13")
    with pytest.raises(ValueError, match="no coincide"):
        read_t15_file(wrong, labeled=True, num_features=4)
    with pytest.raises(ValueError, match="forma"):
        read_t15_file(path, labeled=True, num_features=8)


def test_session_files_rejects_unknown_folders(tmp_path: Path) -> None:
    (tmp_path / "t15.2023.08.11").mkdir()
    (tmp_path / "t15.2023.08.11" / "data_train.hdf5").touch()
    (tmp_path / "LEEME.txt").touch()
    assert session_files(tmp_path, ("train", "val")) == {
        "t15.2023.08.11": {"train": tmp_path / "t15.2023.08.11" / "data_train.hdf5"}}
    (tmp_path / "otra_version").mkdir()
    with pytest.raises(ValueError):
        session_files(tmp_path, ("train",))


def test_prepare_writes_signals_labels_and_frozen_inventory(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _dataset(tmp_path, cfg)
    summary = prepare_t15(cfg, encode=_fake_encoder)
    assert summary["totals"] == {"train": 5, "val": 1}
    assert summary["concordancia_g2p"]["train"]["per_g2p_frente_autores"] == 0
    inventory = json.loads(Path(cfg["datos"]["inventario"]).read_text(encoding="utf-8"))
    assert inventory["totals"] == {"train": 5, "val": 1, "test": 1}
    assert set(inventory["sessions"][0]["files"]) == {"train"}
    output = Path(cfg["datos"]["preparados"])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verificacion_superada"] and manifest["blank_id"] == 40
    assert manifest["sesiones"] == {"train": ["t15.2023.08.11", "t15.2023.08.13"], "val": ["t15.2023.08.13"]}
    entry = next(f for f in manifest["files"] if f["split"] == "train" and f["session"] == "t15.2023.08.13")
    signals = np.load(output / entry["path"])
    original = read_t15_file(Path(cfg["datos"]["raiz"]) / entry["source"], labeled=True, num_features=4)
    assert entry["offsets"] == [0, 30, 65, 105]
    np.testing.assert_array_equal(signals[65:105], original[2].features)
    labels = json.loads((output / entry["labels"]).read_text(encoding="utf-8"))["targets"]
    assert labels[2]["phones"] == SENTENCES["Bring it closer."].split()
    assert labels[2]["ids"] == [cfg["datos"]["fonemas"].index(p) for p in labels[2]["phones"]]
    assert labels[2]["text"] == "bring it closer" and labels[0]["minimum_ctc_steps"] == 4
    # Una segunda ejecución reproduce el inventario; un HDF5 cambiado se rechaza.
    assert prepare_t15(cfg, encode=_fake_encoder) == summary
    _write_file(Path(cfg["datos"]["raiz"]) / "t15.2023.08.11" / "data_train.hdf5", cfg, ["Yes."],
                rng=np.random.default_rng(2))
    with pytest.raises(ValueError, match="inventario congelado"):
        prepare_t15(cfg, encode=_fake_encoder)


def test_prepare_fails_when_g2p_disagrees_but_keeps_report(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _dataset(tmp_path, cfg)
    with pytest.raises(ValueError, match="revisa el mapeo"):
        prepare_t15(cfg, encode=lambda text: ("AA", "SIL"))
    manifest = json.loads((Path(cfg["datos"]["preparados"]) / "manifest.json").read_text(encoding="utf-8"))
    assert not manifest["verificacion_superada"]
    assert manifest["concordancia_g2p"]["val"]["ejemplos"][0]["g2p"] == "AA SIL"
    other = copy.deepcopy(cfg)
    other["verificacion"]["per_maximo_g2p"] = 0.5
    other["t15"]["normalizacion"] = "otra"
    with pytest.raises(ValueError, match="otra firma"):
        prepare_t15(other, encode=_fake_encoder)


def test_project_g2p_matches_authors_example() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not Path(cfg["etiquetas"]["recursos"]).is_dir():
        pytest.skip("Faltan los recursos de g2p-en preparados.")
    from scripts.prepare_t15_data import g2p_encoder

    assert " ".join(g2p_encoder(cfg)("Bring it closer.")) == SENTENCES["Bring it closer."]


def _training_cfg(tmp_path: Path) -> dict:
    """Perfil t15_causal reducido sobre los HDF5 sintéticos ya preparados."""
    from src.data.speech_dataset import file_sha256

    data_cfg = _cfg(tmp_path)
    _dataset(tmp_path, data_cfg)
    prepare_t15(data_cfg, encode=_fake_encoder)
    cfg = yaml.safe_load(Path("configs/final/t15_causal.yaml").read_text(encoding="utf-8"))
    cfg["datos"].update(preparados=data_cfg["datos"]["preparados"], batch_size=2,
                        sesiones=["t15.2023.08.11", "t15.2023.08.13"])
    cfg["protocolo"].update(manifiesto=data_cfg["datos"]["inventario"],
                            sha256=file_sha256(Path(data_cfg["datos"]["inventario"])))
    cfg["modelo"].update(entrada=4, capa_dia=3, capas=2, unidades=8, kernel=2, stride=1)
    cfg["entrenamiento"].update(pasos=3, micro_batch_size=2, imprimir_cada=1)
    cfg["entrenamiento"]["learning_rate"]["decay_pasos"] = 2
    cfg["evaluacion"].update(cada_pasos=1, micro_batch_size=2)
    cfg["ejecucion"].update(dispositivo="cpu", hilos_cpu=1)
    cfg["salida"]["directorio"] = str(tmp_path / "checkpoints")
    cfg.pop("reanudacion")
    return cfg


def test_t15_dataset_keeps_session_ids_and_rejects_test(tmp_path: Path) -> None:
    from src.data.speech_dataset import preparation_signature
    from src.data.t15_dataset import T15Dataset

    cfg = _training_cfg(tmp_path)
    train, val = T15Dataset(cfg, "train"), T15Dataset(cfg, "val")
    assert (len(train), len(val)) == (5, 1)
    assert [len(r) for r in train.session_indices] == [2, 3] and [len(r) for r in val.session_indices] == [0, 1]
    sample = val[0]
    assert sample.session_id == 1 and sample.block == 4 and sample.reference == "Bring it closer."
    assert sample.features.shape == (30, 4) and sample.targets.tolist()[-1] == 39
    manifest = json.loads((Path(cfg["datos"]["preparados"]) / "manifest.json").read_text(encoding="utf-8"))
    assert preparation_signature(cfg) == manifest["signature"]
    with pytest.raises(ValueError, match="test"):
        T15Dataset(cfg, "test")
    wrong = copy.deepcopy(cfg)
    wrong["protocolo"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        T15Dataset(wrong, "train")
    wrong = copy.deepcopy(cfg)
    wrong["modelo"]["entrada"] = 8
    with pytest.raises(ValueError, match="no corresponden"):
        T15Dataset(wrong, "train")


def test_t15_trains_and_selects_by_val(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from src.inference.checkpoints import read_speech_checkpoint
    from src.training.speech import ejecutar_habla

    cfg = _training_cfg(tmp_path)
    run = SimpleNamespace(id="t15_prueba", summary={}, log=lambda *_args, **_kwargs: None)
    metrics = ejecutar_habla(cfg, run, checkpoint=None, solo_evaluar=False)
    assert metrics["frases"] == 1 and metrics["completo"] == 1
    state = read_speech_checkpoint(tmp_path / "checkpoints" / "t15_prueba" / "mejor_val.pt")
    assert state["streaming"]["normalization"] == "authors_previous_20_sentences"
    assert state["sessions"] == cfg["datos"]["sesiones"]
    assert run.summary["seleccion/metrica"] == "val/per"
