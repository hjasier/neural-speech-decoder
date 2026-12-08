"""Demo final: una transmisión, cuatro columnas, búsquedas por frase y el LLM al cerrar."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Callable, Iterator
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch
import yaml

import src.app.final_demo as final_demo
from scripts.demo_final import demo_spec, read_test_rates
from src.app.final_demo import FinalDemoController, FinalDemoServer, Pipeline, Rescorer
from src.app.speech_replay import ReplaySample

ROOT = Path(__file__).resolve().parents[1]
PARTIDA = {"blank_penalty": 0.69, "nbest": 1}
AJUSTADA = {"blank_penalty": 2.7, "nbest": 100}


class FakeDecoder:
    """GRU simulada: cada bloque da logits seguros por su fonema, o por blank en los impares."""

    def __init__(self, phone: int) -> None:
        self.phone = phone
        self.checkpoint = SimpleNamespace(model=SimpleNamespace(num_layers=5, input_features=256),
                                          phones=("A", "B"), blank_id=2)
        self.normalizations: list[object] = []

    def start(self, session: str, *, layers: tuple[int, ...], normalization: object = None) -> SimpleNamespace:
        self.normalizations.append(normalization)

        def push(values: np.ndarray) -> SimpleNamespace:
            logits = torch.zeros((len(values), 3))
            logits[:, self.phone] = 5.0
            return SimpleNamespace(logits={5: logits})

        return SimpleNamespace(push_with_logits=push, finish=lambda: None)


class FakeLanguage:
    """Trigrama simulado: la frase depende de la búsqueda con la que nació y de la clase media."""

    def __init__(self) -> None:
        self.search: dict = {}
        self.started: list[dict] = []
        self.finished = self.aborted = 0
        self.lock = threading.Lock()

    def configure(self, search: dict) -> None:
        self.search = dict(search)

    def start(self) -> SimpleNamespace:
        search = dict(self.search)
        self.started.append(search)
        stream = SimpleNamespace(text="", candidates=(), closed=False)

        def push(logits: torch.Tensor) -> str:
            assert self.lock.acquire(blocking=False), "dos cadenas usan el trigrama a la vez"
            try:
                time.sleep(0.002)
                stream.text = f"blank {search['blank_penalty']} clase {int(logits.mean(0).argmax())}"
            finally:
                self.lock.release()
            return stream.text

        def finish() -> str:
            self.finished += 1
            stream.candidates = (SimpleNamespace(sentence=stream.text, acoustic_score=0.0, language_score=0.0),
                                 SimpleNamespace(sentence="la del llm", acoustic_score=-1.0, language_score=0.0))
            return stream.text

        def abort() -> None:
            if not stream.closed:
                self.aborted += 1
                stream.closed = True

        stream.push, stream.finish, stream.abort = push, finish, abort
        return stream

    def close(self) -> None:
        pass


@contextmanager
def final_demo_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple]:
    raw = np.zeros((9, 256), dtype=np.float32)
    statistics = SimpleNamespace(session="dia")
    samples = {split: ReplaySample(f"{split}-sample", "dia", 3, raw, "frase de referencia", np.zeros(256),
                                   np.ones(256), split, statistics) for split in ("val", "test")}
    decoders = {"replica_seed0": FakeDecoder(0), **{f"pasos_20k_seed{seed}": FakeDecoder(1 if seed else 0)
                                                    for seed in range(5)}}
    pipelines = [Pipeline("replica", "1", "réplica", ("replica_seed0",), PARTIDA),
                 Pipeline("pasos_20k", "2", "20k", ("pasos_20k_seed0",), AJUSTADA),
                 Pipeline("ensamblado", "3", "ensamblado", tuple(f"pasos_20k_seed{seed}" for seed in range(5)),
                          AJUSTADA, {"nombre": "ensamblado_llm", "titulo": "4", "detalle": "llm"})]
    scored = []

    def fake_scores(model, tokenizer, sentences, phones, spec, data, device):
        scored.append((list(sentences), phones))
        return [0.0, 5.0], [0.0, 0.0]

    monkeypatch.setattr(final_demo, "candidate_scores", fake_scores)
    weights = {"ngrama": 1.0, "llm": 1.0, "condicionada": 0.0, "palabras": 0.0}
    rescorer = Rescorer(None, None, {}, {}, weights, torch.device("cpu"))
    cfg = {"frases": ["test", "val"], "hilos_cpu": 2, "salida": str(tmp_path),
           "transmision": {"bloque_bins": 2, "max_bloques_pendientes": 8}}
    language = FakeLanguage()
    controller = FinalDemoController(decoders, language, SimpleNamespace(load=lambda split: samples[split]),
                                     pipelines, rescorer, cfg)
    server = FinalDemoServer(("127.0.0.1", 0), controller)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"

    def request(operation: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode()
        with urlopen(Request(f"{url}/api/{operation}", data=body, headers={"Content-Type": "application/json"}),
                     timeout=3) as response:
            return json.load(response)

    try:
        yield request, url, decoders, language, scored
    finally:
        server.shutdown()
        controller.close()
        server.server_close()
        thread.join(timeout=2)


def wait_terminal(request: Callable) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        stream = request("state")["stream"]
        if stream and stream["status"] in ("finished", "cancelled", "error"):
            return stream
        time.sleep(0.02)
    raise AssertionError("La demo no terminó la frase.")


def send_all(request: Callable, sample: dict, stream_id: str, block: int = 2) -> None:
    for sequence, start in enumerate(range(0, sample["bins"], block)):
        request("block", {"stream_id": stream_id, "sequence": sequence,
                          "features": sample["features"][start:start + block]})


def test_one_stream_feeds_four_columns_with_their_searches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with final_demo_server(tmp_path, monkeypatch) as (request, url, decoders, language, scored):
        state = request("state")
        assert [column["name"] for column in state["columns"]] == ["replica", "pasos_20k", "ensamblado",
                                                                   "ensamblado_llm"]
        assert state["splits"] == ["test", "val"] and state["split"] == "test"
        with urlopen(url + "/", timeout=3) as page:
            assert "cuatro decodificadores" in page.read().decode().lower()
        sample = request("sample", {"split": "val"})
        assert sample["split"] == "val" and request("state")["split"] == "val"
        flow = request("start", {"sample_id": sample["id"]})
        send_all(request, sample, flow["id"])
        request("finish", {"stream_id": flow["id"]})
        stream = wait_terminal(request)
        systems = stream["systems"]
        assert stream["status"] == "finished" and stream["processed_bins"] == sample["bins"]
        # Cada cadena nace con su búsqueda: la réplica con la de partida, las otras con la ajustada.
        assert systems["replica"]["text"] == "blank 0.69 clase 0"
        assert systems["pasos_20k"]["text"] == "blank 2.7 clase 0"
        # Ensamblado: cuatro semillas por el fonema 1 contra una por el 0.
        assert systems["ensamblado"]["text"] == "blank 2.7 clase 1"
        assert systems["ensamblado"]["phones"] == ["B"]
        assert systems["ensamblado_llm"]["text"] == "la del llm" and systems["ensamblado_llm"]["chosen"] == 1
        assert systems["ensamblado_llm"]["top_candidates"] == [
            {"rank": 2, "sentence": "la del llm", "score": 4.0, "chosen": True},
            {"rank": 1, "sentence": "blank 2.7 clase 1", "score": 0.0, "chosen": False},
        ]
        assert scored == [(["blank 2.7 clase 1", "la del llm"], "B")]
        assert sorted(search["blank_penalty"] for search in language.started) == [0.69, 2.7, 2.7]
        # Todas las GRU reciben la normalización de la frase (modo rodante).
        assert all(decoder.normalizations and all(item.session == "dia" for item in decoder.normalizations)
                   for decoder in decoders.values())
        assert len(decoders["pasos_20k_seed0"].normalizations) == 2  # en la cadena 2 y en el ensamblado
        assert (tmp_path / f"{flow['id']}.json").is_file()


def test_cancelling_stops_every_chain_without_the_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with final_demo_server(tmp_path, monkeypatch) as (request, _url, _decoders, language, scored):
        sample = request("sample", {"split": "test"})
        flow = request("start", {"sample_id": sample["id"]})
        request("block", {"stream_id": flow["id"], "sequence": 0, "features": sample["features"][:2]})
        request("cancel", {"stream_id": flow["id"]})
        stream = wait_terminal(request)
        assert stream["status"] == "cancelled" and scored == []
        assert {system["status"] for system in stream["systems"].values()} == {"cancelled"}
        assert language.aborted == 3 and language.finished == 0
        # Tras cancelar se puede elegir otra frase.
        assert request("sample", {"split": "test"})["id"] == "test-sample"


def test_repository_demo_profile_is_local_and_shows_test_rates(tmp_path: Path) -> None:
    spec = demo_spec(ROOT / "configs/final/demo.yaml")
    assert [chain["nombre"] for chain in spec["cadenas"]] == ["replica", "pasos_20k", "ensamblado"]
    assert spec["cadenas"][2]["reordenamiento"]["perfil"] == "configs/final/reordenamiento_llm_ensamblado.yaml"
    assert spec["busquedas"]["ajustada"]["nbest"] == 100
    remote = yaml.safe_load((ROOT / "configs/final/demo.yaml").read_text())
    remote["servidor"]["host"] = "0.0.0.0"
    (tmp_path / "demo.yaml").write_text(yaml.safe_dump(remote))
    with pytest.raises(ValueError, match="interfaz local"):
        demo_spec(tmp_path / "demo.yaml")
    table = {"test_evaluated": True, "sistemas": {"replica": {"wer": {"media": 0.2693}}}}
    (tmp_path / "test.json").write_text(json.dumps(table))
    assert read_test_rates({"cifras_test": str(tmp_path / "test.json")}) == {"replica": 0.2693}
    (tmp_path / "test.json").write_text(json.dumps({**table, "test_evaluated": False}))
    with pytest.raises(ValueError, match="evaluación de test"):
        read_test_rates({"cifras_test": str(tmp_path / "test.json")})


# Con normalización rodante el visor calcula las estadísticas de la frase y las comprueba con la caché.
def test_replay_samples_support_rolling_normalization_and_test(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.app.speech_replay as replay

    raw = np.arange(6 * 256, dtype=np.float32).reshape(6, 256)
    statistics = SimpleNamespace(session="dia", mean=np.ones(256), std=np.full(256, 2.0), epsilon=0.0,
                                 transform_features=lambda values, _name: (values - 1.0) / 2.0)
    prepared = SimpleNamespace(session_id=0, trial_index=1, block=4, reference="hola",
                               features=torch.from_numpy((raw - 1.0) / 2.0))

    class Dataset:
        def __init__(self, cfg: dict, split: str) -> None:
            self.split, self.sessions, self.root = split, ["dia"], Path("raiz")

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> SimpleNamespace:
            return prepared

    sources = {"files": [{"split": split, "session": "dia", "source_sha256": split} for split in ("train", "test")]}
    read_paths, normalized = [], []
    monkeypatch.setattr(replay, "SpeechDataset", Dataset)
    monkeypatch.setattr(replay, "preparation_signature", lambda cfg: "firma")
    monkeypatch.setattr(replay, "read_speech_protocol", lambda cfg: {"sessions": [{"session": "dia", "train": [0]}]})
    monkeypatch.setattr(replay.Path, "read_text", lambda self, *args, **kwargs: json.dumps(sources))
    monkeypatch.setattr(replay.Path, "stat", lambda self: SimpleNamespace(st_size=1, st_mtime_ns=1))
    monkeypatch.setattr(replay, "file_sha256", lambda path: path.parent.name)
    monkeypatch.setattr(replay, "load_session", lambda path: read_paths.append(path) or SimpleNamespace(
        trials=[None, SimpleNamespace(index=1, block=4)]))
    monkeypatch.setattr(replay, "extract_model_features", lambda trial: raw)
    monkeypatch.setattr(replay, "session_trial_normalizations", lambda cfg, name, train_indices: normalized.append(
        train_indices) or {"train": [None, None], "test": [None, statistics]})
    checkpoint = SimpleNamespace(config={"datos": {"raiz": "datos"}, "preprocesamiento": {"normalizacion": {
        "modo": "rodante"}}}, sessions=["dia"], data_signature="firma", normalization={})
    monkeypatch.setattr(replay, "normalization_spec", lambda cfg: cfg["preprocesamiento"]["normalizacion"])
    samples = replay.DemoSamples(checkpoint, 0, ("test", "val"))
    sample = samples.load("test")
    assert sample.split == "test" and sample.normalization is statistics and sample.metadata()["split"] == "test"
    assert read_paths == [Path("datos/test/dia.mat")] and normalized == [[0]]
    with pytest.raises(ValueError, match="split"):
        samples.load("train")
