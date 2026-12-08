"""Demo final: una frase de val o test transmitida una vez y decodificada por los cuatro sistemas.

Cada bloque recibido se reparte a tres cadenas: la réplica, el modelo de 20k
pasos y el ensamblado de sus cinco semillas. El ensamblado da dos columnas: su
frase del trigrama y la reordenada con el LLM al cerrar la frase. Todas
comparten un único trigrama; cada frase conserva su búsqueda. Solo carga
checkpoints, el grafo y el LLM, y responde: no entrena ni lee referencias para
decidir nada.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from queue import Full, Queue, SimpleQueue
import threading
from time import perf_counter
import traceback
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import torch

from src.app.speech_http import STATIC, TERMINAL, DemoHandler, DemoHTTPServer, RequestError, StreamInbox
from src.app.speech_replay import DemoSamples, ReplaySample
from src.data.speech import BIN_SECONDS
from src.inference.ctc import IncrementalCTC
from src.inference.ensemble import average_log_probabilities
from src.inference.llm_rescoring import candidate_scores, choose_candidate, combined_scores
from src.inference.speech import OnlineSpeechDecoder
from src.inference.trigram import TrigramDecoder


@dataclass(frozen=True)
class Pipeline:
    """Una cadena GRU(s) + trigrama; con `rescored` añade la columna reordenada con el LLM."""

    name: str
    title: str
    detail: str
    members: tuple[str, ...]
    search: dict[str, Any]
    rescored: dict[str, str] | None = None


@dataclass(frozen=True)
class Rescorer:
    """LLM ya cargado, su perfil, el formato del adaptador y los pesos elegidos en val."""

    model: Any
    tokenizer: Any
    spec: dict[str, Any]
    data: dict[str, Any]
    weights: dict[str, float]
    device: torch.device


class FanOut:
    """Cola de entrada que entrega cada bloque a todas las cadenas, o a ninguna si alguna está llena."""

    def __init__(self, names: list[str], capacity: int) -> None:
        """Una cola acotada por cadena."""
        self.queues: dict[str, Queue[np.ndarray | None]] = {name: Queue(maxsize=capacity) for name in names}

    def put_nowait(self, item: np.ndarray | None) -> None:
        """Encola en todas a la vez; un solo productor, el receptor HTTP con el cerrojo tomado."""
        if any(queue.full() for queue in self.queues.values()):
            raise Full
        for queue in self.queues.values():
            queue.put_nowait(item)


class MultiInbox(StreamInbox):
    """Recepción de una frase con progreso propio por columna."""

    def __init__(self, sample: ReplaySample, block_bins: int, capacity: int, pipelines: list[Pipeline]) -> None:
        """Columnas en el orden de pantalla: cada cadena y, tras la del ensamblado, la del LLM."""
        super().__init__(sample, block_bins, capacity)
        self.normalization = sample.normalization
        self.split = sample.split
        self.queue = FanOut([pipeline.name for pipeline in pipelines], capacity)  # type: ignore[assignment]
        self.columns: dict[str, dict[str, Any]] = {}
        for pipeline in pipelines:
            self.columns[pipeline.name] = _column(pipeline.title, pipeline.detail)
            if pipeline.rescored is not None:
                self.columns[pipeline.rescored["nombre"]] = _column(pipeline.rescored["titulo"],
                                                                    pipeline.rescored["detalle"], status="waiting")
        self.pipeline_bins = {pipeline.name: 0 for pipeline in pipelines}

    def cancel(self) -> None:
        """Despierta a cada cadena que espera señal; una con la cola llena ve la cancelación al leer."""
        if self.status not in TERMINAL:
            self.status = "cancelling"
            self.cancelled.set()
            for queue in self.queue.queues.values():  # type: ignore[attr-defined]
                with suppress(Full):
                    queue.put_nowait(None)

    def snapshot(self) -> dict[str, Any]:
        """Progreso común (la cadena más lenta) y el texto de cada columna."""
        state = super().snapshot()
        state["split"] = self.split
        state["systems"] = {
            name: {**column, "phones": list(column["phones"]),
                   "top_candidates": None if column["top_candidates"] is None else list(column["top_candidates"])}
            for name, column in self.columns.items()
        }
        return state


def _column(title: str, detail: str, status: str = "decoding") -> dict[str, Any]:
    return {"title": title, "detail": detail, "text": "", "phones": [], "status": status, "processed_bins": 0,
            "packet_ms": 0.0, "processing_ms": 0.0, "llm_ms": None, "candidates": None, "chosen": None,
            "top_candidates": None}


def _top_candidates(candidates: Any, scores: list[float], chosen: int, limit: int = 5) -> list[dict[str, Any]]:
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:limit]
    if 0 not in order and candidates:
        order = [*order[:-1], 0]
    return [{"rank": index + 1, "sentence": candidates[index].sentence, "score": round(float(scores[index]), 2),
             "chosen": index == chosen} for index in order]


class FinalDemoController:
    """Un despachador por frase y un hilo por cadena; los handlers HTTP solo reciben y consultan."""

    def __init__(
        self, decoders: dict[str, OnlineSpeechDecoder], language: TrigramDecoder, samples: DemoSamples,
        pipelines: list[Pipeline], rescorer: Rescorer | None, cfg: dict[str, Any],
    ) -> None:
        """Comparte pesos, grafo y LLM; crea estados nuevos para cada frase."""
        if any(pipeline.rescored is not None for pipeline in pipelines) and rescorer is None:
            raise ValueError("Una cadena pide el LLM, pero no está cargado.")
        self.decoders, self.language, self.samples = decoders, language, samples
        self.pipelines, self.rescorer, self.cfg = pipelines, rescorer, cfg
        self.decoder = decoders[pipelines[0].members[0]]
        self.columns = []
        for pipeline in pipelines:
            self.columns.append({"name": pipeline.name, "title": pipeline.title, "detail": pipeline.detail})
            if pipeline.rescored is not None:
                self.columns.append({"name": pipeline.rescored["nombre"], "title": pipeline.rescored["titulo"],
                                     "detail": pipeline.rescored["detalle"]})
        self.lock = threading.RLock()
        self.language_lock = threading.Lock()
        self.split = cfg["frases"][0]
        self.sample: ReplaySample | None = None
        self.active: MultiInbox | None = None
        self.loading_sample = False
        self.fatal_error: str | None = None
        self.call_owner: str | None = None
        self._jobs: SimpleQueue[MultiInbox | None] = SimpleQueue()
        self._worker = threading.Thread(target=self._work, name="final-demo", daemon=True)
        self._worker.start()

    def state(self) -> dict[str, Any]:
        """Estado sin bloquear por la GRU, el WFST ni el LLM."""
        with self.lock:
            return {"ready": self.fatal_error is None, "error": self.fatal_error,
                    "loading_sample": self.loading_sample, "cpu_threads": self.cfg["hilos_cpu"],
                    "block_bins": self.cfg["transmision"]["bloque_bins"], "bin_ms": BIN_SECONDS * 1000,
                    "splits": list(self.cfg["frases"]), "split": self.split, "columns": self.columns,
                    "llm_device": str(self.rescorer.device) if self.rescorer else None,
                    "sample_id": self.sample.id if self.sample else None, "call_active": False,
                    "stream": self.active.snapshot() if self.active else None}

    def _idle(self) -> bool:
        return not self.loading_sample and not (self.active and self.active.status not in TERMINAL)

    def view(self, sample_id: str, offset: int) -> dict[str, Any]:
        """Sincroniza otro navegador entregando solo los bins ya recibidos."""
        with self.lock:
            if self.sample is None or sample_id != self.sample.id:
                raise RequestError("La muestra ha cambiado; vuelve a consultar el estado.", 409)
            received = self.active.received_bins if self.active else 0
            if not 0 <= offset <= received:
                raise RequestError("La posición de la vista no corresponde a la recepción.", 409)
            return {"sample": self.sample.metadata(), "start": offset,
                    "features": self.sample.raw[offset:received].tolist(), "received_bins": received}

    def load_sample(self, split: str | None = None) -> dict[str, Any]:
        """Prepara una frase aleatoria del split elegido cuando no hay otra en curso."""
        split = split or self.split
        if split not in self.cfg["frases"]:
            raise RequestError("La demo solo reproduce frases de val o de test.")
        with self.lock:
            if not self._idle():
                raise RequestError("Detén la transmisión antes de elegir otra muestra.", 409)
            self.loading_sample = True
        try:
            sample = self.samples.load(split)
            payload = sample.payload()
            with self.lock:
                self.sample, self.active, self.split = sample, None, split
            return payload
        finally:
            with self.lock:
                self.loading_sample = False

    def start(self, sample_id: str) -> dict[str, Any]:
        """Reserva una frase y la entrega al despachador."""
        with self.lock:
            if self.fatal_error:
                raise RequestError(self.fatal_error, 503)
            if not self._idle():
                raise RequestError("Ya hay una transmisión activa.", 409)
            if self.sample is None or sample_id != self.sample.id:
                raise RequestError("Carga primero una muestra válida.", 409)
            spec = self.cfg["transmision"]
            self.active = MultiInbox(self.sample, spec["bloque_bins"], spec["max_bloques_pendientes"], self.pipelines)
            self._jobs.put(self.active)
            return self.active.snapshot()

    def command(self, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Valida cada petición antes de modificar la recepción de su frase."""
        with self.lock:
            flow = self.active
            if flow is None or payload.get("stream_id") != flow.id:
                raise RequestError("La petición no corresponde a la transmisión activa.", 409)
            if operation == "block":
                accepted = flow.accept(payload.get("sequence"), payload.get("features"),
                                       self.decoder.checkpoint.model.input_features)
                return {"accepted": accepted, "received_bins": flow.received_bins}
            if operation == "finish":
                flow.finish()
            elif operation == "cancel":
                flow.cancel()
            else:
                raise RequestError("Operación desconocida.", 404)
            return flow.snapshot()

    def _work(self) -> None:
        while (flow := self._jobs.get()) is not None:
            threads = [threading.Thread(target=self._run, args=(flow, pipeline), name=f"cadena-{pipeline.name}",
                                        daemon=True) for pipeline in self.pipelines]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            with self.lock:
                failed = any(column["status"] == "error" for column in flow.columns.values())
                if failed:
                    flow.status = "error"
                    flow.error = flow.error or "La decodificación se ha detenido. Consulta la terminal del servidor."
                    self.fatal_error = flow.error
                else:
                    flow.status = "cancelled" if flow.cancelled.is_set() else "finished"
                flow.elapsed_ms = (perf_counter() - flow.started) * 1000
                record = flow.snapshot()
            try:
                directory = Path(self.cfg["salida"])
                directory.mkdir(parents=True, exist_ok=True)
                (directory / (flow.id + ".json")).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
            except OSError:
                traceback.print_exc()
                with self.lock:
                    self.fatal_error = "No se pudo guardar el registro. Revisa la terminal y el espacio en disco."

    def _set(self, flow: MultiInbox, name: str, **values: Any) -> None:
        with self.lock:
            flow.columns[name].update(values)

    def _run(self, flow: MultiInbox, pipeline: Pipeline) -> None:
        """GRU(s), media de log-probabilidades si hay varias, trigrama y, al cerrar, el LLM."""
        words = None
        try:
            options = {} if flow.normalization is None else {"normalization": flow.normalization}
            members = [self.decoders[name] for name in pipeline.members]
            depths = [member.checkpoint.model.num_layers for member in members]
            streams = [member.start(flow.session, layers=(depth,), **options)
                       for member, depth in zip(members, depths, strict=True)]
            symbols, blank_id = members[0].checkpoint.phones, members[0].checkpoint.blank_id
            ctc, phones = IncrementalCTC(blank_id), []
            with self.language_lock:
                self.language.configure(pipeline.search)
                words = self.language.start()
            queue = flow.queue.queues[pipeline.name]  # type: ignore[attr-defined]
            while not flow.cancelled.is_set():
                packet = queue.get()
                if packet is None or flow.cancelled.is_set():
                    break
                started = perf_counter()
                logits = [stream.push_with_logits(packet).logits[depth]
                          for stream, depth in zip(streams, depths, strict=True)]
                combined = logits[0] if len(logits) == 1 or not logits[0].shape[0] \
                    else average_log_probabilities(logits)
                if combined.shape[0]:
                    phones += ctc.push(combined)
                    with self.language_lock:
                        text = words.push(combined)
                else:
                    text = words.text
                milliseconds = (perf_counter() - started) * 1000
                with self.lock:
                    flow.pipeline_bins[pipeline.name] += len(packet)
                    flow.processed_bins = min(flow.pipeline_bins.values())
                    flow.columns[pipeline.name].update(
                        text=text, phones=[symbols[phone] for phone in phones], packet_ms=milliseconds,
                        processing_ms=flow.columns[pipeline.name]["processing_ms"] + milliseconds,
                        processed_bins=flow.pipeline_bins[pipeline.name])
                    flow.packet_ms = milliseconds
            for stream in streams:
                stream.finish()
            with self.language_lock:
                if flow.cancelled.is_set():
                    words.abort()
                    text = words.text
                else:
                    text = words.finish()
                candidates = words.candidates
            words = None
            cancelled = flow.cancelled.is_set()
            self._set(flow, pipeline.name, text=text, status="cancelled" if cancelled else "finished",
                      candidates=len(candidates))
            if pipeline.rescored is None:
                return
            column = pipeline.rescored["nombre"]
            if cancelled or not candidates:
                self._set(flow, column, text=text, status="cancelled" if cancelled else "finished", candidates=0)
                return
            self._set(flow, column, text=text, status="rescoring", candidates=len(candidates))
            started = perf_counter()
            rescorer = self.rescorer
            phone_text = " ".join(symbols[phone] for phone in phones)
            llm, conditional = candidate_scores(rescorer.model, rescorer.tokenizer,
                                                [candidate.sentence for candidate in candidates], phone_text,
                                                rescorer.spec, rescorer.data, rescorer.device)
            scores = combined_scores(candidates, llm, conditional, rescorer.weights)
            chosen = choose_candidate(candidates, llm, conditional, rescorer.weights)
            self._set(flow, column, text=candidates[chosen].sentence, status="finished", chosen=chosen,
                      top_candidates=_top_candidates(candidates, scores, chosen),
                      llm_ms=(perf_counter() - started) * 1000,
                      phones=[symbols[phone] for phone in phones])
        except Exception:
            traceback.print_exc()
            with self.lock:
                for name in (pipeline.name, *(() if pipeline.rescored is None else (pipeline.rescored["nombre"],))):
                    flow.columns[name]["status"] = "error"
                flow.cancel()
        finally:
            if words is not None:
                with suppress(Exception), self.language_lock:
                    words.abort()

    def close(self) -> None:
        """Cancela la frase y cierra el trabajador nativo antes de salir."""
        with self.lock:
            if self.active:
                self.active.cancel()
        self._jobs.put(None)
        self._worker.join(timeout=10)
        self.language.close()


class FinalDemoServer(DemoHTTPServer):
    """Servidor de la demo final en la interfaz local; se ve desde otro equipo con un túnel SSH."""

    def __init__(self, address: tuple[str, int], controller: FinalDemoController | None) -> None:
        """Asocia las conexiones HTTP con el controlador de los cuatro sistemas."""
        self.controller = controller
        self.calls = None
        ThreadingHTTPServer.__init__(self, address, FinalDemoHandler)


class FinalDemoHandler(DemoHandler):
    """Página de cuatro columnas y la misma API de recepción por bloques, con elección de split."""

    def do_GET(self) -> None:
        """Sirve la página final; el estado y la vista los resuelve el handler de la demo base."""
        path = urlsplit(self.path).path
        assets = {"/": ("final.html", "text/html; charset=utf-8"),
                  "/final.js": ("final.js", "text/javascript; charset=utf-8"),
                  "/final.css": ("final.css", "text/css; charset=utf-8"),
                  "/style.css": ("style.css", "text/css; charset=utf-8")}
        if path in assets:
            name, mime = assets[path]
            self._respond(200, (STATIC / name).read_bytes(), mime)
        elif path in ("/api/state", "/api/view"):
            super().do_GET()
        else:
            self._json(404, {"error": "Ruta no disponible."})

    def do_POST(self) -> None:
        """Recibe señal cruda y devuelve el acuse antes de procesarla."""
        try:
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.close_connection = True
                raise RequestError("La petición debe proceder de esta misma web.", 403)
            if self.headers.get_content_type() != "application/json":
                raise RequestError("La petición debe usar application/json.", 415)
            size = int(self.headers.get("Content-Length", "0"))
            controller = self.server.controller
            limit = controller.cfg["transmision"]["bloque_bins"] * controller.decoder.checkpoint.model.input_features * 40 + 4096
            if not 0 < size <= limit:
                self.close_connection = True
                raise RequestError("El cuerpo de la petición no tiene un tamaño válido.", 413)
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise RequestError("Se esperaba un objeto JSON.")
            operation = urlsplit(self.path).path.removeprefix("/api/")
            if operation == "sample":
                self._json(200, controller.load_sample(payload.get("split")))
            elif operation == "start":
                self._json(201, controller.start(payload.get("sample_id")))
            elif operation in ("block", "finish", "cancel"):
                self._json(202, controller.command(operation, payload))
            else:
                raise RequestError("Ruta no disponible.", 404)
        except RequestError as error:
            self._json(error.status, {"error": str(error)})
        except (ValueError, TypeError, OverflowError) as error:
            self._json(400, {"error": str(error)})
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "No se pudo preparar la muestra. Consulta la terminal del servidor."})
