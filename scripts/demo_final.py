"""Demo final en la 4090: los cuatro sistemas evaluados en test, lado a lado.

    python scripts/demo_final.py --dry-run
    python scripts/demo_final.py

Carga los checkpoints elegidos en val, el trigrama completo y el LLM con los
pesos de val, y sirve la página en la interfaz local. Desde otro equipo:

    ssh -L 8767:127.0.0.1:8767 usuario@equipo-4090

y abre http://127.0.0.1:8767. No entrena ni abre W&B. Ctrl+C la cierra.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPEC_KEYS = {"servidor", "lenguaje", "hilos_cpu", "frases", "seed", "transmision", "modelos", "busquedas", "cadenas",
             "cifras_test", "salida"}
CHAIN_KEYS = {"nombre", "titulo", "detalle", "modelo", "semillas", "busqueda", "sistema_test", "reordenamiento"}


def demo_spec(path: Path) -> dict[str, Any]:
    """Lee el perfil: interfaz local, splits val/test, cadenas con modelo y búsqueda del perfil."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError(f"El perfil debe declarar exactamente: {sorted(SPEC_KEYS)}.")
    server = spec["servidor"]
    if server["host"] not in ("127.0.0.1", "localhost") or type(server["puerto"]) is not int \
            or not 0 <= server["puerto"] <= 65535:
        raise ValueError("La demo escucha solo en la interfaz local; se ve desde fuera con un túnel SSH.")
    if not spec["frases"] or set(spec["frases"]) - {"val", "test"}:
        raise ValueError("frases admite val y test.")
    if any(type(spec["transmision"][key]) is not int or spec["transmision"][key] <= 0
           for key in ("bloque_bins", "max_bloques_pendientes")):
        raise ValueError("Los bloques y la cola deben ser enteros positivos.")
    names = []
    for chain in spec["cadenas"]:
        if set(chain) != CHAIN_KEYS or chain["modelo"] not in spec["modelos"] or chain["busqueda"] not in spec["busquedas"]:
            raise ValueError(f"Cada cadena declara {sorted(CHAIN_KEYS)} con modelo y búsqueda del perfil.")
        rescoring = chain["reordenamiento"]
        if rescoring is not None:
            if set(rescoring) != {"nombre", "titulo", "detalle", "sistema_test", "perfil", "pesos"} \
                    or len(chain["semillas"]) < 2:
                raise ValueError(f"El LLM de {chain['nombre']} va sobre un ensamblado y declara su columna.")
            names.append(rescoring["nombre"])
        names.append(chain["nombre"])
    if len(set(names)) != len(names):
        raise ValueError("Los nombres de las columnas deben ser únicos.")
    return spec


def checkpoint_paths(spec: dict[str, Any]) -> dict[str, Path]:
    """Checkpoint seleccionado en val de cada semilla que usa alguna cadena."""
    from scripts.tune_speech_trigram import tuning_jobs

    paths = {}
    for name, model in spec["modelos"].items():
        seeds = sorted({seed for chain in spec["cadenas"] if chain["modelo"] == name for seed in chain["semillas"]})
        if seeds:
            for job, path in tuning_jobs({**model, "semillas": seeds}):
                paths[f"{name}_seed{job.seed}"] = path
    return paths


def read_test_rates(spec: dict[str, Any]) -> dict[str, float]:
    """WER de test de cada sistema de la evaluación única, para mostrarlo junto a su columna."""
    table = json.loads(Path(spec["cifras_test"]).read_text(encoding="utf-8"))
    if table.get("test_evaluated") is not True:
        raise ValueError(f"{spec['cifras_test']} no es la tabla de la evaluación de test.")
    return {name: entry["wer"]["media"] for name, entry in table["sistemas"].items()}


def _detail(text: str, rates: dict[str, float], system: str) -> str:
    rate = f"{100 * rates[system]:.2f}".replace(".", ",")
    return f"{text} · WER de test {rate} %"


def run(spec: dict[str, Any], dry_run: bool) -> int:
    """Carga todo una vez y sirve hasta Ctrl+C."""
    import torch

    from scripts.evaluate_test import rescoring_setup
    from scripts.train_text_decoder import load_config
    from src.app.final_demo import FinalDemoController, FinalDemoServer, Pipeline, Rescorer
    from src.app.speech_replay import DemoSamples
    from src.data.preprocessing import normalization_spec
    from src.data.speech_dataset import file_sha256
    from src.inference.llm_rescoring import load_language_model
    from src.inference.speech import OnlineSpeechDecoder
    from src.inference.trigram import TrigramDecoder
    from src.utils.seed import fijar_seed

    language_spec = yaml.safe_load(Path(spec["lenguaje"]).read_text(encoding="utf-8"))
    base = language_spec["busqueda"]
    for name, changes in spec["busquedas"].items():
        if set(changes) - set(base):
            raise ValueError(f"La búsqueda {name} cambia claves que no tiene la de partida.")
    paths = checkpoint_paths(spec)
    rates = read_test_rates(spec)
    rescorings = {chain["nombre"]: rescoring_setup(chain) for chain in spec["cadenas"]
                  if chain["reordenamiento"] is not None}
    for chain in spec["cadenas"]:
        if chain["nombre"] in rescorings:
            nbest = {**base, **spec["busquedas"][chain["busqueda"]]}["nbest"]
            if nbest != rescorings[chain["nombre"]]["nbest"]:
                raise ValueError(f"{chain['nombre']} pide {nbest} candidatas y los pesos del LLM se eligieron con "
                                 f"{rescorings[chain['nombre']]['nbest']}.")
    for name, path in paths.items():
        print(f"{name}: {path}")
    for chain in spec["cadenas"]:
        print(f"columna {chain['titulo']}: {chain['detalle']}")
        if chain["nombre"] in rescorings:
            print(f"columna {chain['reordenamiento']['titulo']}: pesos {rescorings[chain['nombre']]['weights']}")
    if dry_run:
        return 0
    torch.set_num_threads(spec["hilos_cpu"])
    fijar_seed(spec["seed"])
    with FinalDemoServer((spec["servidor"]["host"], spec["servidor"]["puerto"]), None) as server:
        output = Path(spec["salida"]) / ("servidor_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
        output.mkdir(parents=True, exist_ok=False)
        cfg = {**spec, "salida": str(output)}
        print("Cargando los checkpoints en CPU…", flush=True)
        decoders = {name: OnlineSpeechDecoder.from_checkpoint(path, "cpu") for name, path in paths.items()}
        first = next(iter(decoders.values())).checkpoint
        for name, decoder in decoders.items():
            checkpoint = decoder.checkpoint
            if (checkpoint.phones != first.phones or checkpoint.blank_id != first.blank_id
                    or checkpoint.sessions != first.sessions or checkpoint.data_signature != first.data_signature
                    or normalization_spec(checkpoint.config) != normalization_spec(first.config)):
                raise ValueError(f"{name} no comparte fonemas, sesiones, datos y normalización con los demás.")
        print("Comprobando las muestras…", flush=True)
        samples = DemoSamples(first, spec["seed"], tuple(spec["frases"]))
        rescorer = None
        if rescorings:
            (setup,) = rescorings.values()
            device = torch.device(setup["spec"]["ejecucion"]["dispositivo"])
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("El LLM pide CUDA, pero no está disponible.")
            print("Cargando el LLM…", flush=True)
            decoder_cfg = load_config(Path(setup["spec"]["decodificador"]))
            model, tokenizer, _ = load_language_model(setup["spec"], decoder_cfg, device)
            rescorer = Rescorer(model, tokenizer, setup["spec"], decoder_cfg["datos"], setup["weights"], device)
        print("Abriendo el trigrama. La lectura del grafo puede tardar…", flush=True)
        language = TrigramDecoder(language_spec, first.phones, first.blank_id, log_path=output / "trigram_worker.log")
        pipelines = []
        for chain in spec["cadenas"]:
            rescoring = chain["reordenamiento"]
            column = None if rescoring is None else {
                "nombre": rescoring["nombre"], "titulo": rescoring["titulo"],
                "detalle": _detail(rescoring["detalle"], rates, rescoring["sistema_test"])}
            pipelines.append(Pipeline(chain["nombre"], chain["titulo"], _detail(chain["detalle"], rates, chain["sistema_test"]),
                                      tuple(f"{chain['modelo']}_seed{seed}" for seed in chain["semillas"]),
                                      {**base, **spec["busquedas"][chain["busqueda"]]}, column))
        controller = FinalDemoController(decoders, language, samples, pipelines, rescorer, cfg)
        server.controller = controller
        try:
            (output / "servidor.json").write_text(json.dumps(
                {"config": cfg, "checkpoints": {name: {"path": str(path), "sha256": file_sha256(path)}
                                                for name, path in paths.items()},
                 "reordenamiento": {name: {key: value for key, value in setup.items() if key != "spec"}
                                    for name, setup in rescorings.items()},
                 "language_resources": language.resources, "training_updates": 0, "pid": os.getpid(),
                 "http_address": list(server.server_address)}, indent=2, ensure_ascii=False) + "\n")
            print(f"Demo lista: http://{server.server_address[0]}:{server.server_address[1]}", flush=True)
            print("Registro:", output, flush=True)
            server.serve_forever(poll_interval=0.2)
        finally:
            controller.close()
    return 0


def main() -> int:
    """Lee el perfil, comprueba checkpoints y pesos, y arranca la demo."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/final/demo.yaml"))
    parser.add_argument("--port", type=int, help="puerto HTTP; 0 elige uno libre")
    parser.add_argument("--dry-run", action="store_true", help="comprueba checkpoints y pesos sin cargar nada")
    args = parser.parse_args()
    try:
        spec = demo_spec(args.config)
        if args.port is not None:
            spec["servidor"]["puerto"] = args.port
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = str(spec["hilos_cpu"])
        return run(spec, args.dry_run)
    except KeyboardInterrupt:
        return 0
    except (ValueError, OSError, RuntimeError, LookupError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
