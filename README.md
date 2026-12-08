# Decodificación causal de habla desde señales cerebrales

Réplica causal en PyTorch de **Willett et al. (2023), A high-performance speech neuroprosthesis** sobre los datos públicos de **T12**, ampliada con mejoras del decodificador acústico, reordenamiento con un LLM (**Qwen2.5-3B + LoRA**) y pruebas de transferencia entre participantes con **T15** (Card et al., 2024).

- **Paper base:** [A high-performance speech neuroprosthesis](https://doi.org/10.1038/s41586-023-06377-x) · [Implementación oficial (speechBCI)](https://github.com/fwillett/speechBCI)
- **Experimentos:** [Weights & Biases · tiiac-2026](https://wandb.ai/aaurre-deusto/tiiac-2026)
- **Resultados y tablas:** [docs/resultados/](docs/resultados/)
- **Autor:** Asier Aurre

<!-- TODO: sustituir por el GIF de la demo final -->
<img width="800" height="301" alt="demo" src="https://github.com/user-attachments/assets/152dc1bc-5ef9-4c01-ad6e-8561a39be824" />

<img width="704" height="360" alt="ezgif-14beffe256c47bf8" src="https://github.com/user-attachments/assets/ad3cf1ff-691c-42aa-a8d6-20b9fdd9a1f1" />



## Resultados principales (test T12, 880 frases)

Todas las decisiones de diseño se tomaron en validación (5 semillas, intervalos de confianza del 95 % por bootstrap pareado) y los cuatro sistemas finales se evaluaron **una única vez** en test, de forma estrictamente causal en bloques de 80 ms:

| Sistema | PER test | WER test | Δ WER pareado [IC 95 %] | WER val |
|---|---:|---:|---:|---:|
| 1. Réplica causal (búsqueda original) | 24,30 ± 0,57 % | 26,93 ± 0,74 % | — | 28,20 % |
| 2. 20.001 pasos + búsqueda ajustada | 22,82 ± 0,34 % | 25,48 ± 0,47 % | −1,45 [−2,04 a −0,88] | 26,40 % |
| 3. Ensamblado (5 semillas) | 22,31 % | 23,61 % | −1,87 [−2,56 a −1,20] | 25,23 % |
| **4. Ensamblado + reordenamiento LLM (Qwen2.5-3B)** | **22,31 %** | **21,66 %** | **−1,95 [−2,71 a −1,19]** | **23,00 %** |

En conjunto, el sistema final reduce el WER de test en **5,26 puntos** frente a la réplica (IC 95 %: 4,38 a 6,16). Además, en validación se estudió la traducción directa de fonemas a texto con T5 y Qwen (35,7–37,0 % de WER, por detrás del trigrama) y la transferencia entre T12 y T15 (modelo compartido y curva de calibración para un nuevo usuario).

## Instalación

Python 3.12:

```bash
git clone https://github.com/hjasier/tic_proyecto.git
cd tic_proyecto
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Para ejecutar el smoke completo con WFST y la demo con trigrama hace falta también el [runtime CPU del trigrama](docs/instalacion_runtime_trigrama.md).

## Datos

```bash
python scripts/get_data.py --dataset speech_2023 --files competitionData.tar.gz
python scripts/get_phoneme_resources.py --config configs/entrenos_online/speech_online.yaml
python scripts/prepare_phoneme_labels.py --config configs/entrenos_online/speech_online.yaml
python scripts/prepare_speech_data.py --config configs/final/t12_causal.yaml
```

`scripts/get_data.py` descarga `competitionData` desde [Drive](https://drive.google.com/file/d/1poJhxAJv2G9tcgf-g3CsFH_ej0uX_GsC/view) (3,67 GB comprimidos, licencia CC0 1.0) y verifica su SHA-256 antes de descomprimirlo. Si Drive bloquea la descarga, el script muestra el enlace directo para dejar el archivo en `data/` y reanudar la verificación.

La partición final de T12 usa las 24 sesiones públicas: **6.900 frases de entrenamiento, 1.900 de validación y 880 de test** (congelada en `docs/datasets/speech_2023/particion_t12_v2.json`). Para los experimentos de transferencia se añaden las 45 sesiones públicas de **T15** (`scripts/prepare_t15_data.py`, 8.072 train y 1.426 val).

## Ejecución

```bash
# Comprobación rápida en CPU (datos reales de T12, mini-GRU y mini-trigrama)
python run.py --smoke

# Entrenar un modelo causal
wandb login
python run.py --config configs/final/t12_causal.yaml

# Lanzar una cola completa de variantes y semillas (GPU)
python scripts/run_queue.py --config configs/final/cola_replica.yaml

# Demo final con los 4 sistemas lado a lado (en servidor con GPU, puerto 8767 vía túnel SSH)
python scripts/demo_final.py
```

Si quieres lanzar el smoke sin descargar T12, usa `TIIAC_SMOKE_DATOS=sinteticos python run.py --smoke`. La demo anterior de un solo modelo en CPU local sigue disponible en `scripts/demo_speech_http.py` (puerto 8766).

## Estructura

```text
configs/       Perfiles YAML de entrenamiento, evaluación, LLM y demo
src/data/      Carga de T12/T15, particiones y normalización rodante
src/models/    Arquitectura GRU causal y salidas de fonemas
src/training/  Entrenamiento, bootstrap y reordenamiento
src/inference/ Decodificación causal por bloques, ensamblado, trigrama y LLM
src/app/       Demo final de 4 columnas y visor web
scripts/       Descargas, preparación, colas, evaluación única en test y demos
docs/          Memoria final, tablas de resultados y guías
tests/         Suite de tests unitarios y de integración
run.py         Punto de entrada principal
```

## Decisiones clave del diseño

| Aspecto | Decisión | Motivo |
|---|---|---|
| **Partición y test único** | 6.900 train / 1.900 val / 880 test (SHA-256); test sellado tras una única evaluación. | Permite decidir variantes, búsqueda y pesos sin contaminar test y dar una cifra final honesta. |
| **Normalización rodante** | Estadísticas causales con frases anteriores y suelo mínimo del 10 % de la desviación de train. | Corrige la deriva intradiaria (−11 puntos de WER) y evita divisiones por cero en canales sin actividad. |
| **LLM como reordenador** | Qwen2.5-3B + LoRA reordenando las 100 mejores frases del trigrama. | En traducción directa pierde las probabilidades acústicas (37 % WER); reordenando baja al 21,66 %. |
| **Control de pasos en T15** | Baseline individual de T15 a 20.001 pasos junto al modelo compartido T12 + T15. | Evitó atribuir al modelo compartido una mejora que en realidad venía solo de entrenar el doble de pasos. |

## Reproducibilidad y pruebas

- Semillas centralizadas en `src/utils/seed.py`, hiperparámetros en `configs/` y dependencias fijadas en `requirements.txt`.
- Entrenamientos registrados en [W&B · tiiac-2026](https://wandb.ai/aaurre-deusto/tiiac-2026); particiones y checkpoints verificados por SHA-256.

```bash
pytest tests/ -q
python tools/tiiac_check.py .
```

## Uso de IA

Documentado en [AI_USAGE.md](AI_USAGE.md).
