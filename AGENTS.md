# Contexto del proyecto

## Qué es esto

Decodificador causal de habla intracortical en PyTorch basado en la GRU + CTC de Willett et al. (2023) sobre `competitionData` (T12), ampliado con normalización rodante, entrenamiento prolongado, ensamblado de semillas, reordenamiento de hipótesis con LLM (`Qwen2.5-3B + LoRA`) y pruebas de transferencia con T15 (Card et al., 2024). Incluye una demo web en paralelo con los cuatro sistemas finales.

## Restricciones y convenciones

- **Prueba rápida:** `python run.py --smoke` en menos de 5 minutos en CPU.
- Todo entrenamiento se registra en Weights & Biases, proyecto `tiiac-2026`.
- Las semillas se fijan solo en `src/utils/seed.py`; los hiperparámetros viven solo en `configs/`.
- Sin rutas absolutas en el proyecto. Toda función pública lleva docstring y anotaciones de tipo.
- **Normalización sin fuga:** por defecto usa solo `train`. Los modos `bloque` y `rodante` del paper son excepciones declaradas en configuración (leen señal de val/test, nunca etiquetas, y `rodante` solo usa frases anteriores).
- El `data augmentation` se aplica únicamente a `train`.
- Selección de `mejor_val.pt` por mínimo PER en validación completa. El conjunto de **test está evaluado una sola vez y sellado**: no volver a evaluarlo.
- `src/app/` no importa nada de `src/training/`; `run.py` orquesta los entrenamientos.
- `competitionData` y `sentences` se solapan: no sumarlos como muestras nuevas.
- Stage, commits, merges y push siempre manuales. Registrar el uso de IA en `AI_USAGE.md`.

## Cómo se ejecuta

Desde la raíz con `.venv` activado (en comprobaciones CPU locales, anteponer `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`):

```bash
python run.py --smoke                                 # pipeline rápido en CPU
python run.py --config configs/final/t12_causal.yaml  # entrenamiento causal T12
python scripts/run_queue.py --config configs/final/cola_replica.yaml  # cola GPU
python scripts/demo_final.py                          # demo final (4 sistemas, puerto 8767)
pytest tests/ -q                                      # suite de tests
python tools/tiiac_check.py .                         # comprobador de reproducibilidad
```

## Lo que NO hay que tocar

- Particiones e inventarios congelados: `docs/datasets/speech_2023/particion_t12_v1.json`, `particion_t12_v2.json` y `docs/datasets/speech_2024_t15/particion_t15_autores.json`.
- Datos originales, checkpoints, evaluación sellada de test (`runs/final/test`) y credenciales (`.env`).

## Estado del proyecto

- **Partición final T12 (v2):** 24 sesiones, 6.900 train, 1.900 val y 880 test.
- **Evaluación única en test (cerrada):** réplica causal `26,93 %` → 20k + búsqueda ajustada `25,48 %` → ensamblado de 5 semillas `23,61 %` → ensamblado + reordenamiento con Qwen2.5-3B `21,66 %` de WER (`docs/resultados/t12_final_test.*`).
- **Otras líneas cerradas en validación:** traducción directa de fonemas con T5 y Qwen (`docs/resultados/lineaA_*`), modelo compartido T12 + T15 con control individual de 20k pasos y curva de calibración en T15.
- **Demo final:** operativa en la RTX 4090 (`scripts/demo_final.py`, `configs/final/demo.yaml`) mostrando los cuatro sistemas en paralelo por bloques de 80 ms.
