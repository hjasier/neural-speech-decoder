# Línea A: reordenamiento de las N mejores del trigrama con un LLM

LLM `Qwen/Qwen2.5-3B` (commit `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`), adaptador `checkpoints/lineaA/llm_qwen3b/e8866dpm/mejor_val`. Pesos elegidos en val: ngrama 0.75, llm 0.5, condicionada 0.5, palabras -1.
Primera: la frase del trigrama. Ajustada: pesos elegidos y medidos en todo val (optimista). Por pliegues: 2 pliegues de sesiones, cada uno con pesos ajustados sin él. Oráculo: la mejor candidata de la lista.

| Fonemas de | Primera (%) | Ajustada (%) | Por pliegues (%) | Oráculo (%) |
|---|---:|---:|---:|---:|
| t12_causal_seed0 | 27,01 [25,89; 28,16] | 23,96 [22,83; 25,10] | 23,96 [22,83; 25,10] | 12,62 [11,79; 13,49] |
| t12_causal_seed1 | 28,76 [27,62; 29,91] | 25,37 [24,22; 26,56] | 25,37 [24,22; 26,56] | 13,57 [12,69; 14,47] |
| t12_causal_seed2 | 28,50 [27,35; 29,71] | 25,17 [24,04; 26,32] | 25,17 [24,04; 26,32] | 13,44 [12,57; 14,34] |
| t12_causal_seed3 | 28,35 [27,20; 29,52] | 25,29 [24,19; 26,46] | 25,29 [24,19; 26,46] | 13,46 [12,59; 14,38] |
| t12_causal_seed4 | 28,38 [27,26; 29,55] | 25,17 [24,07; 26,28] | 25,17 [24,07; 26,28] | 13,48 [12,63; 14,38] |
| Media ± desviación | 28,20 ± 0,69 | 24,99 ± 0,59 | 24,99 ± 0,59 | 13,31 ± 0,39 |
