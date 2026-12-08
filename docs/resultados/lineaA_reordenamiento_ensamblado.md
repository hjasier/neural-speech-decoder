# Línea A: reordenamiento de las N mejores del trigrama con un LLM

LLM `Qwen/Qwen2.5-3B` (commit `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`), adaptador `checkpoints/lineaA/llm_qwen3b/e8866dpm/mejor_val`. Pesos elegidos en val: ngrama 0.5, llm 0.75, condicionada 0.25, palabras -1.
Primera: la frase del trigrama. Ajustada: pesos elegidos y medidos en todo val (optimista). Por pliegues: 2 pliegues de sesiones, cada uno con pesos ajustados sin él. Oráculo: la mejor candidata de la lista.

| Fonemas de | Primera (%) | Ajustada (%) | Por pliegues (%) | Oráculo (%) |
|---|---:|---:|---:|---:|
| ensamblado | 25,23 [24,17; 26,32] | 22,75 [21,66; 23,86] | 23,00 [21,89; 24,12] | 11,48 [10,67; 12,32] |
| Media ± desviación | 25,23 ± — | 22,75 ± — | 23,00 ± — | 11,48 ± — |
