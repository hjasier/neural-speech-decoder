# Línea A: decodificador LLM con LoRA de fonemas a texto

Modelo `Qwen/Qwen2.5-3B` (commit `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`), paso elegido 12000 de 12000 por WER de val.
Train mezcla pares sintéticos de `data/lineaA/pares_sinteticos_v1` con proporción 0.5.
Haz final 4. Intervalos del 95 % por bootstrap de frases. El WER es optimista: se elige y se mide en val.

| Fonemas de | WER (%) | Intervalo (%) | Errores | Palabras |
|---|---:|---:|---:|---:|
| t12_causal_seed0 | 35,24 | 33,45–37,50 | 4185 | 11876 |
| t12_causal_seed1 | 36,86 | 35,56–38,24 | 4378 | 11876 |
| t12_causal_seed2 | 37,54 | 35,74–39,74 | 4458 | 11876 |
| t12_causal_seed3 | 37,54 | 35,75–39,70 | 4458 | 11876 |
| t12_causal_seed4 | 37,68 | 35,92–39,91 | 4475 | 11876 |

Media entre semillas: 36,97 ± 1,02 %.
Frases de val cuyo texto aparece también en train: 32.
