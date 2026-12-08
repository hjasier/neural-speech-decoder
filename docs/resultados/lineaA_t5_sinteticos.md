# Línea A: decodificador T5 de fonemas a texto

Modelo `google/flan-t5-base` (commit `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`), paso elegido 11000 de 16000 por WER de val.
Train mezcla pares sintéticos de `data/lineaA/pares_sinteticos_v1` con proporción 0.5.
Haz final 4. Intervalos del 95 % por bootstrap de frases. El WER es optimista: se elige y se mide en val.

| Fonemas de | WER (%) | Intervalo (%) | Errores | Palabras |
|---|---:|---:|---:|---:|
| t12_causal_seed0 | 34,03 | 32,78–35,32 | 4041 | 11876 |
| t12_causal_seed1 | 35,79 | 34,54–37,09 | 4251 | 11876 |
| t12_causal_seed2 | 36,11 | 34,88–37,40 | 4289 | 11876 |
| t12_causal_seed3 | 36,94 | 35,50–38,45 | 4387 | 11876 |
| t12_causal_seed4 | 35,74 | 34,50–36,98 | 4245 | 11876 |

Media entre semillas: 35,72 ± 1,06 %.
Frases de val cuyo texto aparece también en train: 32.
