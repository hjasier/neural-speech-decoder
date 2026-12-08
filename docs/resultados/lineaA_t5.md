# Línea A: decodificador T5 de fonemas a texto

Modelo `google/flan-t5-base` (commit `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`), paso elegido 3750 de 4000 por WER de val.
Haz final 4. Intervalos del 95 % por bootstrap de frases. El WER es optimista: se elige y se mide en val.

| Fonemas de | WER (%) | Intervalo (%) | Errores | Palabras |
|---|---:|---:|---:|---:|
| t12_causal_seed0 | 42,24 | 40,43–44,49 | 5016 | 11876 |
| t12_causal_seed1 | 43,48 | 41,64–45,72 | 5164 | 11876 |
| t12_causal_seed2 | 43,56 | 41,71–45,90 | 5173 | 11876 |
| t12_causal_seed3 | 43,09 | 41,30–45,26 | 5117 | 11876 |
| t12_causal_seed4 | 42,28 | 40,95–43,64 | 5021 | 11876 |

Media entre semillas: 42,93 ± 0,64 %.
Frases de val cuyo texto aparece también en train: 32.
