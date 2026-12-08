# Evaluación de test de T12

Generada por `scripts/evaluate_test.py`; no editar a mano. Evaluación única de los sistemas
fijados en val, 880 frases de test. Con varias semillas, media ± desviación;
con un modelo, intervalo del 95 % por bootstrap de frases. PER del decodificado voraz CTC:
el reordenamiento con el LLM cambia las palabras, no los fonemas.

| Sistema | Modelo | Búsqueda | Ensamblado | LLM | PER (%) | WER (%) |
|---|---|---|---|---|---:|---:|
| replica | replica | partida | no | no | 24,30 ± 0,57 | 26,93 ± 0,74 |
| pasos_20k | pasos_20k | ajustada | no | no | 22,82 ± 0,34 | 25,48 ± 0,47 |
| ensamblado | pasos_20k | ajustada | sí | no | 22,31 [21,40, 23,23] | 23,61 [22,09, 25,15] |
| ensamblado_llm | pasos_20k | ajustada | sí | sí | 22,31 [21,40, 23,23] | 21,66 [20,13, 23,22] |

## Por semilla

| Sistema | Semilla | PER (%) | WER (%) |
|---|---|---:|---:|
| replica | t12_causal_seed0 | 23,47 [22,51, 24,42] | 25,86 [24,18, 27,57] |
| replica | t12_causal_seed1 | 24,02 [23,07, 24,99] | 26,66 [25,02, 28,33] |
| replica | t12_causal_seed2 | 24,38 [23,45, 25,29] | 26,97 [25,33, 28,60] |
| replica | t12_causal_seed3 | 24,79 [23,84, 25,72] | 27,85 [26,17, 29,56] |
| replica | t12_causal_seed4 | 24,83 [23,88, 25,76] | 27,28 [25,63, 28,93] |
| pasos_20k | t12_causal_20k_seed0 | 22,35 [21,42, 23,28] | 25,28 [23,68, 26,90] |
| pasos_20k | t12_causal_20k_seed1 | 22,66 [21,67, 23,64] | 24,86 [23,24, 26,53] |
| pasos_20k | t12_causal_20k_seed2 | 22,80 [21,86, 23,73] | 25,45 [23,81, 27,09] |
| pasos_20k | t12_causal_20k_seed3 | 23,20 [22,26, 24,15] | 25,66 [24,09, 27,29] |
| pasos_20k | t12_causal_20k_seed4 | 23,09 [22,11, 24,07] | 26,14 [24,49, 27,80] |

## Diferencias pareadas

Sistema menos referencia, en puntos; negativo favorece al sistema. Intervalo del 95 % por
bootstrap pareado de frases; entre paréntesis, fracción de remuestreos con diferencia negativa.

| Sistema | Frente a | PER | WER |
|---|---|---:|---:|
| pasos_20k | replica | −1,48 [−1,72, −1,24] (1,000) | −1,45 [−2,04, −0,88] (1,000) |
| ensamblado | pasos_20k | −0,51 [−0,80, −0,22] (1,000) | −1,87 [−2,56, −1,20] (1,000) |
| ensamblado_llm | ensamblado | +0,00 [+0,00, +0,00] (0,000) | −1,95 [−2,71, −1,19] (1,000) |
| ensamblado_llm | replica | −1,99 [−2,34, −1,62] (1,000) | −5,26 [−6,16, −4,38] (1,000) |
