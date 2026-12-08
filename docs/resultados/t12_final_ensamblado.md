# Ensamblado de semillas en val

Generada por `scripts/evaluate_ensemble.py`; no editar a mano. Media de las log-probabilidades
de t12_causal_20k_seed0, t12_causal_20k_seed1, t12_causal_20k_seed2, t12_causal_20k_seed3, t12_causal_20k_seed4; 1900 frases. Entre corchetes, intervalo del 95 % por bootstrap de frases. PER del decodificado voraz CTC.

| Modelo | PER (%) | WER partida (%) | WER ajustada (%) |
|---|---:|---:|---:|
| t12_causal_20k_seed0 | 22,87 [22,22, 23,51] | 26,40 [25,26, 27,51] | 25,87 [24,77, 26,96] |
| t12_causal_20k_seed1 | 23,64 [22,99, 24,28] | 26,87 [25,73, 27,97] | 26,60 [25,46, 27,73] |
| t12_causal_20k_seed2 | 23,65 [23,00, 24,28] | 27,23 [26,09, 28,37] | 26,37 [25,23, 27,53] |
| t12_causal_20k_seed3 | 23,59 [22,94, 24,24] | 27,02 [25,90, 28,11] | 26,33 [25,23, 27,44] |
| t12_causal_20k_seed4 | 23,43 [22,79, 24,05] | 27,42 [26,28, 28,55] | 26,84 [25,70, 27,96] |
| Media de semillas | 23,44 ± 0,33 | 26,99 ± 0,39 | 26,40 ± 0,36 |
| **Ensamblado** | 23,12 [22,48, 23,75] | 28,19 [27,04, 29,31] | 25,23 [24,16, 26,30] |
| Ensamblado − media | -0,32 | 1,20 | -1,18 |
