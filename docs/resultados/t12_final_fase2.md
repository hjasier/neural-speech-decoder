# Tabla de referencia T12, partición t12_bloques_v2

Split: val. Generada por `scripts/build_reference_table.py`; no editar a mano.
PER de val: evaluación completa del entrenamiento. WER y PER por bloques: evaluación
causal con el trigrama. Media ± desviación muestral entre semillas (mínimo–máximo).

| Variante | Modelo | Normalización | Semillas | PER val (%) | WER (%) | Semillas con WER |
|---|---|---|---:|---:|---:|---:|
| t12_causal_mascara | 512/14 causal | rodante | 5 | 25,73 ± 0,23 (25,47–26,03) | 29,93 ± 0,54 (29,50–30,84) | 5 |
| t12_causal_layernorm | 512/14 causal | rodante | 5 | 25,99 ± 0,45 (25,56–26,57) | 28,89 ± 0,92 (27,81–30,19) | 5 |
| t12_causal_20k | 512/14 causal | rodante | 5 | 23,44 ± 0,33 (22,86–23,65) | 26,99 ± 0,39 (26,40–27,42) | 5 |

Por trabajo. Intervalos al 95 %, bootstrap sobre frases.

| Trabajo | Run | Paso | PER val (%) | WER (%) | WER vocalizada (%) | WER silenciosa (%) | PER por bloques (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| t12_causal_mascara_seed0 | 018azkme | 9701 | 25,47 | 29,50 [28,35; 30,65] | 29,50 [28,20; 30,78] | 29,49 [27,06; 32,01] | 25,47 [24,84; 26,09] |
| t12_causal_mascara_seed1 | my7cxyd9 | 9951 | 26,03 | 30,84 [29,67; 32,01] | 30,94 [29,61; 32,25] | 30,47 [28,01; 32,96] | 26,03 [25,40; 26,65] |
| t12_causal_mascara_seed2 | z40rpcsq | 9801 | 25,90 | 29,98 [28,82; 31,17] | 29,96 [28,62; 31,28] | 30,04 [27,51; 32,69] | 25,90 [25,27; 26,52] |
| t12_causal_mascara_seed3 | awrity3u | 9801 | 25,65 | 29,75 [28,58; 30,91] | 29,76 [28,43; 31,04] | 29,70 [27,18; 32,31] | 25,65 [25,02; 26,26] |
| t12_causal_mascara_seed4 | uhkqn0uf | 9851 | 25,61 | 29,60 [28,43; 30,76] | 29,87 [28,54; 31,18] | 28,50 [25,96; 31,09] | 25,61 [24,99; 26,20] |
| t12_causal_layernorm_seed0 | ojkzcn7m | 9401 | 25,75 | 28,86 [27,69; 30,02] | 28,86 [27,53; 30,16] | 28,85 [26,31; 31,45] | 25,75 [25,11; 26,37] |
| t12_causal_layernorm_seed1 | ngl532kt | 9751 | 26,57 | 30,19 [29,02; 31,36] | 30,34 [29,00; 31,66] | 29,57 [27,06; 32,10] | 26,57 [25,92; 27,20] |
| t12_causal_layernorm_seed2 | jsjw57n2 | 9901 | 26,37 | 29,32 [28,19; 30,45] | 29,60 [28,28; 30,91] | 28,16 [25,81; 30,61] | 26,37 [25,74; 26,99] |
| t12_causal_layernorm_seed3 | iyewyctv | 9951 | 25,56 | 27,81 [26,65; 28,96] | 27,80 [26,51; 29,07] | 27,86 [25,45; 30,32] | 25,56 [24,92; 26,17] |
| t12_causal_layernorm_seed4 | mjccfntj | 9751 | 25,68 | 28,28 [27,14; 29,42] | 28,28 [27,00; 29,56] | 28,29 [25,83; 30,77] | 25,68 [25,05; 26,28] |
| t12_causal_20k_seed0 | qxext9th | 19251 | 22,86 | 26,40 [25,29; 27,52] | 26,34 [25,06; 27,62] | 26,62 [24,21; 29,09] | 22,87 [22,21; 23,51] |
| t12_causal_20k_seed1 | bn2e7fpn | 19851 | 23,64 | 26,87 [25,77; 27,97] | 26,77 [25,49; 28,04] | 27,26 [24,94; 29,73] | 23,64 [22,99; 24,28] |
| t12_causal_20k_seed2 | lsjuhfl2 | 20001 | 23,65 | 27,23 [26,09; 28,37] | 27,41 [26,11; 28,70] | 26,50 [24,04; 29,03] | 23,65 [22,98; 24,29] |
| t12_causal_20k_seed3 | und4h7d0 | 19451 | 23,60 | 27,02 [25,90; 28,15] | 27,10 [25,84; 28,37] | 26,71 [24,36; 29,21] | 23,59 [22,93; 24,24] |
| t12_causal_20k_seed4 | ig6ap6dq | 18951 | 23,43 | 27,42 [26,26; 28,55] | 27,42 [26,12; 28,70] | 27,39 [25,00; 29,85] | 23,43 [22,79; 24,06] |
