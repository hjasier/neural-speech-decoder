# Ajuste del trigrama en val

Generada por `scripts/tune_speech_trigram.py`; no editar a mano. Criterio: mínimo WER agregado entre semillas; primera combinación en caso de empate.
Trabajos: t12_causal_seed0, t12_causal_seed1, t12_causal_seed2, t12_causal_seed3, t12_causal_seed4; 1900 frases cada uno. El WER elegido es optimista: se
selecciona y se mide sobre las mismas frases.

| acoustic_scale | blank_penalty | beam | WER (%) | WER por semilla, mín–máx (%) | Búsqueda (s) | |
|---:|---:|---:|---:|---:|---:|---|
| 0,8 | 0,6931 | 18 | 28,20 | 27,01–28,76 | 806 | partida |
| 0,8 | 1,946 | 18 | 27,11 | 26,26–27,56 | 791 |  |
| 0,8 | 2,303 | 18 | 27,07 | 26,24–27,61 | 813 |  |
| 0,8 | 2,708 | 18 | 26,99 | 26,15–27,61 | 817 | elegida |
| 0,8 | 3,091 | 18 | 27,14 | 26,29–27,80 | 804 |  |
| 1 | 1,946 | 18 | 27,18 | 26,15–27,65 | 546 |  |
| 1 | 2,303 | 18 | 27,26 | 26,16–27,86 | 554 |  |
| 1 | 2,708 | 18 | 27,53 | 26,42–28,19 | 547 |  |
| 1 | 3,091 | 18 | 27,71 | 26,79–28,28 | 548 |  |
| 1,2 | 1,946 | 18 | 27,90 | 26,84–28,24 | 399 |  |
| 1,2 | 2,303 | 18 | 27,95 | 26,92–28,38 | 395 |  |
| 1,2 | 2,708 | 18 | 28,12 | 27,00–28,53 | 396 |  |
| 1,2 | 3,091 | 18 | 28,41 | 27,30–28,99 | 393 |  |
