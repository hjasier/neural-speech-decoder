# Ensamblado frente a sus semillas, diferencia pareada en val

Generada por `scripts/compare_ensemble_paired.py`; no editar a mano. Ensamblado menos el
modelo de la fila, en puntos; negativo favorece al ensamblado. 1900 frases.
Entre corchetes, intervalo del 95 % por bootstrap pareado de
frases; entre paréntesis, fracción de remuestreos con diferencia negativa.

| Frente a | PER | WER partida | WER ajustada |
|---|---:|---:|---:|
| media de semillas | −0,32 [−0,52, −0,12] (0,999) | +1,20 [+0,70, +1,70] (0,000) | −1,18 [−1,63, −0,72] (1,000) |
| t12_causal_20k_seed0 | +0,25 [−0,05, +0,56] (0,052) | +1,79 [+1,12, +2,47] (0,000) | −0,64 [−1,31, +0,03] (0,968) |
| t12_causal_20k_seed1 | −0,52 [−0,83, −0,22] (0,999) | +1,32 [+0,65, +1,99] (0,000) | −1,37 [−2,03, −0,73] (1,000) |
| t12_causal_20k_seed2 | −0,53 [−0,81, −0,24] (1,000) | +0,96 [+0,31, +1,62] (0,002) | −1,15 [−1,77, −0,51] (1,000) |
| t12_causal_20k_seed3 | −0,47 [−0,78, −0,17] (0,999) | +1,17 [+0,51, +1,83] (0,000) | −1,10 [−1,72, −0,46] (1,000) |
| t12_causal_20k_seed4 | −0,31 [−0,59, −0,02] (0,983) | +0,77 [+0,08, +1,45] (0,013) | −1,62 [−2,23, −1,01] (1,000) |
