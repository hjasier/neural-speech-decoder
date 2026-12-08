# Línea A: N mejores frases del trigrama en val

N = 100 con la búsqueda de partida. Primera: la que devuelve el trigrama. Oráculo: la candidata de menos errores, el mínimo alcanzable reordenando.

| Semilla | WER primera (%) | WER oráculo (%) | Candidatas por frase | Primera = máx. acústica + trigrama |
|---|---:|---:|---:|---:|
| t12_causal_seed0 | 27,01 [25,89; 28,16] | 12,62 [11,79; 13,49] | 70.8 | 77,53 % |
| t12_causal_seed1 | 28,76 [27,62; 29,91] | 13,57 [12,69; 14,47] | 74.3 | 77,42 % |
| t12_causal_seed2 | 28,50 [27,35; 29,71] | 13,44 [12,57; 14,34] | 74.2 | 77,26 % |
| t12_causal_seed3 | 28,35 [27,20; 29,52] | 13,46 [12,59; 14,38] | 74.5 | 77,58 % |
| t12_causal_seed4 | 28,38 [27,26; 29,55] | 13,48 [12,63; 14,38] | 74.5 | 76,26 % |
