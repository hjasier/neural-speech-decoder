# Línea A: pares sintéticos

Corpus `openwebtext` (`train-00000-of-00080.parquet`, SHA-256 `caed9f4b7053…`). Errores ajustados con los 6900 pares de train por ajuste cruzado.

| Conteo | Valor |
|---|---:|
| documentos | 100173 |
| frases | 4348113 |
| descartada_caracteres | 2379430 |
| descartada_longitud | 810866 |
| descartada_texto_t12 | 633 |
| descartada_repetida | 43212 |
| candidatas_unicas | 1113972 |
| descartada_fonemas | 4536 |
| pares | 200000 |

| PER (%) | Valor |
|---|---:|
| Pares reales de train | 24,20 |
| Modelo de errores sobre las referencias reales de train | 22,66 |
| Pares sintéticos (primeras 5000 frases) | 23,01 |

Ejemplos:

- An FIR has been registered in the case.
  - limpio: `AE N SIL F ER SIL HH AE Z SIL B IH N SIL R EH JH IH S T ER D SIL IH N SIL DH AH SIL K EY S SIL`
  - con errores: `AE N SIL F ER SIL HH AE Z SIL B IH N SIL R EH JH IH S T ER D SIL IH N SIL DH AH SIL K EY S SIL`
- She also claimed she signed the release because Tenaris made misrepresentations to her about the company downsizing.
  - limpio: `SH IY SIL AO L S OW SIL K L EY M D SIL SH IY SIL S AY N D SIL DH AH SIL R IY L IY S SIL B IH K AO Z SIL T EH N ER IH S SIL M EY D SIL M IH S R EH P R IH Z EH N T EY SH AH N Z SIL T UW SIL HH ER SIL AH B AW T SIL DH AH SIL K AH M P AH N IY SIL D AW N S AY Z IH NG SIL`
  - con errores: `T IY SIL ER L T OW SIL K TH UW P Z SIL P IY SIL CH OY N T SIL DH EY SIL IY Z IY S N L T UH SIL D IH N AA IH JH SIL M AH T SIL M AH S R IY AW AH Z AE V AH L JH K AH N Z SIL UW SIL HH S SIL AA B AW T SIL N AH SIL AH M P AY N IY SIL N EY N T AH S AH NG SIL`
- That gives Anderson basis to withdraw his guilty plea, his attorney said.
  - limpio: `DH AE T SIL G IH V Z SIL AE N D ER S AH N SIL B EY S AH S SIL T UW SIL W IH DH D R AO SIL HH IH Z SIL G IH L T IY SIL P L IY SIL HH IH Z SIL AH T ER N IY SIL S EH D SIL`
  - con errores: `DH AH T SIL G IH V Z SIL EH N D ER T AH D SIL B EY S AH S SIL T UW SIL W IY DH D AH AO SIL T IH Z SIL G IH L T K SIL P IY SIL HH IH S SIL AH T N IY SIL S EH D SIL`
- The idea of a loom knit pair of Mary Janes sounded extremely appealing to me.
  - limpio: `DH AH SIL AY D IY AH SIL AH V SIL AH SIL L UW M SIL N IH T SIL P EH R SIL AH V SIL M EH R IY SIL JH EY N Z SIL S AW N D AH D SIL IH K S T R IY M L IY SIL AH P IY L IH NG SIL T UW SIL M IY SIL`
  - con errores: `DH AH SIL AY Z IY AH SIL AA V SIL AH SIL L UW M SIL N IH T SIL P EH R SIL AH V SIL M IY SIL D EY N Z SIL S AW N D AH D SIL K R T B IY M L IY SIL P IY L IH NG SIL K UW SIL M EY SIL`
- In Thy holy habitation, did my spirit once reside?
  - limpio: `IH N SIL DH AY SIL HH OW L IY SIL HH AE B AH T EY SH AH N SIL D IH D SIL M AY SIL S P IH R AH T SIL W AH N S SIL R IH Z AY D SIL`
  - con errores: `IH N SIL DH AY SIL HH T EY SIL HH AE P AH IH SH AH N SIL D IH D SIL M OW SIL CH D P IH W AH T SIL ER AH N SIL IH D AY D OW SIL`
