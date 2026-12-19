# Ensayo local de estabilidad

Se conservaron los cuadros de [la misma toma y semilla](../parallax-study/README.md)
y las ediciones de párpados. Los datos corresponden al filtro de e3b39b6.
La [primera variante](iris-v1.json) de ffbf6b0 perdió una detección en
Iris, de 127 a 126. La segunda protege oclusiones centrales y recuperó
127. Se fijaron parámetros antes de procesar Sienna.

| Toma | Segunda diferencia de color en la capa limpia | Gradiente conservado | Segunda diferencia en regiones visibles del MP4 |
| --- | ---: | ---: | ---: |
| [Iris](iris.json) | 2.174 → 1.799 | 98.85 % | [5.817 → 5.532](iris-video.json) |
| [Sienna](sienna.json) | 1.882 → 0.997 | 97.28 % | [2.386 → 1.741](sienna-video.json) |

Sienna conservó 97 de 97 detecciones en los PNG compuestos
antes y después del filtro. En la capa limpia la desviación
media de los puntos faciales pasó de 1.397 a 1.399 px. Esta ligera regresión
limita las conclusiones. El resultado mide variación temporal en los parches
de la cara. No acredita identidad entre escenas ni equivalencia con otros
generadores. [Cómo repetirlo](../STEADY.md).
