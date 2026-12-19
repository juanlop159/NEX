# Una actuación, tres retratos

[Cómo ejecutarlo](../ATTENTION.md) · [Secuencia de NEX](../attention.nex) · [Diez canales reutilizables](actuacion.json) · [Criterios previos](Criterios.md)

| Toma de 16 s | Comparación de 3 s | Acercamiento al párpado inferior y pómulo |
| --- | --- | --- |
| [Iris](iris.mp4) | [Control y gesto](iris-pair.mp4) | [Ojos de Iris](iris-detail.mp4) |
| [Sienna](sienna.mp4) | [Control y gesto](sienna-pair.mp4) | [Ojos de Sienna](sienna-detail.mp4) |
| [Cedar](cedar.mp4) | [Control y gesto](cedar-pair.mp4) | [Ojos de Cedar](cedar-detail.mp4) |

Mira primero los controles sin leer las cifras. A la izquierda solo
se mueven las comisuras. A la derecha también intervienen párpados,
cejas y pómulos. Cámara fija, sin flores ni parpadeos. La misma boca
sirve de referencia. Las tres tomas largas usan idénticos controles
temporales con cuatro parpadeos y un giro pequeño de cabeza.

| Control fijo | Reducción de apertura izquierda / derecha | Ascenso de pómulo izquierdo / derecho |
| --- | ---: | ---: |
| [Iris](iris/fixed.json) | 11.01 % / 10.48 % | 6.89 / 7.57 px |
| [Sienna](sienna/fixed.json) | 11.77 % / 8.63 % | 2.64 / 3.95 px |
| [Cedar](cedar/fixed.json) | 17.72 % / 14.14 % | 3.98 / 4.16 px |

Los lados corresponden a la pantalla. Vision estima la apertura a partir
de los puntos del contorno en los cuadros 22 a 29 de una meseta. Son
muestras de la misma pose. El movimiento del pómulo se mide por búsqueda
de textura en los PNG originales del cuadro 24. La luminancia de la zona
central de la boca es idéntica entre las variantes. La [primera versión](sienna/first.json)
abrió un ojo de Sienna un 0.54 %. La segunda escala el recorrido según
la apertura de cada ojo. Se conserva el error. No es una prueba clínica
ni una evaluación de preferencia.

## Continuidad y costo

- Tres actores, 321 cuadros por toma, 20 fps, 512 × 512. Hay 320 PNG distintos por toma y al final se regresa al primer cuadro. Se reprodujeron 15 muestras aisladas de cada actor con hashes idénticos. Vision encontró los rasgos en 963 de 963 cuadros de las tres tomas principales.
- En el M4, con el actor y su pose cerrada disponibles, el tiempo para decodificar y guardar cada AVI fue de 38.79, 39.10 y 47.36 s. Cada pose parte de los mismos rasgos neuronales. La mediana de correlación de textura en un parche nasal seguido cada cuatro cuadros fue 0.9971, 0.9947 y 0.9963. Este dato local no demuestra identidad entre escenas.
- [Sienna con el primer giro al otro lado](derecha.mp4) se generó desde texto y ruido con un único comando. Se necesitaron 18 pasos para el actor, 18 para la pose cerrada y cero pasos U-Net adicionales por cuadro. Las etapas tardaron 30.69, 25.61 y 33.46 s. Los 190 cuadros con controles idénticos coincidieron byte por byte. Se modificaron los otros 131. [Comparación por cuadro](paired.json).
- [Iris en Docker Linux ARM64](linux.mp4) recuperó el actor de la generación Linux anterior de #182. Generar los párpados tardó 115.69 s y la secuencia 159.98 s. El pico del contenedor para cada etapa fue 3 018 412 032 y 837 160 960 bytes respectivamente. La diferencia media entre los 321 PNG de Linux y Metal fue 0.251 niveles por canal sobre 255. Las ejecuciones no fueron idénticas. El observador se ejecutó después en la Mac.
- Se conservan los [registros de Linux](linux-long.log), [Metal](long.log), [generación directa](direct.log), [arranque real en Ubuntu](ubuntu-50379300148/probe.json) y [preflight local](preflight/full.json). El trabajo alojado 50379300148 en f1c0174 falló antes de hacer inferencia. El diagnóstico no contiene el nombre del módulo. Una reproducción independiente señaló a packaging. Las ejecuciones posteriores ya lo fijan. La nueva rama comprueba importaciones antes de descargar modelos y conserva el nombre si vuelve a fallar.

## Lo que sigue fallando

El [primer rostro](rejected/cedar.png) salió cortado y [la corrección
de texto](rejected/cedar-centered.png) dejó los ojos demasiado arriba.
Las semillas [1457](rejected/cast-1457.png) y [915](rejected/cast-915.png)
no cumplieron el ancho mínimo de los ojos. Se aceptó 1204 con la misma
indicación centrada, todavía con un encuadre descentrado y una franja
oscura. También se rechazaron los primeros párpados de
[Sienna](rejected/sienna-lids.png) y [Cedar](rejected/cedar-rest.png).

La mirada y los reflejos de los ojos aún pueden verse rígidos, el ceño
de Cedar persiste al sonreír y el pelo tiene poca dinámica. Esta prueba
usa tres sujetos adultos ficticios con calibración individual. Faltan
encargos independientes, perfiles, otras escenas e inferencia alojada
en Ubuntu. Los [tests](../../../tests/neural_attention_evidence.py)
verifican observaciones y archivos guardados. No sustituyen ese examen.
