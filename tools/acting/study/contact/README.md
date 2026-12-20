# La última nota · 14 segundos con Luz

[Ver el video con sonido](jazz.mp4) · [Repetir desde texto](../../CINE.md#reservar-la-sonrisa-para-la-última-nota) · [Primer plano](close.mp4)

El encargo es que Luz escuche algo a su derecha, dude al girar hacia la izquierda y sonría sólo al volver al frente. En la [primera película](../gesture/jazz.mp4) el retrato ya sonreía desde el inicio. La ropa, el pelo y la cara se mantenían, pero la actuación no respondía al guion.

| Duda en el control, 4.90 s | Duda con Matiz, 4.90 s |
|---|---|
| ![Sonrisa antes de tiempo](control.png) | ![Labios juntos en el giro](doubt.png) |

![A los 11.90 s, la sonrisa original vuelve al mirar al frente](smile.png)

## Cómo funciona

Una postura adicional de la misma intérprete se genera una vez en el espacio latente, con 16 evaluaciones de U-Net y la máscara de [aperture.nex](../../aperture.nex). Se exige que el estado exterior permanezca idéntico. El reloj de [release_lips.nex](../../release_lips.nex) dirige el contacto labial y una contracción lateral durante la duda larga. Se registran pliegues y comisuras de ambas posturas. La boca se articula en los rasgos neuronales antes del último tramo de TAESD. Se revela la banda dental del estado original conforme se separan los labios.

Se usaron los modelos locales verificados de NEX y una intérprete adulta ficticia generada a partir de texto. La técnica recoge los principios de anclaje local de [RePaint](https://arxiv.org/abs/2201.09865) y [Blended Diffusion](https://arxiv.org/abs/2111.14818). [LivePortrait](https://arxiv.org/abs/2407.03168) es otro antecedente de control localizado de expresiones. No se incorporaron pesos ni videos guía de estos trabajos.

## Qué se midió en Apple M4

- [Comparación del plano cuadrado](comparison.json). 280 pares de PNG y 280 pares de cuadros decodificados de H.264. Ni un píxel cambió fuera de la ventana de boca predefinida en los PNG. La apertura visible durante alerta y duda quedó por debajo del 25 % del control en todas las muestras de las ventanas fijadas. En 238–252 la sonrisa coincide píxel a píxel en PNG. La detección usa color y geometría específicos de este caso. No demuestra reconocimiento de emociones.
- [Plano de 896 × 504](wide.json). 20 fps, 672000 muestras por canal, 658 paquetes AAC con sus tiempos. Se conservaron los cuatro WAV y los 280 mapas de giro.
- [Coste de las órdenes](tokens.json). Con proyecto y postura disponibles, `./actua p g -a -m m` son 10 tokens frente a 56 escribiendo las dos órdenes equivalentes. Incluido el comando de generar la postura son 19 frente a 65. Sólo se cuentan entradas de NEX con o200k_base. Crear el proyecto, revisar archivos y usar un modelo de chat tienen costes aparte.
- [Guardas de recuperación](guards.json) y [medición de la sombra](edge.json). En una primera versión aparecía una segunda línea sobre la comisura izquierda de pantalla. El límite de la zona de transición ahora sigue su elevación. El [ensayo de regresión](../../../../tests/acting_contact_edge.py) usa las coordenadas de esta composición.

El criterio es específico de una sonrisa amplia y visible. La postura puede variar el color del labio o fallar, los párpados pierden textura y el fondo del piano queda demasiado uniforme. No hay sincronización fonética. No se midió paridad con servicios comerciales. El código y los videos se ofrecen para experimentar en esta beta.

[Huellas SHA-256](SHA256SUMS) · [Verificador del movimiento y del audio](../../../../tests/acting_contact_movie.py)
