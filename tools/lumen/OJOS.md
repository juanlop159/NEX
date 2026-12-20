# Revisar los ojos de una toma nocturna

La [prueba de película lagrimal](PELICULA.md) separa las sombras del foco móvil y de la ventana. Incluye una orden para encontrar los fragmentos que conviene revisar.

Para probar la refracción del iris y los reflejos de las luces durante el giro, consulta la [beta de luces acotadas y recortes con audio](EMISOR.md). La ruta habitual sigue usando el pase de ojos sin esa opción.

La [beta de relieve y montaje por planos](RELIEVE.md) permite ensayar la continuidad de piel durante el giro, aislar la compresión del contraplano y revisar los retrocesos desde una terminal.

Beta [#200](https://github.com/juanlop159/NEX/pull/200). Para asistentes con terminal, desde la raíz del repositorio. Admite una [toma nocturna de Lumen](TOMA.md) de 280 cuadros a 20 fps y la geometría de su reparto. Elige una carpeta nueva fuera de la toma y del reparto.

## Editar sin volver a generar

Conserva el original. Usa el mismo entorno de [Toma](TOMA.md), incluido FFmpeg con ffprobe. El retoque funciona sin pesos. En macOS ARM64 o Linux x86-64 compila con `sh build.sh --scene`. En Linux ARM64, el ensayo de generación usó `mkdir -p bin` y `CGO_ENABLED=0 go build -tags=nexscene -trimpath -o bin/nex-linux-arm64 ./cmd/nex`.

```sh
./ojos set -o revision
```

Se asume una caché llamada `reparto`. Usa `--cache ruta` para indicar otra. La respuesta breve es `{"files":9,"unet":0}`. En `revision/kit` están cuatro fotos, una película, cuatro WAV y un manifiesto. Los 280 PNG, el AVI, las huellas individuales y los tiempos quedan en `revision/turn`. Las dos últimas opciones siguientes son alternativas para otro directorio nuevo.

```sh
./ojos set -o gesto --lids-only
./ojos set -o archivo --master
```

- `--lids-only` modifica únicamente los nueve cierres o reaperturas parciales del primer personaje de esta prueba. Los PNG con ojos abiertos se conservan byte a byte. El video se vuelve a codificar.
- `--master` añade un MKV FFV1. Para acompañar el H.264 con audio FLAC sin volver a codificar la imagen, ejecuta `python3 tools/lumen/print_audio.py revision/kit` y verifica con la misma orden más `--verify`.
- `--video` parte del MP4 de la carpeta de entrega cuando faltan los PNG. Requiere el manifiesto previo, los controles de la escena, la geometría y las pistas WAV verificables. No admite un MP4 aislado ni `--master`. Las huellas de los PNG decodificados y las del rodaje se registran por separado.
- Para una salida de `./noche` fuera de Toma, usa `./ojos turno --control control --cache reparto -o revision2`.

## Interrumpir y reanudar

```sh
./ojos set -o prueba --pause 43
cp prueba/turn/progress.json pausa.json
./ojos set -o prueba --resume
python3 tests/lumen_eyes.py bin/nex-linux-amd64 --job prueba set/scene/control set/turn --checkpoint pausa.json
```

Ajusta el binario al equipo. El último comando comprueba el corte concreto 43 + 237 y verifica el audio, los PNG, las fotos y los archivos. Cambiar el modo, los programas o el material entre ambos pasos invalida la recuperación. La prueba sin `--job` ejercita la proyección y los rechazos con una muestra del repositorio. Los mensajes de aserción de NEX corresponden a controles negativos deliberados. Revisa siempre el código de salida.

## Decidir con poco texto

```sh
python3 tests/lumen_eyes_review.py bin/nex-darwin-arm64 --gate
```

Sin argumentos de medición, reproduce las [12 series guardadas](measurements/eyes) de esta beta mediante el intérprete y el compilador de NEX y las coteja con NumPy. No observa archivos nuevos automáticamente. La respuesta compacta nombra solo los aumentos de distancia. F y T significan pose menor de 15 grados y giro de al menos 15 grados en valor absoluto. L y R corresponden a las etiquetas del observador. El criterio se evalúa antes de redondear las medias. Con `--gate`, un aumento da salida 3. **Esta muestra da 3**. Una salida 0 indicaría que las medias cotejadas no crecieron. Los errores de entrada o verificación son fallos independientes. Añade `--details` para ver medias y el cuadro con el mayor retroceso por grupo.

En la [medición del intercambio](measurements/eyes-tokens.json), ambos modos detectaron los mismos nueve aumentos en 48 comparaciones. Con tiktoken 0.12.0 y `o200k_base` ya disponible, `python3 tests/lumen_eyes_tokens.py bin/nex-darwin-arm64` reprodujo 2 235 tokens con el detalle y 119 con las alertas. Se contabilizaron la orden, la respuesta y los diagnósticos sin sus saltos finales. El segundo formato omite datos que no se necesitan para decidir si hay regresiones. La cifra excluye diálogo, razonamiento, procesamiento visual y generación.

Para medir otra revisión, genera las observaciones con [Vision](../orbit/observe.swift) sobre los 280 PNG en orden y sobre los 280 fotogramas decodificados con [creator_rgb.decode](../../tests/creator_rgb.py). Guarda las salidas como `obs.jsonl` y `decoded.jsonl` en cada directorio `turn`. En modo portátil se reutiliza la observación decodificada de entrada. Si está en otro lugar, pasa `--decoded archivo`. El comando exige observaciones emparejadas para cada ojo abierto. Verifica la procedencia de los registros por separado.

```sh
python3 tests/lumen_eyes_review.py bin/nex-darwin-arm64 --measure ensayo revision set/scene/control set/turn reparto --records medidas
python3 tests/lumen_eyes_review.py bin/nex-darwin-arm64 --records medidas --gate
```

## Qué se probó

[El rodaje completo en Ubuntu ARM64](https://github.com/juanlop159/NEX/actions/runs/50559910687/job/156007862796) usó el motor de #199 para generar a Nai y Eli con 147 pasos de difusión. [El retoque en Ubuntu x86-64](https://github.com/juanlop159/NEX/actions/runs/50566790885/job/156029403816) usó `e11d96e` con la misma película y sin inferencia adicional. Las órdenes de pausa y reanudación tardaron 13,23 y 29,57 s. El máximo RSS observado fue 155 552 KiB. En M4 coincidieron las 280 huellas de PNG, los 658 paquetes AAC con sus tiempos, los WAV y el PCM de la copia FLAC. El flujo H.264 cambió. La descarga del archivo histórico en Actions funciona mientras se conserve. La prueba geométrica y las mediciones incluidas en Git siguen disponibles independientemente del archivo.

En el M4 se observaron 132 cuadros abiertos por toma, 68 de frente y 64 en giro. Las distancias de Vision se proyectan al material neutro de 512 px. Un valor menor indica mayor cercanía al objetivo. En la fila portátil, la entrada PNG procede del H.264 decodificado. Cada par compara la entrada con la revisión del mismo medio.

| Toma | PNG, px | MP4, px |
|---|---:|---:|
| Nai | 2,824 → 2,624 | 2,855 → 2,599 |
| Nai, archivo ARM64 | 2,964 → 2,631 | 2,964 → 2,596 |
| Ciro | 4,442 → 4,053 | 4,347 → 3,922 |
| Luz | 2,492 → 2,331 | 2,512 → 2,385 |
| Inés | 4,134 → 4,017 | 4,097 → 3,924 |
| Vera | 3,980 → 3,953 | 3,893 → 3,905 |

La métrica depende del observador y del códec. En Vera, incluso con los 132 PNG abiertos intactos bajo `--lids-only`, el ojo izquierdo en giro pasó de 3,731 a 3,850 px tras codificar. Los aumentos pequeños se conservan sin atribuirles significado perceptual. La métrica no certifica la identidad ni la anatomía. El segundo personaje de estas escenas conserva 133 cuadros y el cierre completo conserva seis. Esta versión puede dejar una franja clara junto al iris o una abertura residual en sombra.

## ¿Se conserva la textura durante el giro?

Ejecuta `python3 tests/lumen_cheeks.py bin/nex-darwin-arm64` para repetir el recuento con [los márgenes guardados](measurements/cheeks.json). Para obtenerlos se compararon cuatro regiones de mejillas con seis retratos sintéticos mediante [correlación de textura](../neural/nocturne_review.py). A la puntuación del personaje se resta la mejor entre los otros cinco, en unidades de una diezmillonésima. El [programa NEX](cheeks.nex) recibe cuadro, plano, giro y ambos márgenes. Separa los planos y corta cada racha si falta un cuadro. Emite cinco enteros para la entrada y otros cinco para la revisión. Son los aciertos de 147 cuadros, los aciertos de 74 en giro, la racha más larga sin ventaja, su primer cuadro y los empates.

En el MP4 de Ciro, los aciertos en giro pasaron de 69 a 74. En Luz bajaron de 37 a 24. La racha más larga de Nai pasó de 26 a 43 cuadros desde el 146. Al repetir con las coordenadas originales del detector en ambos lados, las seis tomas PNG conservaron sus recuentos. En los MP4 de Luz pasaron de 37 a 31 con las coordenadas fijas. El detector puede desplazar la región medida. El códec también cambia su textura. Son diagnósticos de la imagen y de la medición.

[El programa de párpados](lid.nex) selecciona referencias dentro del mismo plano y [el de iris](globe.nex) calcula la proyección según la dirección de la mirada. El anfitrión [aplica la geometría y el sombreado](eyelid.py) a los materiales ya iluminados. El trabajo toma como referencias el seguimiento temporal de [Disney Research](https://studios.disneyresearch.com/2015/07/27/detailed-spatio-temporal-reconstruction-of-eyelids/) y la separación entre ojo y piel de [EyeNeRF](https://ligethz.github.io/eyenerf_website/). Esta implementación usa aproximaciones geométricas propias y conserva el encuadre y el movimiento previos.
