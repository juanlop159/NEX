# Dirigir un retrato · beta

[Plan, audio y película desde una sola dirección](CINE.md) con el kit para asistentes.

[Diagnóstico de pupilas dobles y segunda medición del iris en Ubuntu ARM](IRIS_EDGES.md)

Para crear también la persona y el escenario desde texto, empieza por [una toma con rueda](RUEDA.md).

Pídele a un asistente con terminal que haga dudar a una persona mirando a la izquierda, la haga sonreír durante más tiempo al girar a la derecha y termine de frente en calma. Que primero te muestre tres fotos y, si la actuación te convence, termine el video con piano. Esta es la traducción a NEX. Funciona sin datos de una persona real.

| Duda, cuadro 28 | Sonrisa, cuadro 98 | Calma, cuadro 238 |
|---|---|---|
| ![Puerto](measurements/duda.png) | ![Giro](measurements/sonrisa.png) | ![Regreso](measurements/calma.png) |

## Probar el reloj y la música sin modelos

Usa la raíz de esta rama y las [dependencias de Toma](../lumen/TOMA.md). Para estos dos comandos bastan el binario con escenas, Python 3.11, NumPy, Pillow y OpenCV. En un ejecutor nuevo prepara un entorno aislado. Usa carpetas nuevas y distintas, sin enlaces simbólicos.

```sh
sh build.sh --scene
linea='izq18 duda der16 sonriex2 frente calma piano largo'
./dirige "$linea"
./dirige 'left14 doubt front smile pad' --audio -o sonido
```

La primera orden de dirección imprime el plan JSON. El segundo ejemplo deja una mezcla estéreo de 48 kHz en `sonido/resonance.wav`, las pistas `music.wav`, `air.wav`, `accent.wav` y la partitura `cue.json`. Sin escenario se usa el ambiente predeterminado.

## Generar la cara y el lugar una sola vez

Prepara [los pesos locales verificados y el motor de inferencia](../neural/README.md) y FFmpeg con H.264 y AAC. Ningún comando de dirección descarga modelos. En Apple silicon usa Metal. En Linux cambia ambas opciones `--metal` por `--cpu`. Si los pesos están fuera de `~/nex-sd15-pesos`, pasa `--weights RUTA` a las órdenes que producen imágenes.

```sh
persona='adult woman, wavy copper hair, a few freckles, grey green eyes, forest green raincoat'
./retrato "$persona" --seed 5957 --metal 20 -o foto
./nocturno foto --metal 38 -o puerto
```

Son 20 pasos de difusión para el retrato y 38 para párpados y lugar. Conserva la carpeta de noche, incluido su estado neuronal. Si el ajuste de la cara falla, revisa la salida de `retrato` y cambia la descripción o la semilla. [Cómo cambiar de luz y de lugar conservando el personaje](../lumen/FOCO.md).

## Pedir fotos, terminar el video y cambiar la música

```sh
./dirige puerto "$linea" --reflejos --foto 28,98,238 --cache tomas -o fotos
./dirige puerto "$linea" --reflejos --cache tomas -o pelicula
./dirige puerto "$linea" --audio -o banda
./dirige puerto 'izq18 duda der16 sonriex2 frente calma cuerdas largo' --reflejos --cache tomas -o mezcla
```

Abre `pelicula/film.mp4` y `mezcla/film.mp4`. La segunda versión puede reutilizar los 280 PNG de 512 × 512 a 20 fps. El sonido y los contenedores se vuelven a generar. Con `--audio` y el mismo lugar, los cuatro WAV coinciden con los del video. Para comparar con la óptica habitual omite `--reflejos`. Es un experimento de reflejos corneales que vuelve al tratamiento habitual al subir la luz.

Al interrumpir una toma con `--cache`, repite la orden con la misma carpeta de caché y un destino libre. Cada cuadro se guarda individualmente. Mira `reused` en `result.json`. Un cambio de pose invalida los cuadros afectados. Cambios en el código, el binario, el entorno o la noche pueden exigir una caché nueva. La caché ocupa espacio además de la salida. Sin ella las fotos se vuelven a calcular.

## Vocabulario que puede usar un asistente

- Escribe pares de giro y expresión, seguidos por un instrumento y opcionalmente `largo`. Hasta 192 caracteres ASCII. También se acepta `original` para la dirección inicial.
- Usa `izq1` a `izq20`, `der1` a `der20` o `frente`. En inglés sirven `left` y `right` con grados, y `front`.
- Elige `duda`, `sonrie`, `alerta` o `calma`. En inglés usa `doubt`, `smile`, `alert`, `calm`. Añade `x2` o `x3` a la expresión para aumentar su peso en el reparto del tiempo.
- Termina con `piano`, `cuerdas` o `pad`. `pluck` equivale a `cuerdas`. La duración es de 8 segundos con 1 a 4 pares, o 14 con `largo` o `long` y 1 a 7 pares. Cada tramo debe conservar al menos 32 cuadros. `--foto` admite de 1 a 24 índices distintos desde cero.

[direct.nex](direct.nex) fija el gesto y la nota en el mismo reloj. [light.nex](light.nex) calcula las direcciones especulares. El anfitrión Python verifica los estados y usa el decodificador neuronal, geometría y composición. Este sistema reutiliza un retrato generado por texto. Todavía presenta artefactos de párpados, pelo y mandíbula, y no genera perfiles completos ni movimiento libre de todo el cuerpo.

| Cambio de luz y lluvia | Otro actor al límite de giro | Cierre parcial con pérdida de pestañas |
|---|---|---|
| ![Lluvia](measurements/metro.png) | ![Eli](measurements/eli.png) | ![Fallo](measurements/parpadeo.png) |

## Repetir las mediciones

[Resultados y controles en Apple silicon](measurements/metal.json). El ensayo con `o200k_base` contó 395 tokens en doce órdenes de foto encadenadas y 53 en una sola. Las doce salidas fueron idénticas. El ahorro se refiere al texto enviado. La latencia, el precio de un servicio y los tokens de las respuestas dependen del ejecutor. El segundo recuento del JSON expandido es una referencia de tamaño.

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_plan.py "$exe"
python3 tests/acting_cache.py
python3 tests/acting_movie.py "$exe" puerto "$linea" pelicula --preview fotos --audio banda --remix mezcla
python3 tests/acting_tokens.py "$exe"
```

Ajusta la ruta del binario para Linux. La prueba de caché incluye un caso CPU con PyTorch. El último ensayo usa `tiktoken` 0.12.0 y su vocabulario. [Prueba reproducible desde texto en Ubuntu ARM](../../.github/workflows/lumen-direccion.yml).

## Corregir el parpadeo parcial

Prueba `--parpado` de forma independiente o junto con `--reflejos`. El borde del estado neuronal cerrado sigue la abertura que utiliza el iris. La transición se limita a la fase parcial. En los extremos se conserva la mezcla anterior. Cada cuadro anota sus controles en `result.json`.

```sh
./dirige puerto "$linea" --reflejos --parpado --cache tomas -o ajuste
python3 tests/acting_movie.py "$exe" puerto "$linea" pelicula --eyelid ajuste
```

Usa la misma versión del código en todos los pasos del tutorial. El segundo comando espera que el control ya esté en la caché y compara los PNG originales y el sonido de ambos videos. La primera ejecución tras cambiar de versión necesita una carpeta de caché nueva.

| Control | Con `--parpado` | Revisión del borde de las pestañas |
|---|---|---|
| ![Puerto antes](measurements/parpadeo.png) | ![Puerto después](measurements/nuevo-puerto.png) | Cuadro 160 · de 5 a 6/10. Persiste una zona azul grisácea. |
| ![Interior antes](measurements/antes-libreria.png) | ![Interior después](measurements/nuevo-libreria.png) | Cuadro 53 · de 6 a 7/10. Queda un trazo en el rabillo. |
| ![Lluvia antes](measurements/antes-metro.png) | ![Lluvia después](measurements/nuevo-metro.png) | Cuadro 76 · de 5 a 7/10. Se distinguen mejor ambos extremos. |

Un evaluador independiente comparó cuatro versiones con letras aleatorias por escena. Las notas describen el oficio del borde ocular en cuadros fijos. La prueba abarca dos personajes generados, tres escenas y una única cadencia de parpadeo. Falta evaluar el efecto en reproducción normal. Los tres controles conservaron los archivos MP4 de [la primera revisión](https://github.com/juanlop159/NEX/tree/58ad637d9b24d844ec71a41041c4aee68a365840). De 720 imágenes comparadas, 694 quedaron idénticas y 26 cambiaron. Los cuatro WAV y el audio AAC coinciden por toma. [Mediciones de cierre, memoria, tiempos y recuperación](measurements/eyelid.json).
