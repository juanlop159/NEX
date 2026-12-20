# Revisar un giro con luz nocturna y sonido

En `beta/lumen-emisor`, un asistente con terminal puede elegir una foto y escuchar un fragmento de una [toma terminada](TOMA.md) antes de revisar sus 14 segundos. El pase habitual de [ojos](OJOS.md) sigue siendo el recomendado. El experimento de reflejos todavía empeora 27 de 48 comparaciones de mirada.

## Probar en una toma propia de NEX

Desde la raíz. Conserva el directorio `set` y el reparto de `./toma`. Usa su entorno de Python, FFmpeg con H.264 y ALAC y ffprobe. Para este paso puedes trabajar sin los pesos del modelo.

```sh
sh build.sh --scene
./muestra set giro -o foco
./muestra set parpadeo --frames 12 -o cierre
./muestra set acento -o musica
./muestra set 158 --cornea -o reflejo
```

Abre `foco/focus.png` y `foco/clip.mp4`. Si el reproductor no lee audio ALAC, escucha `foco/mix.wav`. Comparte el JSON corto con el asistente. Abre `receipt.json` sólo para depurar. Usa una carpeta nueva por intento y `--cache RUTA` si guardaste el reparto fuera de `reparto`. Con el archivo portátil usa `--video`, que lee el H.264 del kit. Los píxeles de esa fuente ya pasaron por compresión.

- `giro` selecciona la primera inclinación horizontal máxima en valor absoluto con el ojo abierto del personaje revisado. `parpadeo` selecciona su mayor cierre. `acento` usa la partitura recompilada. También puedes pedir un cuadro de 0 a 279.
- La ventana incluye de 1 a 60 cuadros a 20 fps, por omisión 20, y respeta los extremos del montaje. Los dos personajes pueden aparecer si atraviesa un corte. Se comprueban las entradas de la toma, se procesan los cuadros necesarios y se conserva la mezcla estéreo de 48 kHz. Cero pasos nuevos de difusión.
- Usa como máximo una opción de material, `--lids-only`, `--skin` o `--cornea`. Para el último caso, `./ojos set --cornea -o largo` aplica el mismo pase a los 280 cuadros. El clip corto tiene su propia codificación H.264. La prueba contrasta los RGB originales, la recodificación independiente de la ventana y el PCM decodificado.

## Qué cambia en el reflejo

| Ojos · #200 | Córnea · #202 | Dos luces · esta rama |
|---|---|---|
| ![Control](measurements/cornea-study/ines-before.png) | ![Reflejo anterior](measurements/cornea-study/ines-after.png) | ![Inés en el cuadro 158](measurements/emitter-study/ines.png) |

El [ensayo de capas](measurements/emitter-study/ablation.json) aisló una franja que cubría parte del iris. En 12 ventanas del giro izquierdo había 357 píxeles por encima del umbral de luminancia frente a 148 en el control. Al silenciar sólo el reflejo de relleno quedaron 158. La rama evalúa dos discos de luz en el rayo reflejado mediante [ray_emit](../../docs/STUDIO.md). La apertura y el color de referencia proceden de la toma. La geometría del ojo aún es aproximada.

| Seis tomas en MP4 | Control | #202 | Dos luces |
|---|---:|---:|---:|
| Error medio de giro L, px de textura | 3.377 | 3.045 | 3.337 |
| Error medio de giro R | 3.402 | 3.369 | 3.357 |
| Irregularidad temporal media | 0.727 | 0.755 | 0.709 |
| Pares de bordes observables frente al control, de 1,584 | — | 215 | 669 |

[Resultados](measurements/emitter-study/summary.json) sobre 6 × 280 cuadros, 704 × 396. Hay dos fuentes de Nai. Las observaciones de bordes ausentes impiden extrapolar al conjunto. Vision compara cada lado y posición frontal o de giro en PNG y MP4. Se mantienen las 27 alertas, frente a 15 con #202. Falta probar el retorno en rostros nuevos y medir identidad facial con un método independiente.

## Revisar alertas sin enviar imágenes

La [prueba de continuidad de rasgos](RASGOS.md) comprueba qué pasa después del corte y al cambiar de toma de referencia. Permite revisar la geometría facial por separado de la dirección de mirada.

```sh
python3 tests/lumen_eyes_review.py bin/nex-darwin-arm64 --gate --emitter
```

En Ubuntu x86-64 cambia el ejecutable a `bin/nex-linux-amd64`. La prueba relee las observaciones guardadas y devuelve 3 si encuentra retrocesos. Con `--details` se ven todos los valores. El [recuento](measurements/emitter-tokens.json) con tiktoken 0.12.0 y o200k_base baja de 2,215 a 265 tokens para la orden y la respuesta de esta revisión. Se excluyen generación, conversación, imágenes y tiempo de máquina.

## Reproducibilidad

El [trabajo de #202](https://github.com/juanlop159/NEX/actions/runs/50574183580) procesó en Ubuntu x86-64 una película [generada en ARM64](https://github.com/juanlop159/NEX/actions/runs/50559910687). Al comparar con M4 coincidieron los 280 RGB de ojos y 280 de córnea. El relieve varió en 16 píxeles repartidos en 15 cuadros. Las siete vistas tenían la misma entrada RGB y campos de proyección distintos.

Aquí `--skin` usa [filtros en NEX](band.nex) para el logaritmo de luminancia, registro y detalle con cobertura. Todavía hay geometría en el anfitrión. Las [referencias M4](measurements/emitter-study/source.json) registran por separado el control de #202, el relieve de `afa4316` y el nuevo pase óptico. El [trabajo de comparación](../../.github/workflows/lumen-eyes.yml) comprueba el origen, las pistas y 840 RGB. Una diferencia de un solo cuadro hace fallar la prueba. El diagnóstico por etapa se conserva aparte. No se exige igualdad de contenedores MP4 entre plataformas.
