# Un punto de mirada para dos ojos

Beta de NEX, 20 de diciembre de 2026. Una IA con terminal puede dirigir una mirada con tres números, escuchar el acento y revisar el resultado antes de exportar. En este ensayo los dos personajes son adultos ficticios.

## Prueba sin modelos

En la raíz del repositorio usa Go 1.23, Python 3.11, NumPy, Pillow, OpenCV y FFmpeg con ffprobe, H.264, ALAC y FFV1. Trabaja en una carpeta nueva con espacio para la película. La escena incluida muestra a Vera y Eli en el muelle.

```sh
sh build.sh --scene
./muestra --muelle --contraplano -o vera
./muestra --muelle --contraplano --actor eli -o eli
./ojos --muelle --contraplano -o cine
./fiel cine
./fiel cine --verify
```

Abre `vera/57/gesto/clip.mp4`, `vera/156/gesto/clip.mp4` y `eli/221/gesto/clip.mp4`. Cada recorte tiene un cuadro de foco, una mezcla WAV y un control bajo la carpeta hermana `escena`. Abre `cine/kit/film.mp4` para ver los 14 s completos. `master.mkv` conserva los píxeles de la revisión y la mezcla estéreo. El original de esta demo ya viene comprimido.

Para ensayar una mirada hacia un punto central usa `./ojos --muelle --fijar 8 -o punto`. En una toma propia el atajo es `./ojos set --fijar 8 -o punto`. En ambos casos el acento y las vueltas de plano se extraen de la actuación. La revisión de los ojos no vuelve a ejecutar la red de difusión.

## Dirigir la mirada en una toma propia

Para generar a Mara y Eli como en la prueba necesitas además los [pesos y el entorno de Toma](TOMA.md). El siguiente ejemplo usa Metal en Apple silicon y un límite de 292 pasos. El reparto se crea en una carpeta nueva. El director sólo interpreta las construcciones documentadas de Toma.

```sh
./toma 'Mara y Eli se miran en el andén cuerdas+asiente+pulso' \
  --new 'adult woman with short dark curls, amber eyes, arched brows, burgundy wool coat' \
  --seed 6827 --cache cast --metal 292 --master -o set
./ojos set --cache cast --master --pestanas \
  --mirada p8/3/0@acento,p8/3/0@regreso:65 --respuesta p8/-3/0@regreso:65 -o dialogo
./fiel dialogo --verify
```

La segunda orden aplica el mismo guion que `--muelle --contraplano`. Pon `--pause 57` en la orden de ojos para interrumpir y sustituye ese argumento por `--resume` para seguir en la misma carpeta. Un cambio de objetivo invalida la reanudación.

* `p8/3/0` coloca el punto a ocho separaciones entre ojos de profundidad, tres hacia la derecha y cero hacia abajo. El origen es el centro de los ojos en reposo en cada plano. `p8` equivale a `p8/0/0`. Los desplazamientos son propios de cada cámara. Los dos personajes todavía carecen de una habitación 3D común.
* La profundidad admite enteros de 5 a 80, X de −4 a 4 e Y de −2 a 2. La distancia al eje debe ser como máximo la mitad de la profundidad. Siguen disponibles `camara`, `cerca`, `escena` y las [marcas por tiempo](MIRADA.md). Los ejes fuera del campo admitido se rechazan.
* `@acento` usa la muestra de audio. `@regreso:65` limita al 65 % la radiancia de los reflejos durante el regreso, con rampas. El valor no controla el brillo del fondo, la piel o el audio.

[fixation.nex](fixation.nex) invierte el giro, la inclinación y la traslación de la cabeza. Mezcla un único punto en coordenadas homogéneas antes de descontar la posición de cada ojo. Así los rayos siguen encontrándose durante las rampas. Se mantienen el material calibrado, las dos fuentes móviles y las sombras de los párpados. La separación entre iris y córnea se inspira en [Bérard y colaboradores, 2014](https://studios.disneyresearch.com/2014/11/19/high-quality-capture-of-eyes/).

[accommodation.nex](accommodation.nex) parte del radio que ya controla la luz de la escena y añade una respuesta artística a mayor convergencia. Se inspira en [The Pupil Near Response, 2022](https://www.mdpi.com/1995-8692/15/3/18). La demora de cuatro cuadros, el factor 2.2, el tope del 18 % y las ganancias 0.30 y 0.10 son decisiones de animación. En el andén se contrae durante los cuadros 52–66 y vuelve al valor base. En los dos regresos el objetivo previo ya estaba más cerca. El modelo no simula la lente interna del ojo.

## Tres momentos del andén, sin retoques

| Momento | Cámara paralela | Punto central | Contraplano |
| --- | --- | --- | --- |
| Mara 057 | ![Mara 057 referencia](measurements/mark/mara-057-referencia.png) | ![Mara 057 punto](measurements/mark/mara-057-punto.png) | ![Mara 057 dialogo](measurements/mark/mara-057-dialogo.png) |
| Mara 156 | ![Mara 156 referencia](measurements/mark/mara-156-referencia.png) | ![Mara 156 punto](measurements/mark/mara-156-punto.png) | ![Mara 156 dialogo](measurements/mark/mara-156-dialogo.png) |
| Eli 221 | ![Eli 221 referencia](measurements/mark/eli-221-referencia.png) | ![Eli 221 punto](measurements/mark/eli-221-punto.png) | ![Eli 221 dialogo](measurements/mark/eli-221-dialogo.png) |

En Apple M4, la generación desde texto usó 167 pasos de difusión y 459.31 s entre dos procesos, con un máximo de MLX de 4 710 717 520 bytes. Las primeras selecciones de ambos retratos se rechazaron. Mara terminó con el pelo más largo que el descrito. Al girar aparece una deformación clara de la barbilla, especialmente en el cuadro 156. La dirección de la mirada todavía es ambigua. La prueba ciega de oficio favoreció al contraplano en los tres momentos frente al punto central. El dictamen de oficio fue 7/10. Falta validar otras personas y planos.

La siguiente tabla usa el promedio del error de forma frente al primer plano a giro comparable. Menor es mejor. Se miden puntos de ojos, nariz y boca en imágenes sintéticas, sin la silueta mandibular. El resultado es un indicador indirecto de continuidad. El conjunto de giro incluye los cuadros abiertos con giro absoluto de al menos 15°.

| Medio y personaje | Cámara, todos / giro | Punto, todos / giro | Contraplano, todos / giro |
| --- | --- | --- | --- |
| PNG Mara | 2.2539 / 2.3237 | 2.1828 / 2.2196 | 2.0358 / 2.0044 |
| PNG Eli | 3.1674 / 4.6851 | 3.0366 / 4.4438 | 2.9095 / 4.2095 |
| MP4 Mara | 2.2057 / 2.3891 | **2.2186** / 2.2703 | 1.8826 / 1.9013 |
| MP4 Eli | 3.3257 / 4.8726 | 3.1959 / 4.6285 | 3.1495 / 4.5994 |

## Verificación

```sh
EXE=bin/nex-linux-amd64  # bin/nex-darwin-arm64 en Apple silicon
python3 tests/lumen_binocular.py "$EXE"
python3 tests/lumen_point_cli.py "$EXE"
python3 tests/lumen_point_review.py "$EXE" --contraplano --gate
python3 tests/lumen_point_review.py "$EXE" --details
```

La última orden imprime el diagnóstico del punto central. Con `--gate` ese caso devuelve 3 por el retroceso de Mara en MP4. El contraplano pasó las ocho comparaciones contra cámara. Ambas variantes cambiaron 52 de los 280 cuadros RGB del andén y conservaron las cuatro pistas originales. La prueba geométrica reconstruye las intersecciones en otro sistema de coordenadas y ejecuta ambos motores. La repetición de las medidas usa las observaciones de Apple Vision registradas en Mac, incluso cuando se ejecuta en Linux. El [flujo de Ubuntu](../../.github/workflows/lumen-pupila.yml) procesa por separado la película del muelle y comprueba sus dos variantes, audio, reanudación y vistas previas.

Con `tiktoken` 0.12.0 y `o200k_base`, `python3 tests/lumen_point_tokens.py "$EXE"` midió 63 → 13 tokens para el comando de contraplano del muelle, 51 → 15 para el punto central y 35 → 13 para dirigir la toma propia. Son conteos de comandos equivalentes. El costo de generar, razonar o analizar los videos depende del entorno de la IA.
