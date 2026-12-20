# Ventana y película lagrimal

Para dirigir los ojos durante un giro y comparar tres tiempos de entrada con sonido, consulta [Ensayar la mirada](MIRADA.md).

Prueba experimental para una [toma nocturna](TOMA.md) terminada. El reflejo de la ventana fija ahora tiene una trayectoria de sombra distinta a la del foco móvil. El pase habitual de [ojos](OJOS.md) sigue siendo el control recomendado. Las pérdidas de mirada y de continuidad que se detallan abajo impiden promover la opción.

## Ver una diferencia en el mismo instante

| Ciro en el fotograma 158 con una sombra para ambas fuentes | Mismo fotograma con una sombra por fuente |
|---|---|
| ![Ciro con sombra compartida](measurements/wet-study/shared.png) | ![Ciro con sombra independiente](measurements/wet-study/window.png) |

| Inés en el fotograma 191 con las luces de la prueba anterior | Con separación del reflejo heredado y corrección del borde inferior |
|---|---|
| ![Inés antes](measurements/wet-study/before.png) | ![Inés con película lagrimal](measurements/wet-study/ines.png) |

Estas imágenes se pueden abrir a tamaño original. En un entorno con terminal, usa Go 1.23, Python 3.11 con los paquetes de la toma, FFmpeg, ffprobe y una carpeta de salida nueva. Si trabajas en Linux x86-64 sustituye `darwin-arm64` por `linux-amd64`. La muestra usa el reparto y la escena ya generados. Con el archivo portátil añade `--video` y usa su caché.

```sh
sh build.sh --scene
./muestra set 158 --wet --cache reparto -o vista
./ojos set --wet --cache reparto -o pase --pause 43
./ojos set --wet --cache reparto -o pase --resume
python3 tools/lumen/print_audio.py pase/kit
python3 tools/lumen/print_audio.py pase/kit --verify
```

La muestra entrega `focus.png`, `clip.mp4`, `mix.wav` y un recibo con las huellas. Un segundo usa 20 cuadros con 48,000 muestras estéreo. La revisión completa conserva los cuatro WAV y el AAC de la toma. `print.mkv` conserva el video H.264 y añade la mezcla PCM mediante FLAC. Cambiar de método invalida una reanudación. Abre otro directorio para un nuevo experimento.

## Revisión corta para asistentes

En una copia de la rama con el entorno anterior, los siguientes diagnósticos leen las observaciones del repositorio. No necesitan modelos, Apple Vision ni videos. Cada comando con `--gate` devuelve 3 si detecta retrocesos. Ejecuta las órdenes por separado.

```sh
python3 tests/lumen_focus.py bin/nex-darwin-arm64 --gate
python3 tests/lumen_shape.py bin/nex-darwin-arm64 --wet --gate
python3 tests/lumen_eyes_review.py bin/nex-darwin-arm64 --wet --gate
```

En esta medición [la ruta corta](measurements/wet-study/focus.json) usó 88 tokens frente a 565 con los motivos. Cubrió 35 retrocesos de mirada y 14 pérdidas de forma con 20 ventanas de un segundo. La primera orden devuelve centros que se pueden pasar a `./muestra` **en la toma correspondiente**. Con `--details` se ven los motivos. Incluye cada cuadro nuevo perdido de la galería de formas y el peor cambio de cada grupo cuya media de mirada empeora. Si dos problemas caen en el mismo intervalo, [focus.nex](focus.nex) solicita un solo clip. El programa cubre desde la primera marca hasta la última que cabe y centra ese grupo. Una prueba independiente por programación dinámica comprueba la cobertura y el mínimo de clips. El cálculo admite de 1 a 60 cuadros con `--frames`. La lista sólo se refiere a las películas medidas. El código de salida de esta revisión no habilita una promoción automática.

## Qué ejecuta NEX

[tear.nex](tear.nex) estima la luminancia base mediante una apertura en dos dimensiones. Se resta parte del exceso local en el iris y se atenúa un arco frío bajo el borde visible cuando el tono de la piel vecina lo justifica. [dome.nex](dome.nex) sigue cuatro rayos por píxel y calcula dos contribuciones por separado. Cada una se atenúa con su propia sombra sobre la profundidad de la cara y el cuello. El párpado y el material de la córnea actúan después. El color, la potencia, el movimiento y los cortes de la escena se conservan. El cálculo aproxima un párpado local y dos fuentes finitas. No reconstruye la anatomía completa del ojo.

La primera versión `4051cc0` compartía una sombra entre las dos luces. En Ciro e Inés, fotograma 158, la ventana aún alcanzaba la córnea aunque la cara bloqueaba el foco móvil. Aplicar la sombra del foco reducía su contribución al 30 %. El nuevo cálculo recuperó señal sin incrementar la potencia de las lámparas. En un clip de Inés de 20 cuadros coincidieron los bytes de la implementación conjunta y los de dos trazados independientes.

## Límites medidos

Seis tomas conocidas de cinco personajes sintéticos, incluida una segunda Nai. Fotogramas PNG y video MP4 analizados independientemente. Misma toma fuente en cada par, con 132 exposiciones abiertas y 148 cuadros protegidos por película. Los resultados no estiman desempeño en otras poblaciones.

| Medida | Ojos #200 | Emisor #203 | Película con dos sombras |
|---|---:|---:|---:|
| Forma en el regreso, PNG | 344/360 | 346/360 | 351/360 |
| Forma en el regreso, MP4 | 351/360 | 352/360 | 351/360 |
| Entre tomas de Nai, PNG | 113/120 | 113/120 | 115/120 |
| Entre tomas de Nai, MP4 | 116/120 | 113/120 | 114/120 |

La [prueba de forma](RASGOS.md) evalúa los párpados, la nariz y los labios a ángulos similares. No autentica identidad. Se conservaron las pérdidas nuevas aun cuando el total empata. Empeoraron 17 de 24 grupos de mirada en PNG y 18 de 24 en MP4 frente al control. El error del detector de borde en MP4 pasó de 2.528 a 0.714 píxeles de la superficie de referencia en 802 pares detectables de 1,584. No se sustituyeron observaciones ausentes.

En la región interior sin reflejo previsto, la suma de gris por encima de 90/255 bajó de 143,808 con #203 a 2,980. Se trata de niveles codificados de imagen. Dentro del cono de luz del ojo lejano durante el giro, esa suma pasó de 1,464 con la sombra compartida a 26,178 con sombras independientes. Una ventana fija de 21 × 11 alrededor de la pupila de control recuperó picos locales en 377 de 384 observaciones MP4 frente a 62 de 384 con una sola sombra. La ventana puede perder puntos de luz por desplazamientos de uno o dos píxeles. La medida de pico no estima hacia dónde mira el personaje.

Los registros están en [wet-study](measurements/wet-study/) y [wet](measurements/wet/). La continuidad de [forma](measurements/wet-study/tokens.json) requirió 116 tokens con alertas y 10,261 con detalle. La [mirada](measurements/wet-tokens.json) usó 317 y 2,204. Se contó el comando y su respuesta con `o200k_base`. Quedan fuera imágenes, razonamiento, precio de cada proveedor y costo de renderizar.

## Una prueba nueva fuera del conjunto de ajuste

![Iria en la revisión local de la toma de Ubuntu](measurements/wet-study/iria.png)

[Ubuntu ARM64](https://github.com/juanlop159/NEX/actions/runs/50574183579) generó a Iria y Eli en `7f56831` desde texto, con pausa tras 43 cuadros. El archivo [verificado](measurements/wet-study/ubuntu.json) alimentó dos revisiones en Apple M4 con la misma entrada H.264 y los mismos controles. La nueva opción se ejecutó localmente. El fotograma mostrado procede del MP4 decodificado con el nuevo tratamiento.

En [Iria](measurements/wet-study/iria.json) se congeló una sexta entrada de galería usando las 72 vistas abiertas del primer plano de su control. Las 60 consultas de regreso en cada formato acertaron con ambas variantes. En MP4 la distancia media de forma bajó de 2.487 a 2.380 y en PNG subió de 2.417 a 2.434. La [dirección estimada](measurements/wet-study/iria-detail.json) empeoró en seis de ocho grupos. Una sola persona sintética fuera del conjunto no basta para generalizar.

Para repetir con el archivo de la ejecución mientras siga disponible, comprueba la huella del ZIP y usa las rutas extraídas desde la raíz del repositorio. `tests/lumen_transfer.py` espera los registros de Vision del mismo proceso de observación descrito en [Ojos](OJOS.md). El render y la revisión de una muestra funcionan sin ese detector.

```sh
scene=parent/NEX/NEX/output/set
cast=parent/_temp/cast
mkdir iria
./ojos "$scene" --cache "$cast" --video -o iria/eyes
./ojos "$scene" --cache "$cast" --video --wet -o iria/wet
./muestra "$scene" --cache "$cast" --video 158 --wet -o iria/vista
python3 tests/lumen_moment.py bin/nex-darwin-arm64 --job iria/vista iria/wet/turn "$scene/scene/control" 158
# Con obs.jsonl y decoded.jsonl de cada variante en su propio turn
python3 tests/lumen_eyes_review.py bin/nex-darwin-arm64 --records iria/pares --measure iria iria/wet "$scene/scene/control" iria/eyes/turn "$cast" --lens --details
python3 tests/lumen_transfer.py bin/nex-darwin-arm64 iria --gate
```

Referencias de diseño óptico consultadas el 19 de diciembre de 2026. [Disney Research, geometría de ojo y córnea, 2014](https://studios.disneyresearch.com/2014/11/19/high-quality-capture-of-eyes/), [ajuste paramétrico, 2016](https://studios.disneyresearch.com/2016/07/11/lightweight-eye-capture-using-a-parametric-model/) y [PBRT, reflexión y transmisión, 2023](https://pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission).
