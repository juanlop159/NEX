# Córnea durante el giro

Estas mediciones corresponden a `7f56831`. En la rama `beta/lumen-emisor`, `--cornea` usa [dos fuentes acotadas](EMISOR.md). El análisis de registros con `--cornea` conserva la comparación histórica.

Beta para una [toma nocturna](TOMA.md) de dos personajes. El pase habitual de [ojos](OJOS.md) sigue siendo el recomendado. Sigue habiendo retrocesos en la mirada, sobre todo del lado derecho durante el giro. Cada imagen de la tabla abre el PNG de Inés en el cuadro 158, a los 7,90 s.

| Control | Cuatro muestras |
|---|---|
| ![Inés con el pase habitual](measurements/cornea-study/ines-before.png) | ![Inés con el material corneal](measurements/cornea-study/ines-after.png) |

## Para una IA con terminal

Desde la raíz, con Go 1.23, Python 3.11, NumPy, Pillow y OpenCV. En Linux x86-64 cambia el binario por `bin/nex-linux-amd64`. Se puede consultar la evidencia sin pesos, inferencia ni acceso a Vision.

```sh
sh build.sh --scene
exe=bin/nex-darwin-arm64
python3 tests/lumen_cornea.py "$exe"
python3 tests/lumen_eyes_review.py "$exe" --gate --cornea
```

La última orden devuelve 3 si sube alguna media. La medición guardada devuelve 3. Lee `worse` antes de intentar una corrección. Por ejemplo, `ciro.mp4.TR` señala el ojo R durante el giro en el video de Ciro. F y T son frente y giro. L y R siguen el orden del observador. Añade `--details` para leer medias y cuadros. La comparación usa las coordenadas originales antes de redondear cada alerta. También exige que los 280 registros de partida y las huellas de observación y película enlacen con el control.

[Medición](measurements/cornea-tokens.json) con `python3 tests/lumen_eyes_tokens.py "$exe" --cornea`, tiktoken 0.12.0 y `o200k_base`. Comando y respuesta sumaron 2,226 tokens con detalle y 170 con alertas. Ahorro del 92.4 % para identificar los mismos 15 retrocesos en 48 grupos. La cifra excluye inferencia, contexto y costos de la plataforma.

## Probar una película propia

Se necesitan FFmpeg, ffprobe, la carpeta `set` de Toma y el reparto compatible. Conserva cada salida por separado. El tercer comando se reanuda con exactamente los mismos parámetros de entrada. La opción `--video` en ambos pases acepta la entrega comprimida de una toma portátil. No se admite combinar `--cornea` con `--skin` o `--lids-only`.

```sh
./ojos set -o normal
./ojos set --cornea -o lente --pause 43
./ojos set --cornea -o lente --resume
python3 tests/lumen_disk.py "$exe" set/scene/control reparto normal/turn lente/turn --delivery
python3 tests/lumen_rgb.py lente/turn prueba --base normal/turn --write
```

Abre `lente/kit/film.mp4`. Las dos ramas parten de la misma escena. La capa cambia sólo los ojos abiertos del primer personaje. Conserva la secuencia de parpadeo, el contraplano, la música y las demás pistas. Una nueva codificación puede modificar incluso regiones intactas en el PNG. `--master` permite guardar el original sin pérdida cuando se parte de RGB.

## Lo que calcula NEX

[chief.nex](chief.nex) busca por bisección el rayo que pasa por el centro del iris. [dome.nex](dome.nex) agrupa los dos ojos. La primitiva alojada [ray_dome](../../docs/STUDIO.md) intersecta la esfera, refracta por la ley de Snell y llega al plano del iris. La capa [cap.py](cap.py) estima radio, tono y textura a partir de tres aperturas de la propia toma. Integra cuatro muestras por píxel en luz lineal. Usa las normales para reflejar las dos luces del decorado, más una franja de cielo cuyo color depende del fondo. La geometría aproximada y los parámetros de índice 1.34, profundidad 0.36 y escala 1.69 son decisiones del experimento. La franja es una aproximación artística.

Separamos superficie y pigmento siguiendo la distinción expuesta por [Disney Research, 2014](https://studios.disneyresearch.com/2014/11/19/high-quality-capture-of-eyes/). Para la refracción usamos [PBRT, cuarta edición](https://pbr-book.org/4ed/Reflection_Models/Specular_Reflection_and_Transmission). No se importaron sus imágenes ni sus mediciones.

## Evidencia y límites

El ensayo geométrico comprueba 30,720 rayos contra una solución independiente y 560 centros. El error máximo de estos últimos fue 1.09 × 10⁻¹¹ radios en M4. Esto prueba la proyección calculada. Para la mirada visible medimos en cambio los fotogramas RGB y el MP4 decodificado.

[Seis tomas locales](measurements/cornea-study/evidence.json) de 280 cuadros a 704 × 396 y 20 fps. Inés y Ciro se usaron durante el desarrollo. Luz, Vera, Nai y una segunda entrada de Nai desde un archivo Ubuntu son casos ya existentes. Las dos variantes partieron de los mismos retratos. En cada toma, frente al control de ojos, cambiaron 132 cuadros abiertos y se conservaron 148 completos. Pausa en 43 y reanudación de 237, sin pasos adicionales de U-Net. El conjunto de las seis revisiones de la segunda variante consumió 284.99 s sumando ambos procesos por toma y hasta 181.4 MiB de RSS por proceso en M4, bajo carga compartida. Se excluyen los verificadores.

| Indicador en MP4, media de seis tomas | Control | Una muestra | Cuatro muestras y contraste conservado |
|---|---:|---:|---:|
| Distancia al objetivo L en giro, px UV | 3.377 | 3.171 | 3.045 |
| Distancia al objetivo R en giro, px UV | 3.402 | 3.725 | 3.369 |
| Irregularidad del retorno, px por cuadro² | 0.727 | 0.779 | 0.755 |
| Centro más oscuro que los dos lados, de 1,584 | 1,386 | 1,584 | 1,572 |

La irregularidad usa la segunda diferencia del desplazamiento de la pupila respecto al párpado, sobre 56 tríos consecutivos por toma. El contraste es una prueba local. El borde circular, que se busca sin conocer el objetivo, sólo produjo 215 pares comparables de 1,584 en el MP4 de cuatro muestras. Detectó 392 observaciones frente a 910 del control. Los casos sin detección quedan fuera de la estimación de distancia. Requiere mejorar la cobertura. Los [registros de Vision](measurements/cornea/) muestran cuatro retrocesos de R en giro en MP4 pese a mejorar la media. La identidad facial y el fotorrealismo no están validados.

## Paridad entre equipos

Con el mismo control de ojos en la Mac y en Ubuntu, transporta `prueba/` y ejecuta `python3 tests/lumen_rgb.py lente/turn prueba --base normal/turn`. La herramienta valida las huellas de entrada y el RGB del control. Guarda la diferencia XOR por canal en PNG sólo para cuadros modificados. Comprueba las 280 reconstrucciones. Un RGB distinto devuelve 3 con los índices, regiones y número de píxeles. Si sólo hay huellas históricas, omite `--base`. Una diferencia sin el cuadro de origen devuelve `null` en vez de estimar la magnitud.

El [primer pase de piel de Ubuntu](https://github.com/juanlop159/NEX/actions/runs/50569150847) coincidió con M4 en 279 de 280 cuadros y el [segundo](https://github.com/juanlop159/NEX/actions/runs/50570389381) en 268. El control de ojos coincidió en 280 en ambos. Los trabajos pasaron sus comprobaciones internas. La prueba entre máquinas sigue abierta. `tests/lumen_skin_trace.py` registra por vista las huellas de color, geometría, máscara, luminancia, logaritmo, depósito y banda antes de comparar el atlas.
