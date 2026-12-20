# Pelo y luz entre mechones durante un giro

Beta para una toma nocturna con un protagonista. Prueba corta para un asistente con terminal y acceso a un ejecutor compatible.

> Crea con NEX una escena de estación a medianoche. Quiero una mujer de rizos oscuros con bufanda roja que mira a los dos lados bajo la lluvia. Conserva la misma cara, reloj y música. Enséñame el giro y el primer parpadeo antes de exportar. Comprueba los reflejos entre los rizos.

![Toma de estación con el primer giro](measurements/fiber/estacion-after.png)

[Retrato por texto](measurements/fiber/subject.png) · [Fondo por texto](measurements/fiber/scene.png) · [Control del borde superior](measurements/fiber/estacion-before.png) · [Mediciones y huellas](measurements/fiber/results.json)

El modelo logró la bufanda, los rizos y un reloj. La placa salió fría, con cifras deformadas y sin el latón ni el ambiente ámbar solicitados. Queda un hueco en la prenda. Mira los originales antes de juzgar el plano ancho.

## Probar desde la raíz del repositorio

Con una actuación terminada de [Rueda](RUEDA.md) en modo `--cine --contorno`, pasa a la segunda orden. Para partir de texto, sigue primero la [preparación del ejecutor y las licencias de los pesos](../neural/README.md). Se necesitan el binario de `sh build.sh --scene`, las dependencias Python y FFmpeg con ffprobe. En Linux ARM usa `--cpu` en lugar de `--metal`. Cada salida usa un directorio nuevo.

```sh
./rueda 'adult woman, short curly black hair, red scarf, dark wool coat' \
  'izq16 duda der17 alerta frente calma piano' --seed 5957 \
  --place 'railway station, brass clock, amber light, midnight' \
  --cine --contorno --rain --side -1 --metal 58 -o estacion
./plano estacion -f
./plano estacion -fm -c lista -o fotos
./plano estacion -f -c lista -o ancho
```

La segunda orden devuelve el plan de la cámara, número de píxeles candidatos y huella del mapa. La tercera exporta ocho PNG. La cuarta crea los 160 cuadros y `ancho/film.mp4`, 896 × 504, 20 fps, AAC estéreo sincronizado. Conserva las cuatro pistas WAV de `estacion/toma` para edición. Si interrumpes la exportación, repite la última orden con la misma caché y un destino libre.

- `-f` activa `--fibra`. La opción previa `--pelo` sigue siendo exclusiva de la zona superior. El modo estándar conserva su control estricto. Usa una caché diferente por modo, versión del motor o encuadre.
- `-m` activa `--muestra`. Selecciona inicio y final, extremos de giro y los cuadros que rodean el primer cierre. Cuando coinciden, completa ocho instantes con acentos o posiciones espaciadas. Para elegir manualmente, sustituye `-fm` por `--fibra --foto 0,23,53,54,55,56,76,159` en esta toma. En la de 280 cuadros los momentos son diferentes.
- `-c` abre o crea una caché verificada. El coste de difusión adicional de estas operaciones de cámara es cero. Primero se generan el personaje, párpados y fondo con pesos locales y un presupuesto de 58 pasos. La actuación combina esas imágenes con proyección, luz y música programadas. No hay un modelo de video entrenado generando cada instante.
- El plan, las fotos y el MP4 requieren la misma fuente, versión y entorno. Se conservan los proyectos de actuación compatibles. Las cachés antiguas de reencuadre necesitan un directorio nuevo. Los archivos de pesos no se distribuyen.

## Qué se ve

| Toma | Sólo borde superior | Luz entre hebras |
|---|---|---|
| Jazz, cuadro 23 | ![Rizos con residuo blanco](measurements/fiber/jazz-before.png) | ![Piano y rizos](measurements/fiber/jazz-after.png) |
| Metro, cuadro 98 | ![Arcos en la sien](measurements/fiber/ines-before.png) | ![Fondo entre las ondas](measurements/fiber/ines-after.png) |
| Costa, cuadro 98 | ![Borde de control](measurements/fiber/costa-before.png) | ![Costa con pelo corregido](measurements/fiber/costa-after.png) |

El [programa NEX](fiber.nex) estima la contribución de luz al mezclar dos colores locales. Separa la luz transmitida del exceso de brillo de la captura. El [adaptador](fiber.py) usa NumPy y OpenCV para seleccionar muestras, excluir la cara y limitar la intervención según la textura y el color. [El compositor](panorama.py) proyecta el mismo campo con cada giro. Recalcula las gotas visibles detrás de las zonas que se vuelven transparentes. El movimiento de la cabeza, las expresiones y la música se conservan.

La estimación de color se inspira en [Chuang et al., CVPR 2001](https://grail.cs.washington.edu/projects/digital-matting/image-matting/). La persistencia temporal es una preocupación compartida con [Lin et al., 2021](https://arxiv.org/abs/2108.11515). Aquí se reutilizan las coordenadas de la propia actuación de NEX. No se cargan redes de segmentación adicionales.

## Resultados medidos

A partir de cinco actuaciones de [Contorno](https://github.com/juanlop159/NEX/commit/851d1f58117fca10bd681e9048b1c21db5a03309) y la nueva estación en Apple M4. Los cinco MP4 estándar de las actuaciones anteriores coincidieron byte por byte con [Panorama](https://github.com/juanlop159/NEX/commit/88ff94bdbf34b1c776631c7a825b3c3f831e02f5). La estación tardó 109.86 s en generarse según su manifiesto. Con ocho fotos en caché, los seis reencuadres con fibra tardaron entre 17.72 y 36.03 s cada uno con otras tareas en paralelo. Máximo de 276 MiB de RSS del proceso observado durante el reencuadre.

| Escena | Puntos rastreados | Residuo RGB anterior → nuevo | Variación entre cuadros anterior → nueva |
|---|---:|---:|---:|
| Jazz | 896 | 65.52 → 3.86 | 0.136 → 0.070 |
| Metro | 2 357 | 86.54 → 5.63 | 0.962 → 0.233 |
| Estación | 424 | 9.33 → 2.27 | 0.301 → 0.056 |
| Cine | 287 | 24.49 → 2.36 | 0.362 → 0.100 |
| Costa | 159 | 44.76 → 28.41 | 1.199 → 0.834 |

El [diagnóstico](../../tests/acting_fiber_track.py) sigue puntos claros de baja saturación en cajas del retrato durante 1 040 cuadros. Compara cada muestra con el fondo y la lluvia que se verían detrás sin la persona. El residuo es el error absoluto medio en niveles RGB sobre 255. La variación es la diferencia absoluta media de ese residuo con signo entre instantes consecutivos. Las dos columnas comparan `--pelo` con `--fibra`. Las regiones están en el JSON de mediciones. Algunos puntos pueden ser brillos auténticos. Eliminar pelo también podría bajar estos números, por eso se revisaron a ciegas 40 fotos en cinco pares.

El jurado prefirió el tratamiento del pelo en los cinco pares, con una media de 5.3 a 7.2 sobre 10. En calidad global prefirió cuatro y empató en la costa, de 5.6 a 6.2 sobre 10. Un evaluador y cuatro instantes por lado. Persisten recortes en prendas, una oreja demasiado brillante y un borde ocre en la costa. Faltan evaluaciones con pelo canoso, contraluces intensos y giros de perfil amplio.

En los seis videos se verificó que los cambios no invadieran el área facial protegida, ojos ni boca en 1 200 cuadros. Las seis pistas AAC conservaron sus 2 820 paquetes y tiempos. Se compararon 48 fotos recalculadas sin caché con los PNG de las películas. Se detuvo la estación tras 23 cuadros guardados y coincidieron los 160 PNG y el MP4 al reanudar. El comando sin caché `./plano estacion -fm -o fotos` usó 9 tokens frente a 28 al enumerar los ocho cuadros con la misma ruta de entrada, según `o200k_base`. Esto sólo mide la instrucción.

## Repetir los controles

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_fiber.py "$exe"
python3 tests/acting_fiber_identity.py --self-test
./plano estacion -o control
./plano estacion --pelo -o superior
python3 tests/acting_fiber.py "$exe" --preview estacion/noche estacion/toma fotos ancho lista
python3 tests/acting_fiber_identity.py "$exe" estacion/noche estacion/toma control ancho
python3 tests/acting_fiber_track.py "$exe" estacion/noche estacion/toma superior ancho --box 367 80 467 300
```

El primer control contrasta ambas vías de ejecución de NEX contra 513 ejemplos escalares. Los siguientes cubren protecciones, corrupción y mezcla de cachés, ojos, boca, audio y consistencia temporal. En otras arquitecturas cambia la ruta del binario. El [flujo Ubuntu ARM](../../.github/workflows/lumen-panorama.yml) genera una toma separada de jazz a partir de texto. Comprueba el resultado del commit antes de darlo por validado.
