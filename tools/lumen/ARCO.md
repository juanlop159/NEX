# Ojo y párpado en la misma película

Arco es una opción experimental para una actuación dirigida de [Estreno](ESTRENO.md). El nuevo montaje combina una película de Iris con la reapertura suave del párpado. La actuación original, la apertura y la película de ojos permanecen disponibles. La salida incluye una sola pista de mezcla sincronizada en el MP4, los cuatro archivos WAV y una foto por plano de forma predeterminada.

## Para un asistente

Usa una carpeta de Estreno con `set`, `actuacion` y `apertura`, el mismo ejecutable y las vistas guardadas del reparto. Si está fuera de `reparto`, proporciona `--cache RUTA` a Iris. Elige destinos nuevos.

```sh
./iris cine --arco --film -o arco
./estreno cine --iris arco --master -o final
```

El resultado para ver es `final/film.mp4`. El máster sin pérdida con el audio PCM queda en `final/master.mkv`. El manifiesto `nex-premiere/2` registra las huellas de las tomas y qué cuadros se reservaron al párpado. El montaje admite un estudio Iris convencional o [Anillo](ANILLO.md). Para usar material reanudado en distintas carpetas, ejecuta las órdenes completas.

```sh
./iris cine/set cine/actuacion --arco --film -o arco
./estreno cine/set cine/actuacion cine/apertura --iris arco --master -o final
```

Las dos órdenes con `&&` entre ellas bajan de 39 a 24 tokens de entrada con `o200k_base`. Sólo el montaje baja de 21 a 12. El conteo excluye la conversación, las herramientas y el cómputo de los modelos. Cada pase aquí reutiliza la generación inicial.

## Qué cambia en el ojo

[arc.nex](arc.nex) calcula el contacto en 129 posiciones por ojo. El gesto de la mejilla levanta una banda de tejido. El apoyo más estrecho del globo ocular compensa esa elevación en el centro. La apertura queda contenida dentro de la anterior. El ancho depende de la semialtura del párpado. La curva sigue la vista de la cámara en el sistema del ojo, con independencia del blanco de la mirada.

El globo, el pigmento y la película húmeda comparten la abertura. La trayectoria reflejada se prueba donde sale hacia la fuente. El borde superior se proyecta para cada una de las dos lámparas. La atenuación se aplica antes de sumar el reflejo. La forma y el movimiento del párpado como fenómeno local se estudiaron en [Bermano et al., SIGGRAPH 2015](https://studios.disneyresearch.com/2015/07/27/detailed-spatio-temporal-reconstruction-of-eyelids/). La separación del sombreado de contacto sigue el principio de [Epic, UE 4.27](https://dev.epicgames.com/documentation/en-us/unreal-engine/photorealistic-character?application_version=4.27). La aproximación geométrica y los parámetros aquí son propios de NEX.

[join.nex](join.nex) lee el reloj de la actuación. Cada cuadro con cierre superior a 0.04 pertenece a la versión de párpados. El resto pertenece a Iris. Exige al menos un cambio por pase, rechaza las ediciones en el intervalo ajeno y reconstruye una sola secuencia desde los PNG. La mezcla se ancla a los WAV de la toma. Trabaja con recibos locales de confianza.

## Comprobación visual

| Cuadro | Iris | Primer prototipo descartado | Arco |
|---|---|---|---|
| 149 | [Original](measurements/arco/iris-149.png) | [Borde abierto](measurements/arco/prueba-149.png) | [Contacto](measurements/arco/arco-149.png) |
| 156 | [Original](measurements/arco/iris-156.png) | [Borde abierto](measurements/arco/prueba-156.png) | [Contacto](measurements/arco/arco-156.png) |

En el prototipo el centro del párpado descendía y dejaba una punta oscura sobre la piel. La primera evaluación ciega de modelo prefirió el borde original en cuatro de doce grupos. En una segunda lectura independiente de nueve ternas, el modelo descartó el prototipo en 149, 152, 156 y 160. Iris y Arco empataron perceptualmente. La dirección de mirada se percibió igual en los nueve grupos. No participaron observadores humanos.

Se midió la distancia vertical del centro de la transición a piel a una cuerda de seis píxeles. Se usaron coordenadas fijas y diferencias positivas del canal rojo en una ventana de cinco filas. Los valores son sensibles al contraste. Una curva más pronunciada no implica mayor realismo.

| Cuadro | Izquierda en pantalla, Iris → Arco | Derecha, Iris → Arco |
|---|---:|---:|
| 149 | 0.200 → 0.284 px | 0.098 → 0.232 px |
| 156 | 0.132 → 0.243 px | 0.507 → 0.482 px |

En los regresos con giro de al menos 15 grados, el error de forma de Vision de Arco frente a la galería inicial fue superior al de la actuación dirigida en seis de ocho combinaciones de rostro y formato. La prueba de Vision se hizo sobre el estudio anterior al montaje. El H.264 puede mover marcadores en imágenes que eran idénticas en PNG. Estos datos no demuestran que mejore la identidad facial. Iris sin opciones sigue siendo el control.

## Dos ejecuciones en Apple Silicon

[Mediciones y huellas](measurements/arco/results.json). Un pase por variante, 14 s de video a 20 fps y 704 × 396. El máximo de memoria residente corresponde a cada proceso medido, sin sumar procesos hijos.

| Escena | Arco | Montaje con máster | Ojos / reaperturas / intactos |
|---|---:|---:|---:|
| Andén | 100.92 s | 20.27 s | 165 / 6 / 109 |
| Muelle | 103.36 s | 20.28 s | 167 / 6 / 107 |

Los dos másteres coincidieron en los 280 cuadros con los originales seleccionados y en las 672 000 muestras estéreo con la mezcla. El MP4 conservó los datos AAC y su audio decodificado. Un error global bajo también podía aceptar una película sin reaperturas. La prueba conserva el umbral anterior y exige que los píxeles de cada tipo de edición con diferencia de ocho niveles o más se parezcan más al montaje que a la actuación inicial. Comprueba también las dos películas incompletas con `--controls`.

## Reproducir las pruebas

```sh
exe=bin/nex-darwin-arm64
python3 tests/lumen_arc.py "$exe"
python3 tests/lumen_bundle.py "$exe" --film cine/set cine/actuacion arco --arco
python3 tests/lumen_join.py "$exe" --film cine/set cine/actuacion cine/apertura arco final --controls
python3 tests/lumen_estreno_tokens.py
```

Usa `bin/nex-linux-arm64` en Ubuntu ARM. Para aislar el borde y la luz, genera los mismos cuadros en cuatro estudios nuevos.

```sh
./iris cine -f 57,120,149,156,214 -o control
./iris cine --arco borde -f 57,120,149,156,214 -o borde
./iris cine --arco sombra -f 57,120,149,156,214 -o sombra
./iris cine --arco -f 57,120,149,156,214 -o juntos
python3 tests/lumen_arc_pixels.py control borde sombra juntos
```

La opción `--pins archivo.json` añade mediciones con coordenadas de pantalla de origen cero. Las [coordenadas del andén](measurements/arco/pins.json) pertenecen exclusivamente a los PNG publicados. Mide otras coordenadas cuando cambie el plano o el actor.
