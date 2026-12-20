# Luz de perfil en el giro

**Experimento de iluminación nocturna.** El control sigue siendo `./ojos --demo -o testigo`. El nivel 100 reduce las rayas de la barba de Eli. La forma que detecta Vision al volver al plano se aleja del control en los dos personajes. La variante queda fuera del acabado habitual. Es un ensayo sobre una película sintética que ya produjo NEX en [Ubuntu ARM64](https://github.com/juanlop159/NEX/actions/runs/50574183579). La revisión utiliza geometría, controles, video y sonido de esa película, con cero evaluaciones nuevas de la red neuronal.

| Control | Perfil 100 |
|---|---|
| ![Sien de Iria en el cuadro 66](measurements/profile/iria-testigo.png) | ![Sombra de Iria en el cuadro 66](measurements/profile/iria-perfil.png) |
| ![Mejilla y barba de Eli en el cuadro 142](measurements/profile/eli-testigo.png) | ![Barba de Eli con filtrado direccional](measurements/profile/eli-perfil.png) |

## Para probar desde una terminal

Se necesitan Go 1.23, Python 3.11, NumPy, Pillow, OpenCV, FFmpeg con H.264 y ALAC y ffprobe. La demo lleva sus materiales en el repositorio. Usa directorios de salida nuevos. Desde la raíz ejecuta

```sh
sh build.sh --scene
./muestra --demo --perfil 100 -o iria
./muestra --demo --perfil 100 --actor eli -o eli
```

Abre `focus.png` y `clip.mp4` en cada directorio. El [selector de NEX](moment.nex) elige el mayor ángulo con los ojos abiertos, conserva el primer empate y mueve los extremos del intervalo para quedarse dentro del plano. En la demo son los cuadros 146–165 y 211–230. Son 20 cuadros y 48,000 muestras por canal de cada personaje. Cada `receipt.json` registra la dirección de la mirada, los programas y los RGB originales previos a H.264.

Para comparar la escena entera con la misma dirección de ojos y comprobar la recuperación

```sh
./ojos --demo -o testigo
./ojos --demo --perfil 100 -o cine --pause 147
cp cine/turn/progress.json pausa.json
./ojos --demo --perfil 100 -o cine --resume
python3 tools/lumen/print_audio.py cine/kit
python3 tools/lumen/print_audio.py cine/kit --verify
```

Abre `testigo/kit/film.mp4` y `cine/kit/film.mp4`. El segundo comando de audio verifica `print.mkv` con mezcla PCM. En Apple silicon usa `exe=bin/nex-darwin-arm64`. En Linux x86-64 usa `exe=bin/nex-linux-amd64`. Para verificar la correspondencia entre las vistas y la película, y para comprobar el efecto en la banda de la barba, ejecuta

```sh
python3 tests/lumen_flag.py "$exe" --jobs testigo cine --checkpoint pausa.json
python3 tests/lumen_moment.py "$exe" --job iria cine/turn tools/lumen/iria/set/scene/control perfil
python3 tests/lumen_moment.py "$exe" --job eli cine/turn tools/lumen/iria/set/scene/control perfil
```

El primer verificador también inyecta datos inválidos en ambos motores. Esos controles producen mensajes de aserción en stderr. Comprueba el código de salida y el JSON final.

### Otra toma de NEX

Con un rodaje de [Toma](TOMA.md), su caché correspondiente y su primer actor, usa por ejemplo

```sh
./muestra set perfil --perfil 40 --frames 12 --cache reparto --mirada escena --pestanas -o prueba
./ojos set --perfil 40 --cache reparto --mirada escena --pestanas -o resultado
```

Agrega `--video` a ambas órdenes para la copia portátil. Elige un nivel entero de 1 a 100. Omite el modificador en la película para conservar la iluminación de entrada. En la vista corta pide entre 1 y 60 cuadros, dentro de la duración del plano seleccionado. Se requiere un giro de al menos 15° con ojos abiertos. La bandera requiere una revisión independiente y es incompatible con `--skin`, `--base` y `--lids-only`. Mantén el nivel al reanudar. Sólo se procesa el reparto dirigido. Con `--respuesta` se incluyen los dos papeles.

## El mecanismo y sus límites

[flag.nex](flag.nex) calcula el lado expuesto, la dirección de la fuente móvil y la reducción de luz según la pose. La entrada empieza después de 6° y llega a su intensidad máxima a los 30°. [flag.py](flag.py) toma normales y longitudes de la proyección antes de mezclar la textura frontal, suaviza la sombra hacia la silueta y protege ojos y boca. El filtro mide variaciones rápidas de luminancia en dos ejes y atenúa la trama predominantemente vertical. La prueba de Eli examina un recorte fijo de 64 × 64 centrado en (493, 293). Mide potencia entre 0.30 y 0.45 ciclos por píxel en X, con 0.03 a 0.15 en Y, relativa a la banda media radial de 0.08 a 0.22. La amplitud media se normaliza por luminancia. Es un caso localizado en el cuadro 142. No se reconstruyen orejas ni mechones ocultos.

En la prueba M4 del 20 de diciembre de 2026, 81 cuadros de Iria y 80 de Eli cambiaron. Los otros 119 quedaron idénticos. La potencia relativa cayó 59.13 % y la amplitud media normalizada conservó 93.25 %. En 30,552,422 píxeles protegidos de los cuadros modificados se detectaron cero cambios de RGB. Las cuatro pistas, los paquetes AAC y el PCM decodificado coincidieron. La revisión del giro no acreditó una mejora del iris.

## Repetir la medición de forma sin una Mac

Los [datos de prueba](measurements/profile/source.json) contienen las huellas de los dos videos y de las cuatro series de observaciones. Los puntos empaquetados corresponden a actores sintéticos. Usa la misma variable `exe` que arriba.

```sh
python3 tests/lumen_flag_review.py "$exe"
python3 tests/lumen_flag_review.py "$exe" --details
python3 tests/lumen_flag_review.py "$exe" --gate
```

La última orden devuelve **3** en la muestra publicada. Hay ocho retrocesos al comparar medias sin redondear. Cada alerta conserva formato, actor, grupo, aumento del error y cuadro más desfavorable. Una ejecución correcta del cálculo en CI sólo indica que la medición es reproducible. Un archivo alterado o un fallo de ejecución es otro error.

El primer plano del control provee una galería fija por personaje. [rasgos.nex](rasgos.nex) escoge la referencia de ángulo más próximo y normaliza el giro en pantalla, posición y tamaño de los puntos. Se comprueban ambos motores con una implementación separada en NumPy. Las medias son distancias de forma a una escala de 100 entre centros oculares. Los 41 giros de Iria y los 32 de Eli están incluidos en sus 60 y 59 cuadros abiertos de regreso. La medición es sensible a la luz y al códec. No demuestra un cambio de identidad de la persona.

| Regreso con giro de al menos 15° | Control | Perfil 100 | Mayor retroceso |
|---|---:|---:|---:|
| Iria RGB | 2.22228 | 2.81302 | 185 |
| Eli RGB | 4.36573 | 4.49640 | 238 |
| Iria H.264 | 2.47809 | 2.97132 | 179 |
| Eli H.264 | 4.70089 | 4.76096 | 231 |

Para una nueva captura local de puntos se necesitan macOS, Vision y Swift. El comando guarda los cuadros decodificados, el observador, sus entradas y las huellas de cada serie en una carpeta nueva. Sin `--capture` vuelve a validar y medir la misma captura.

```sh
python3 tests/lumen_flag_return.py "$exe" testigo cine observaciones --capture
```

## Para un asistente

Con `python3 tests/lumen_flag_tokens.py "$exe"` y tiktoken 0.12.0, `o200k_base`, la orden de la película pasó de 53 a 12 tokens al usar el preset. Las órdenes de Iria y Eli pasaron de 46 a 12 y de 45 a 15. Pedir sólo los retrocesos al reproductor de mediciones costó 138 tokens frente a 1,884 con todos los detalles, sumando la orden y su respuesta. El contexto de la conversación, la vista de imágenes y el tiempo de cómputo quedan fuera del conteo.
