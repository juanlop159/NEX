# Crea tu primera imagen y tu primer video con NEX

Para reconstruir una reproducción que ya tienes, consulta [SFUMATO.md](SFUMATO.md).

**Atelier · beta pública de código fuente.** Funciona en dos niveles.
Puedes describir una escena con frases admitidas o pedirle a tu IA que programe
una composición nueva. El segundo camino permite inventar otras formas,
mover las piezas por separado y escribir sonido.

[Ver la Mona Lisa](https://github.com/juanlop159/NEX/blob/beta/creator-sfumato/assets/sfumato/lisa-procedural.png) · [Ver La última cena](https://github.com/juanlop159/NEX/blob/beta/creator-sfumato/assets/sfumato/supper-procedural.png) · [Ver el mecanismo en movimiento](https://raw.githubusercontent.com/juanlop159/NEX/beta/creator-sfumato/assets/atelier/mechanism.mp4)

## 1. Copia esto a tu IA

Para ChatGPT, Claude, Gemini, Muse, Duet, Dots o cualquier agente que pueda leer
archivos. La ejecución depende de las herramientas de cada sesión. Adjunta el
kit de desarrollo si tu agente no puede acceder al repositorio.

> Trabaja en una carpeta aislada de tu propio entorno, sin secretos. Usa el
> kit NEX Atelier adjunto o la rama beta/creator-sfumato del repositorio
> https://github.com/juanlop159/NEX y lee tools/portable/ATELIER.md. Si tienes
> terminal compatible, genera un primer PNG a 320 px. Quiero una composición
> nocturna con una hélice de oro grande al centro, una columna de marfil a la
> izquierda y un jarrón de jade a la derecha. Revisa el PNG, la profundidad y
> los objetos visibles. Cambia solo el jade por azul. Entrega ambas imágenes,
> el plan y el código. Si no puedes ejecutar, entrega el programa y los comandos
> e indica qué falta probar.

Un chat que solo produce texto puede escribir NEX. El render necesita acceso
a archivos y ejecución. Guarda el ZIP descomprimido en un directorio nuevo.
Revisa los scripts y el código de terceros. Ni NEX ni Node WASI son una
barrera de seguridad. Usa un contenedor o entorno de confianza. Respeta las
restricciones de cada servicio.

## 2. Abre el kit

Si ya tienes el ZIP, entra en la carpeta que contiene atelier.sh y salta al
paso 3. Para construirlo desde código usa Git y Go 1.23 o posterior en una
terminal POSIX. La descarga inicial requiere conexión. Después puedes
compilar y renderizar sin red, GPU, imágenes, mallas ni modelos externos.

```sh
git clone --depth 1 --branch beta/creator-sfumato https://github.com/juanlop159/NEX.git nex-atelier
cd nex-atelier
git rev-parse HEAD
sh tools/portable/build.sh "$PWD/../mi-kit" atelier
cd ../mi-kit
```

El motor portátil usa Linux x86-64 o ARM64 con permiso de ejecución. También
puede usar Node con WASI Preview 1 en una terminal POSIX. Si el ZIP perdió
los permisos y cuentas con Node, antepón `NEX_ENGINE=wasm` al comando.
La beta no es una distribución firmada. El kit completo se construye
omitiendo el último argumento `atelier` y también incluye David, Orbit e Iris.

## 3. Del prompt al video

Ejecuta desde la carpeta del kit. Cada comando crea un directorio nuevo e
imprime JSON con su nombre. Abre frame_000.png. Conserva prompt.txt,
plan.json y geometry.json. El modo plan solo escribe datos.

```sh
sh atelier.sh plan 320 "Imagen de galería, noche, columna de marfil a la izquierda, hélice de oro al centro grande y jarrón de jade a la derecha"
sh atelier.sh render 320 "Imagen de galería, noche, columna de marfil a la izquierda, hélice de oro al centro grande y jarrón de jade a la derecha"
sh atelier.sh render 320 "Video de galería, noche, columna de marfil a la izquierda, hélice de oro al centro grande y jarrón de jade a la derecha, cámara hacia la derecha"
sh atelier.sh render 640 "Imagen de la Mona Lisa, vestido jade, luz desde la izquierda, atardecer"
sh atelier.sh render 640 "Imagen de La última cena con túnica roja, atardecer"
sh atelier.sh render 320 "An image of the gallery with a large gold ring on the left and a blue vase on the right, night" 29
```

Los videos duran dos segundos a 24 fps. Entrega scene.avi o los 48 PNG con
resonance.wav. La copia MP4 del repositorio se codificó con FFmpeg. Para
repetirlo, desde la carpeta del resultado y solo si ya tienes FFmpeg, usa

```sh
ffmpeg -n -framerate 24 -i frame_%03d.png -i resonance.wav -c:v libx264 -pix_fmt yuv420p -crf 15 -c:a aac -movflags +faststart scene.mp4
```

### Vocabulario del intérprete

| Elección | Español | English |
| --- | --- | --- |
| Salida | imagen, video | image, video |
| Escena | Mona Lisa, última cena, galería | Mona Lisa, Last Supper, gallery |
| Vestuario | vestido jade, rojo o azul en el retrato. Túnica roja o azul en la cena | jade dress, red dress, blue dress, red robe, blue robe |
| Ambiente | noche, atardecer | night, sunset |
| Luz | luz desde la izquierda, luz desde la derecha | light from the left, light from the right |
| Video | cámara hacia la derecha, cámara hacia la izquierda | orbit right, orbit left |
| Formas | esfera, aro, jarrón, columna, cubo, hélice | sphere, ring, vase, column, cube, helix |
| Color | oro, jade, azul, rojo, marfil | gold, jade, blue, red, ivory |
| Posición | a la izquierda, al centro, a la derecha | left, center, right |
| Altura | arriba, a media altura, abajo | high, middle, low |
| Tamaño opcional | chico, grande | small, large |

Para cada objeto, escribe forma, color y posición. Separa objetos con
«y» o «and». Admite hasta nueve posiciones distintas en tres filas y tres
columnas. Usa solo la fila media para el tamaño grande. Elige un ancho
múltiplo de 16 entre 160 y 1280. El último número opcional es una semilla
de 0 a 360 para el paisaje y la textura. La semilla predeterminada es 17.
Las frases desconocidas o contradictorias devuelven un error. Puede haber
oclusiones. Revisa el primer cuadro y mueve o reduce la pieza si se tapa.

## 4. Sal del vocabulario y crea algo propio

Pega este encargo con el kit a una IA que programe.

> Lee lib/atelier.nex y examples/creator/orrery.nex. Escribe otra escena
> en un archivo nuevo mi-escena.nex. Diseña una flor mecánica con doce pétalos
> de jade que se abran alrededor de un centro de oro. Calcula la posición y
> orientación de cada pétalo para cada fotograma. Mantén la cámara quieta.
> Usa el contrato de compose.sh. Primero muestra una prueba de 320 px y luego
> genera 48 cuadros con sonido. Entrega la fuente, el video y los errores.

Prueba primero el mecanismo incluido. La flor de ejemplo está en
[examples/creator/bloom.nex](https://github.com/juanlop159/NEX/blob/beta/creator-sfumato/examples/creator/bloom.nex).
Copia el ejemplo una sola vez en una carpeta nueva o guarda ahí el programa
que escribió tu IA. Revisa el código antes de ejecutarlo.

```sh
sh compose.sh examples/creator/orrery.nex 320 1
sh compose.sh examples/creator/orrery.nex 320 48
test -e mi-escena.nex || cp examples/creator/bloom.nex mi-escena.nex
sh compose.sh mi-escena.nex 320 1
sh compose.sh mi-escena.nex 640 48
```

El lanzador copia el programa y la biblioteca a una carpeta por toma.
Importa `use "../../lib/atelier.nex";` desde el programa. Recibe el ancho
en arg(0) y 1 o 48 en arg(1). Escribe frame_000.png y, para video, hasta
frame_047.png y un WAV estéreo de 48,000 muestras por canal a 24 kHz.
Puedes usar at_score(196,1). La geometría editable vive en la fuente.

### For agents writing new scenes

Build a list with `at_part(scene,kind,x,y,z,rx,ry,rz,roll,yaw,rgb,metal)`.
Use kind 0 for an ellipsoid, 1 for a box, 2 for a ring, 3 for a turned vessel,
4 for a carved head, 5 for a pleated volume and 6 for a cylinder, 8 for a rounded bone, 9 for a neck and 10 for draped cloth. Positions
are relative to the center, Y up, Z toward the camera. At zoom 1 the frame
is two world units high. Angles are degrees. Use at_rgb(r,g,b) with integer
channels from 0 to 255. Metal ranges from 0 to 1. Rebuild the scene at
each time step to animate actual object transforms.

Call `img_atelier(scene,width,height,controls)` with a six-number array
in this order. Camera yaw from −30 to 30, zoom 0.5 through 2, key azimuth
in degrees, night flag, pass and seed. Pass 0 returns color. Pass 1 returns
depth with black background. Pass 2 encodes one-based object IDs as
256 × red + green with blue 255 for foreground. Compare control passes at
the same pose. The color pass uses 2× sampling through 640 px in the provided
programs. Inspect silhouettes, then change one parameter and repeat.

These are original procedural interpretations. The built-in grammar cannot
synthesize arbitrary subjects. The host builds triangles from mathematical
surfaces with a stylized face and procedural landscape. No photographic
fidelity or support inside any particular chat product is implied.
