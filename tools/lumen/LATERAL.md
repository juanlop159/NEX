# El giro en el muelle

**Beta experimental, 20 de diciembre de 2026.** Dos personas ficticias se miran en un muelle de noche. Revisa la sien de Vera y la línea de canas de Eli durante la vuelta al primer plano. El cambio de textura está desactivado por defecto. El MP4 con la opción al 100 empeora la medida de forma de Eli.

| Momento | Control | Con textura |
|---|---|---|
| Vera · 3.30 s | [Cuadro 66](measurements/pier/vera-control.png) | [Cuadro 66](measurements/pier/vera-textura.png) |
| Eli · 7.10 s | [Cuadro 142](measurements/pier/eli-control.png) | [Cuadro 142](measurements/pier/eli-textura.png) |

## Desde una terminal de una IA o de una persona

Usa Go 1.23, Python 3.11 con NumPy, Pillow y OpenCV, FFmpeg con libx264, AAC, ALAC, FFV1 y ffprobe. La demo lleva una actuación sintética de Vera y Eli y dos vistas de perfil previamente generadas en Apple silicon. Se edita localmente sin bajar pesos. El recorrido completo necesita espacio para los cuadros y los archivos de salida. Elige carpetas nuevas.

```sh
sh build.sh --scene
./muestra --muelle --lateral 100 -o vera
./muestra --muelle --lateral 100 --actor eli -o eli
./ojos --muelle -o control
./ojos --muelle --lateral 100 -o cine
./fiel cine
./fiel cine --verify
```

Abre `vera/focus.png` y `eli/clip.mp4`. Cada muestra cubre un segundo con sonido. La película está en `cine/kit/film.mp4` y dura 14 s a 20 fps, 704 × 396. `fiel` crea `cine/kit/master.mkv` a partir de los 280 cuadros terminados. Conserva cada píxel RGB de la revisión y las 672 000 muestras estéreo de la mezcla de 48 kHz. La entrega inicial ya estaba comprimida y el máster conserva los defectos heredados. Verifica las huellas de origen y entrega, los tiempos de cada cuadro y el inicio de cada bloque de audio con la precisión del reloj del contenedor. Guarda la salida JSON para asociar esas tres huellas. El manifiesto original queda intacto. Si ya existe el máster, usa `--verify`.

Para interrumpir, sustituye el comando largo de cine por dos llamadas. Cambiar el nivel durante la pausa provoca un rechazo.

```sh
./ojos --muelle --lateral 100 -o cine --pause 79
cp cine/turn/progress.json pausa.json
./ojos --muelle --lateral 100 -o cine --resume
```

Una petición breve para un asistente con terminal puede ser «En NEX ejecuta ./muestra --muelle --lateral 100 --actor eli -o eli. Enséñame el clip y señala dónde se mezclan el pelo y el fondo». El comando de película `./ojos --muelle --lateral 100 -o cine` ocupa 14 tokens frente a los 54 de su expansión con `o200k_base`. Las dos muestras cuestan 14 y 17 frente a 50 y 45. Sólo se cuenta el texto de los comandos. Se puede medir con `python3 tests/lumen_flag_tokens.py "$EXE" --muelle` y tiktoken 0.12.0.

## Uso en otra actuación

```sh
./muestra set lateral --lateral 80 --video --cache cast --actor eli --pestanas --mirada cerca@regreso:65 -o toma
./ojos set --lateral 80 --video --cache cast --actor eli --pestanas --mirada cerca@regreso:65 -o salida
```

Usa una toma nocturna compatible con `ojos` y las placas de esa misma actuación. El directorio de cada órbita necesita su `side.json` y el `side.png` registrado. El nombre del actor debe pertenecer al reparto. El nivel va de 1 a 100. Para el control omite `--lateral`. La revisión funciona con la dirección de mirada, el contraplano y las pestañas. Es incompatible con `--perfil`, `--base`, `--skin` y `--lids-only`.

## Qué cambia

El mapa de profundidad determina qué triángulos se ven. Cada actor conserva su propio mapa. Se descartan pliegues y superficies rasantes, se protegen ojos y boca y se desvanece la contribución entre 10 y 30 grados. El programa [regrain.nex](regrain.nex) usa [img_regrain](../../docs/STUDIO.md) para proyectar el detalle de luminancia. Calcula una media gaussiana del residuo dividida por la cobertura filtrada. Así evita interpretar una zona sin observación como un parche negro. La misma corrección en los tres canales conserva sus diferencias hasta el redondeo. El color, los reflejos oculares y la iluminación móvil siguen a cargo de la actuación. No se ejecuta difusión durante la edición.

Los mecanismos de referencia son la selección de textura según la vista de [Debevec, Yu y Borshukov, 1998](https://www.cs.princeton.edu/courses/archive/spr01/cs598b/papers/debevec98.pdf) y la separación de forma y apariencia de [Riviere y colaboradores, 2020](https://studios.disneyresearch.com/2020/08/14/single-shot-high-quality-facial-geometry-and-skin-appearance-capture/). Aquí la malla y la vista lateral son aproximaciones.

## Medición y límites

En M4 cambiaron 78 cuadros de Vera y 77 de Eli. La comparación PNG encontró cero cambios en 30 033 506 posiciones protegidas de esos cuadros. A 10 grados o menos la imagen permanece idéntica. El cambio absoluto máximo de la luminancia media en la zona tratada fue inferior a 0.37 niveles de 255. La correlación con el detalle de la vista lateral, proyectado por separado con muestreo bilineal, pasó de 0.324 a 0.952 en Vera y de 0.204 a 0.905 en Eli. Desplazar el detalle de referencia 11 píxeles bajó ambas correlaciones por debajo de cero. Es una comprobación de transferencia de textura. El desplazamiento absoluto medio del detalle entre muestras consecutivas en las mismas celdas de textura pasó de 1.70 a 1.58 y de 2.51 a 1.54 respectivamente.

La tabla mide error de forma al regresar del corte a 15 grados o más frente a la primera toma de control en una pose parecida. Menor es mejor. Es una medida de puntos detectados por Vision que puede variar con la luz y la compresión. No demuestra identidad facial.

| Persona | PNG control | PNG lateral | MP4 control | MP4 lateral |
|---|---:|---:|---:|---:|
| Vera | 2.67495 | 2.61817 | 2.78674 | 2.76262 |
| Eli | 4.47029 | 4.45023 | 4.64935 | **4.67013** |

Quedan dos retrocesos de ocho grupos, ambos de Eli en MP4, en el conjunto del regreso y en los giros. El peor cuadro fue el 239. En la revisión ciega de seis apariencias se prefirió el cambio en Vera, Eli, Nai e Inés. Ciro y Luz quedaron empatados. Los cuatro secundarios sólo tuvieron muestras. Sigue visible una cuña clara en la sien de Vera y hay bandas en la barba de Eli. Se exigieron tres preferencias de cuatro en los secundarios y se lograron dos. El resultado sigue en beta.

## Reproducir

Define `EXE=bin/nex-darwin-arm64` en Apple silicon o `EXE=bin/nex-linux-amd64` en Linux x86-64. Para la prueba de reanudación añade `--checkpoint pausa.json` al primer comando.

```sh
python3 tests/lumen_flank.py "$EXE" --jobs control cine
python3 tests/lumen_flank_guard.py "$EXE" control cine
python3 tests/lumen_moment.py "$EXE" --job vera cine/turn tools/lumen/vera/set/scene/control lateral
python3 tests/lumen_flag_review.py "$EXE" --muelle --gate
```

El último comando devuelve **3** mientras haya un retroceso registrado. En ambos motores se repiten las mismas mediciones de [Vision en la Mac](measurements/pier/source.json), incluidas las de la versión comprimida. Para obtener observaciones propias con Swift y Vision en una Mac usa `python3 tests/lumen_flag_return.py "$EXE" control cine observaciones --muelle --capture`. En Linux se puede repetir la actuación, validar las fotos, el reloj y el audio y recalcular el informe con las mediciones guardadas. La verificación del flujo de Ubuntu es independiente de la aprobación visual.
