# Ensayar la mirada durante un giro

Beta para una [toma nocturna ya generada](TOMA.md). La opción habitual de [ojos](OJOS.md) sigue disponible. Si la prioridad es un rostro convincente, empieza por la mirada de escena. La mirada al objetivo todavía puede dejar una zona gris o parecer lateral.

## Prueba sin descargar modelos

Usa esta rama, Go 1.23, Python 3.11 con NumPy, Pillow y OpenCV, FFmpeg con H.264 y ALAC y ffprobe. Desde la raíz, con una carpeta de salida nueva, ejecuta en macOS Apple silicon o Linux x86-64 con terminal y permiso para ejecutar código.

```sh
sh build.sh --scene
./muestra --demo -o pares
```

El ejemplo usa una escena sintética de Iria y Eli, de 14 segundos. Incluye [once archivos verificados](iria/SHA256SUMS) que ocupan 14 MB y proceden de [Ubuntu ARM64](https://github.com/juanlop159/NEX/actions/runs/50574183579). Se comparan dos tratamientos de los párpados, con el mismo giro, la misma mirada al acento de la música y la misma atenuación del reflejo al volver. No requiere pesos, una cuenta o una nueva difusión. Con las dependencias instaladas funciona sin red.

Puedes pedirle esto a tu asistente con terminal.

> Compila NEX con `sh build.sh --scene` y ejecuta `./muestra --demo -o pares`. Revisa primero `pares/ojos.png`. Localiza un parpadeo que delate la animación. Devuelve los dos clips con sonido de ese par y señala el cuadro exacto en `ojos.json`.

![Comparación a resolución original, tres cierres con cinco instantes cada uno](measurements/lash-study/ojos.png)

A la izquierda se ve el control. A la derecha, las pestañas experimentales. Lee de arriba abajo. Cada bloque mantiene un encuadre fijo mientras la cabeza gira. En la toma de ejemplo los bloques corresponden a los cuadros 19, 70 y 170. En `ojos.json`, `focus` indica la carpeta y `tick` el cuadro de la película a 20 fps, empezando por cero. Los extremos derechos e inferiores del recorte son exclusivos. Para juzgar la transición, el resto de la cara y la mezcla abre los clips completos.

[Mediciones del piloto](measurements/lash-study/reuse.json) en Apple M4

- El [programa NEX](blink_sheet.nex) encuadra los cambios RGB antes de comprimir. Los 44 520 píxeles modificados de los 15 pares aparecen en la hoja de 428 × 1208 sin reescalar. Los 120 cuadros de los seis clips suman 33 454 080 píxeles. La hoja omite el resto de la escena y los instantes idénticos.
- La orden de la demo usa 8 tokens de texto con `o200k_base`. La orden explícita usa 28 y el bloque de seis órdenes usa 203 con los cinco saltos de línea o 198 sin ellos. El ejemplo fija la escena y los parámetros. Aquí se excluyen los adjuntos, la conversación y la respuesta.
- La revisión de cierres reutiliza los 45 cuadros abiertos y tres mezclas solo dentro de la misma ejecución. Comprueba la luz de cada gesto, los materiales comunes y las huellas de entrada y salida. Una partitura que cambia la mirada conserva dos cálculos separados.
- En tres ejecuciones alternadas por versión, la mediana del comando explícito bajó de 40.09 a 27.57 s. El pico RSS más alto subió de 258.1 a 262.2 MiB. Los 18 archivos multimedia resultaron idénticos byte por byte. Es una medición en una máquina compartida.

La demo equivale a la orden de abajo usando `tools/lumen/iria/set` y `tools/lumen/iria/cast`. Para cambiar la mirada o elegir otro instante, usa directamente los argumentos de la toma. Para comprobar el origen contra una copia conservada del artefacto 17347416601 usa `python3 tests/lumen_sample.py scene.zip`. Esta comprobación adicional necesita el ZIP original de GitHub.

## Plano y contraplano

Desde la raíz, después de compilar, prueba una dirección para dos personajes. Cada orden escribe en una carpeta nueva.

```sh
./ojos --demo -o duo
./muestra --demo --actor eli -o eli
```

Abre `duo/kit/film.mp4` con audio. Iria acerca la mirada al acento de la música. Al volver a cuadro, cada personaje acerca la mirada con el reflejo de las luces al 65 %. En `eli/ojos.png` puedes localizar los cierres de Eli en los cuadros 126, 226 y 270. Entra en `eli/226/pestanas` para escuchar y ver el segundo que rodea ese cierre. En `duo/kit` también están las fotos y cuatro WAV, incluida la mezcla.

| Iria, cuadro 66 | Eli, cuadro 142 |
|---|---|
| ![Iria mira hacia la derecha bajo luz de calle](measurements/contraplano/iria-066.png) | ![Eli mira hacia la izquierda bajo luz azul](measurements/contraplano/eli-142.png) |

La prueba utiliza la actuación incluida, decodifica el H.264 y vuelve a codificar el resultado. El programa [front.nex](front.nex) elige tres vistas frontales con los ojos abiertos en una misma toma de cada personaje. Usa los cuadros 0, 27 y 48 de Iria y 82, 93 y 104 de Eli. Cada ojo conserva su ajuste de luz y material durante el giro. Los dos personajes comparten el reloj y el sonido. Puedes cambiar la dirección con la versión larga.

```sh
./ojos tools/lumen/iria/set --video --cache tools/lumen/iria/cast --pestanas --mirada cerca@acento,cerca@regreso:65 --respuesta cerca@regreso:65 -o duo
```

`--mirada` dirige al personaje principal o al que elijas con `--actor`. `--respuesta` dirige al otro. Omítela para editar solo uno. El uso de `--base` para ahorrar trabajo se limita a la edición de un personaje a la vez. Para probar la recuperación en otra carpeta usa `./ojos --demo --pause 127 -o ensayo` y después `./ojos --demo --resume -o ensayo`. Mantén la misma versión del código y las entradas. Una instrucción cambiada invalida la reanudación.

[Resultados en Mac M4](measurements/contraplano/duo.json) y [prueba reproducible](../../tests/lumen_dialogue.py)

- Con el mismo nombre de salida, la orden corta ocupa 8 tokens y la larga 49 en `o200k_base`. La comparación cubre el texto de la orden. Omite instalación, conversación, adjuntos, ejecución y respuesta. Las dos órdenes produjeron los mismos 280 cuadros RGB y el mismo MP4 byte por byte.
- Los 147 cuadros de Iria y los 133 de Eli coinciden con sus pases individuales. Los seis fragmentos en `pestanas` coinciden en 120 cuadros RGB previos a la compresión y conservan la mezcla estéreo de cada intervalo. Los clips se codifican por separado.
- Al cambiar solo el regreso de Eli desde una mirada de escena se pudieron reutilizar 266 de los 280 cuadros. Se procesaron los 14 restantes. Es un caso medido con estos gestos.
- Revisa el cierre de Iria en 69–72, la pérdida de contorno junto a la oreja en 66 y las canas estiradas de Eli en 142. La identidad se conserva en los datos de cada actuación. Juzgar el parecido visual requiere ver los planos. La prueba no mide la calidad de un generador de video desde texto.

## Cierres

Pide a un asistente con terminal que compare los parpadeos durante el giro y al regresar al personaje. Para reproducir la prueba con una [toma portátil de Iria y Eli](https://github.com/juanlop159/NEX/actions/runs/50574183579), usa la carpeta de la escena como `set` y la de reparto como `cast`. En una sesión nueva con este código y el entorno de Toma ejecuta lo siguiente.

```sh
sh build.sh --scene
./muestra set cierres --video --cache cast --mirada cerca@acento,cerca@regreso:65 -o pares
```

Abre `pares/70/base` y `pares/70/pestanas`. Cada una contiene una foto, un segundo de video con sonido sin pérdida, la mezcla WAV y un recibo. Compara también 19 y 170, elegidos a partir de la actuación. Un solo comando localizó los tres cierres y produjo los mismos 18 archivos de imagen, video y audio que [seis comandos individuales](measurements/lash-study/cli.json). Medimos 28 frente a 203 tokens de texto con o200k_base contando las órdenes, sin incluir adjuntos, instrucciones ni respuestas. Los recibos documentan las referencias cargadas por cada ruta y pueden diferir.

| Control, cuadro 70 | Opción experimental |
|---|---|
| ![Párpados durante el giro](measurements/lash-study/base.png) | ![Sombra de contacto en el mismo instante](measurements/lash-study/pestanas.png) |

Para imprimir toda la toma con el tratamiento activo usa una carpeta nueva.

```sh
./ojos set --video --cache cast --mirada cerca@acento,cerca@regreso:65 --pestanas -o giro
```

El programa [lash.nex](lash.nex) selecciona una apertura y un cierre de la misma ráfaga y desplaza los dos bordes hasta el contacto. Se necesita un parpadeo completo de hasta cinco cuadros con un cuadro abierto a cada lado en ese plano. El material mide contraste, surco y variación del borde por ojo en coordenadas de la cabeza. Estima la sombra a partir de la luz de la toma. No recupera fibras individuales ni ejecuta otra difusión. Combina con `--lids-only` para preservar también los ojos abiertos del video de entrada. Al reanudar o usar `--base`, mantén la misma opción de pestañas.

En el M4 solo cambiaron 15 de 280 cuadros RGB frente a la misma orden sin la opción. Un observador sintético a ciegas prefirió el nuevo cierre en nueve de nueve pares de recortes de tres personajes. Calificó la calidad ocular en 5.5/10. A Iria le queda un doble arco en el ojo lejano, Inés conserva un borde turquesa durante la apertura y Ciro pierde curvatura al abrir. Los tres actores comparten la trayectoria. No extrapolar a personas reales, otros planos ni a la calidad de un modelo de video.

## Partitura

Para una IA con terminal y una toma nocturna ya generada, pide *anticipa el acento musical y, al regresar al personaje, acerca su mirada a cámara con menos reflejo*. Se necesita el código de esta rama y el [entorno de Toma](TOMA.md). Con los PNG originales omite `--video`. Una escena portátil necesita su película, sus controles, su mezcla y su reparto.

```sh
sh build.sh --scene
./muestra set partitura --video --cache cast --mirada cerca@acento,cerca@regreso:65 -o pares
```

En la toma de Iria y Eli, devuelve `{"at":[57,156],"changed":[19,19],"unet":0}`. Abre `pares/57/escena` y `pares/57/gesto`. Repite con `156`. Cada carpeta tiene `focus.png`, `clip.mp4`, `mix.wav` y `receipt.json`. La foto elige un instante de ojos abiertos cercano al centro, con preferencia por el anterior en caso de empate. El clip conserva todo el intervalo. `changed` cuenta cuadros RGB modificados antes de comprimir.

| Indicación | Efecto |
|---|---|
| `cerca@acento` | El centro de 21 cuadros cae en el acento original a 48 kHz. El primer cambio se adelanta 450 ms y alcanza su meseta 300 ms antes del golpe. |
| `cerca@regreso:65` | Los primeros 21 cuadros de la segunda aparición. Reduce al 65 % la reflexión añadida por las lámparas durante el gesto. Conserva la iluminación de la cara. |
| `camara@156` | Centra 21 cuadros en el 156 y apunta al eje óptico. Puede perder detalle del iris al girar. |
| `cerca@10-30` | Incluye ambos extremos y respeta el parpadeo intermedio. La foto de Iria se toma en el cuadro 17. |

Combina hasta doce gestos ordenados con comas. Pueden compartir el cuadro neutro de un extremo. Cada uno debe durar al menos nueve cuadros dentro del mismo plano del personaje, con ojos abiertos durante parte de la meseta. En los gestos centrados el centro debe estar abierto. Cada par de vistas admite hasta 60 cuadros. Para intervalos más largos usa `ojos` o inspecciona un momento por separado. Un sufijo de 0 a 100 modifica el valor global de `--reflejo` con entrada y salida de cuatro intervalos. El valor vuelve al global al terminar.

Para entregar la película completa puedes calcularla directamente o reutilizar una revisión previa con `--mirada escena` del mismo código y con idénticos parámetros de origen, mezcla, reflejo global y exportación. La segunda opción requiere espacio para una copia de los archivos. Conserva la base hasta terminar la revisión.

```sh
./ojos set --video --cache cast --mirada escena -o base
./ojos set --video --cache cast --base base --mirada cerca@acento,cerca@regreso:65 -o corte --pause 52
./ojos set --video --cache cast --base base --mirada cerca@acento,cerca@regreso:65 -o corte --resume
python3 tools/lumen/print_audio.py corte/kit
python3 tools/lumen/print_audio.py corte/kit --verify
```

Para calcular directamente omite la primera orden y usa una sola llamada a `ojos` sin `--base`, `--pause` ni `--resume`. La salida para revisar es `corte/kit/film.mp4`. El ejemplo modifica 38 de 280 PNG. En Apple M4 la versión directa y la que reutiliza 242 cuadros dieron archivos de imagen y sonido idénticos. En Ciro e Inés la atenuación de luz es difícil de percibir. La mirada parcial conserva mejor el detalle que el movimiento completo en este piloto, con intención todavía ambigua.

El [recuento de texto](measurements/sight-study/score-tokens.json) con o200k_base fue de 46 tokens para la revisión agrupada y 188 para cuatro llamadas con las mismas fotos, clips y pistas. Se cuentan opciones, rutas de ejemplo y respuestas de terminal. Quedan fuera la interpretación del encargo, las imágenes y la facturación. Para repetirlo usa las llamadas del archivo dentro de una carpeta `una` para las cuatro salidas individuales y ejecuta `python3 tests/lumen_score_tokens.py pares una` con tiktoken disponible. Las pruebas sin modelos son `python3 tests/lumen_cues.py "$exe"`, `python3 tests/lumen_score.py "$exe"` y `python3 tests/lumen_moment.py "$exe"`, con `exe` apuntando al binario de escena.

Para la [prueba de continuidad de Iria](measurements/sight-study/score-shape.json) se fijaron 72 cuadros de la primera aparición sin dirigir y cinco personajes de contraste. En los 60 cuadros de ojos abiertos del regreso, la forma de Iria siguió siendo la más próxima en PNG y MP4. Con giro de al menos 15° la distancia media subió de 2.430 a 2.450 en PNG y de 2.527 a 2.535 en MP4. Esta prueba de geometría depende de 34 puntos de Vision. No certifica identidad ni realismo.

Con las [observaciones de Vision](OJOS.md) de ambas películas en sus carpetas `turn`, ejecuta `python3 tests/lumen_return.py "$exe" base/turn corte/turn`. Sin Vision, para comprobar una versión directa y otra con reutilización sobre la toma portátil de Iria usa `python3 tests/lumen_score.py "$exe" --job base/turn directo/turn corte/turn`. La comparación entre equipos conserva [280 huellas RGB adicionales](measurements/sight-study/score.sha256) junto a las 1,120 de las cuatro tomas anteriores.

### Comprobar el color entre equipos

La repetición de [Ubuntu x86-64 en la revisión de cámara](https://github.com/juanlop159/NEX/actions/runs/50582961897) se detuvo por el cuadro 180. En M4 el azul de la posición (294, 184) llega a 40.49999972 antes de redondear. Un ensayo de sensibilidad que subió en una unidad de precisión binaria los valores de entrada a la iluminación de ambos ojos reprodujo la huella RGB de Ubuntu con un cambio de un nivel en ese canal. Esta observación localiza la diferencia, pero no establece qué operación la causó en el otro equipo.

La córnea y la detección de reflejos comparten ahora una tabla para los 256 códigos de entrada. Se conservan la normalización y el exponente de 32 bits. La potencia se evalúa en 64 bits antes de guardar cada entrada en 32 bits. El redondeo final del color permanece igual. La tabla sólo se aplica a códigos enteros de ocho bits. No se añade ningún sesgo al render.

```sh
python3 tests/lumen_linear.py
python3 tests/lumen_eye_trace.py --trace "$exe" set cast traza
python3 tests/lumen_eye_trace.py --compare traza traza-del-otro-equipo
```

La primera orden contrasta todas las entradas con aritmética decimal de 85 dígitos. El informe de la última orden separa las diferencias intermedias del color visible. La validación de las cinco películas requiere igualdad RGB en cada cuadro.

## Para una IA con terminal

Usa el código de esta rama, una carpeta de salida nueva y las dependencias de [Toma](TOMA.md). El ejemplo emplea una escena portátil en `set` con su reparto en `cast`. Con una toma local que conserva los PNG omite `--video`. No hace falta volver a generar el reparto.

```sh
sh build.sh --scene
./ensayo set 156 --video --cache cast -o prueba
python3 tests/lumen_ensayo.py prueba
```

Abre los tres archivos `focus.png` y luego los tres `clip.mp4` en las subcarpetas de `prueba`. Cada clip dura 1.05 s a 20 fps con 50,400 muestras estéreo por canal. Se conserva también `mix.wav`. El archivo `ensayo.json` identifica el control exacto de cada variante. Elige un centro con ambos ojos abiertos y 10 cuadros por cada lado dentro de un solo plano del primer personaje.

| Interlocutor | Entrada tardía, a mitad del gesto | Entrada temprana, dirección plena |
|---|---|---|
| ![Ciro conversando](measurements/sight-study/ciro.png) | ![Ciro en transición](measurements/sight-study/media-ciro.png) | ![Ciro con los ojos muy laterales](measurements/sight-study/camara-ciro.png) |
| ![Iria conversando](measurements/sight-study/iria.png) | ![Iria en transición](measurements/sight-study/media-iria.png) | ![Iria pierde detalle de iris](measurements/sight-study/camara-iria.png) |

Los tres cuadros de cada fila corresponden al mismo instante, el 156. La variante media retrasa la entrada ocho cuadros. En el cuadro 156 alcanza la mitad de la interpolación y en el 158 alcanza la dirección plena. No mantiene una amplitud reducida durante todo el gesto. La revisión por un observador prefirió la transición para Ciro y la escena para Inés e Iria. Evalúa el movimiento antes de elegir.

### Un cambio de atención más corto

Usa `cerca` para desviar la mirada parcialmente hacia el objetivo. Esta variante modera el desplazamiento durante todo el gesto. La cámara y las lámparas se quedan en su sitio. La intención sigue siendo ambigua en algunos rostros. Para una conversación en la que importe el contacto visual revisa los ojos en movimiento.

| Ciro, cuadro 156 | Iria, cuadro 156 |
|---|---|
| ![Cambio parcial de atención de Ciro](measurements/sight-study/cerca-ciro.png) | ![Cambio parcial de atención de Iria](measurements/sight-study/cerca-iria.png) |

```sh
./muestra set 156 --video --cache cast --mirada cerca@146-166 --frames 21 -o parcial
./ojos set --video --cache cast --mirada cerca@146-166 -o gesto
python3 tests/lumen_near.py bin/nex-darwin-arm64
```

En cada cuadro, NEX mide el desplazamiento entre las dos direcciones unitarias de cada ojo, lo convierte a radios de iris mediante el tamaño del globo y toma la mayor distancia `d`. Multiplica la interpolación de ambos ojos por `0.55 / sqrt(0.55² + d²)` antes de normalizar los rayos. El 0.55 es una escala artística experimental, sin interpretación anatómica. La posición aparente también depende de refracción, perspectiva y párpado.

En tres pruebas de 280 cuadros en M4, 261 PNG por película permanecen idénticos a la mirada de escena. Cambian únicamente los cuadros 147–165. El mismo control puede reproducirse con `python3 tests/lumen_near.py bin/nex-darwin-arm64 --job set/scene/control cast escena/turn gesto/turn camara/turn`. Las referencias son dos películas completas con `--mirada escena` y `--mirada camara@146-166`. Se comparan materiales y objetivos numéricos de [Ciro](measurements/sight-study/ciro-near.json), [Inés](measurements/sight-study/ines-near.json) e [Iria](measurements/sight-study/iria-near.json). El recuento de 35 retrocesos que sigue corresponde a la mirada de escena. El cambio parcial requiere una evaluación aparte.

Para aplicar la variante elegida durante toda la película usa el valor de `mirada` que aparece en `ensayo.json`. Por ejemplo, con la entrada tardía y una interrupción deliberada después de 43 cuadros se usa lo siguiente.

```sh
./ojos set --video --cache cast --mirada camara@154-166 -o final --pause 43
./ojos set --video --cache cast --mirada camara@154-166 -o final --resume
python3 tools/lumen/print_audio.py final/kit
python3 tools/lumen/print_audio.py final/kit --verify
```

- `--mirada escena` respeta los objetivos del diálogo y corrige los ejes de luz y cámara. `--mirada camara@146-166` orienta ambos ojos hacia el eje de una cámara ortográfica. Ambos extremos del intervalo conservan la mirada inicial. Se necesitan al menos nueve cuadros, sin corte y con un instante abierto a intensidad plena. La entrada y la salida duran cuatro intervalos cada una.
- `--reflejo 0` apaga solo la reflexión añadida por las dos lámparas. Admite enteros de 0 a 100 con `--mirada`. Es un control de diagnóstico. No cambia la potencia de la iluminación del rostro.
- Para un clip aislado usa `./muestra set 156 --video --cache cast --frames 21 --mirada escena -o vista`. En los tres comandos el control, el reparto y la película de entrada deben corresponder a la misma escena. Una reanudación con otra dirección o reflexión falla.

## Qué se midió

[fixation.nex](fixation.nex) corrige el giro neutro ya aplicado por la malla, invierte la rotación para las dos lámparas y dirige los ojos con una transición de quinto grado. Conserva el material y las sombras de [Ventana](PELICULA.md). La esclerótica revelada usa textura del personaje y luz reflejada del párpado. El cálculo geométrico se comprobó contra una rotación matricial independiente en las dos máquinas de ejecución de NEX. La dirección matemática y la mirada percibida siguen siendo pruebas distintas.

Seis tomas conocidas, cinco personajes sintéticos, misma galería de 72 muestras iniciales por toma, 60 instantes de regreso con ojos abiertos por consulta. Se mide cuál es la forma de ojos, nariz y boca más próxima a la misma pose. La identidad percibida incluye otros rasgos como cabello y textura, fuera de esta prueba.

| Aciertos con el mismo control congelado | Ojos | Ventana | Escena |
|---|---:|---:|---:|
| Regreso, PNG | 344/360 | 351/360 | 347/360 |
| Regreso, MP4 | 351/360 | 351/360 | 353/360 |
| Entre tomas de Nai, PNG | 113/120 | 115/120 | 115/120 |
| Entre tomas de Nai, MP4 | 116/120 | 114/120 | 118/120 |

Quedan siete pérdidas nuevas frente al control contando los dos formatos y las consultas entre tomas. En MP4 las tres son de Luz, cuadros 153, 174 y 184. La dirección estimada por Vision empeoró en 35/48 grupos. En [Iria](measurements/sight-study/iria-transfer.json), fuera de esas seis tomas, se mantienen 60/60 en ambos formatos, con pérdidas en 7/8 grupos de mirada. Los programas de render no reciben lecturas del detector.

El material de [Ubuntu ARM64](https://github.com/juanlop159/NEX/actions/runs/50574183579) de Iria y Eli procede del commit `7f56831`. Las cuatro revisiones se ejecutaron en Apple M4 sobre su mismo MP4. El [flujo de Ubuntu x86-64](../../.github/workflows/lumen-fixation.yml) compara 1,120 fotogramas RGB con las huellas locales mientras GitHub conserve el archivo original. Una ejecución manual sin repetición comprueba los operadores y las mediciones archivadas. El trabajo de conformidad y las alertas visuales se evalúan por separado.

## Repetir sin modelos ni video

Sustituye el ejecutable por `bin/nex-linux-amd64` en Linux x86-64. Las tres órdenes con `--gate` deben comunicar los retrocesos con código 3. Añade `--details` para ver los casos. Si falta una medición o cambian las huellas, la revisión debe fallar.

```sh
exe=bin/nex-darwin-arm64
python3 tests/lumen_fixation.py "$exe"
python3 tests/lumen_shape.py "$exe" --sight --gate
python3 tests/lumen_eyes_review.py "$exe" --sight --gate
python3 tests/lumen_focus.py "$exe" --sight --gate
```

Con `o200k_base` el [informe de forma](measurements/sight-study/rasgos-tokens.json) pasa de 10,210 a 95 tokens, el de [mirada](measurements/sight-tokens.json) de 2,208 a 319 y el [plan de revisión](measurements/sight-study/plan-tokens.json) de 510 a 95. El plan cubre 42 alertas en 22 ventanas. El [ejemplo de ensayo](measurements/sight-study/orden-tokens.json) usa rutas cortas normalizadas y respuestas de terminal, 44 tokens frente a 139 para tres llamadas. Se cuenta texto de entrada y salida. Quedan fuera imágenes, razonamiento, coste de cómputo y facturación de servicios.

[Mediciones por ojo](measurements/sight/) y [controles de cámara y reflejos](measurements/sight-study/). Para repetir la auditoría completa sobre tres salidas reales en el orden escena, escena sin reflejos y cámara temprana usa `python3 tests/lumen_sight.py "$exe" set/scene/control cast escena/turn mate/turn camara/turn`. Con las dos observaciones Vision por película, añade `--observations ojos.json` para guardar datos por ojo. La dirección se expresa en grados y las distancias en píxeles del material neutro de 512 px. El estimador del borde pierde muestras con oclusión. Se informa la cobertura junto a cada promedio.

Referencia para separar la óptica de la córnea y el iris, [Disney Research, High-Quality Capture of Eyes, 2014](https://studios.disneyresearch.com/2014/11/19/high-quality-capture-of-eyes/).
