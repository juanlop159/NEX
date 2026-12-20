# Ensayar la mirada durante un giro

Beta para una [toma nocturna ya generada](TOMA.md). La opción habitual de [ojos](OJOS.md) sigue disponible. Si la prioridad es un rostro convincente, empieza por la mirada de escena. La mirada al objetivo todavía puede dejar una zona gris o parecer lateral.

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
