<p align="center"><img src="assets/plate-004.png" alt="LÁMINA 004 — hoja de cuaderno a grafito dibujada por un programa NEX: tres generaciones del compilador semilla que se compila a sí mismo, el ciclo que se cierra y el recolector regulándose" width="100%"></p>

<h1 align="center">NEX</h1>
<p align="center"><b>Programa más allá de los límites.</b></p>
<p align="center"><a href="README.md">English</a> · <a href="LICENSE">Apache 2.0</a> · <a href="https://github.com/juanlop159/NEX/releases">FORGE 0.0.11 — versión de desarrollo</a></p>

[Prueba Cine portátil](tools/acting/CINE.md) para guardar el plan, escuchar la banda y enviar la misma dirección a un ejecutor compatible. La beta no incluye los pesos.

[Recupera la tela al cambiar de fondo](tools/acting/CLOTH.md) con `./plano rodaje -ft -o pelicula`. La beta corrige huecos interiores de una prenda en un retrato compatible.

[Compara los reflejos durante el giro en dos escenarios](tools/acting/CORNEA.md). La diferencia de luz se midió en los píxeles. El jurado ciego declaró empate.

[Prueba el giro de medianoche y la luz del reloj](tools/acting/DIAL.md) con `./plano rodaje -fmr 235956 -o fotos`. La beta conserva la actuación y el sonido. Requiere un reloj compatible o coordenadas explícitas.

[Revisa el primer parpadeo y los giros](tools/acting/FIBER.md) con `./plano rodaje -fm -o fotos`. Selección de ocho cuadros y corrección experimental de la luz entre los rizos.

[Abre el retrato a 16:9](tools/acting/PANORAMA.md) con `./plano rodaje`. Revisa el giro en fotos y exporta con los mismos ojos y audio sin repetir la difusión. Experimental.

[Conserva al protagonista al cambiar de lugar](tools/acting/CONTORNO.md) con `./rueda` y `--cine --contorno`. Comprueba cuánto fondo se ve con `./encuadre rodaje/noche`. Experimental.

[Edita un gesto o cambia la música](tools/acting/AJUSTA.md) con `./ajusta rodaje piano -o musica` después de grabar. Prueba la corrección de iris con `--cine`.

[Genera un retrato nocturno con música](tools/acting/RUEDA.md) en una orden. Prueba el plan sin modelos con `./rueda Luz "der17 alerta izq15 duda frente sonrie cuerdas"`.

[Dirige la mirada, el giro y la música](tools/acting/README.md) con `./dirige "izq14 duda frente sonrie piano"`. Planea sin pesos, pide varias fotos juntas y reutilízalas al terminar el video.

[Del retrato al giro nocturno](tools/lumen/FOCO.md). Prueba `./retrato Eli`, reutiliza la cara y los párpados con `./nocturno` y compara el cambio de enfoque en el mismo fotograma.

[Lumen · beta de imagen, video y sonido](tools/lumen/README.md) incluye un visor local, instrucciones para asistentes y las pruebas con giros de cabeza bajo luz nocturna.

[Termina la actuación con `./actuar set -o cine`](tools/lumen/ACTUAR.md) a partir de una toma local de NEX. Elige entre la mirada original y el contraplano, con movimiento de mandíbula y audio sincronizado.

[Dirige una conversación nocturna](tools/lumen/PUNTO.md) con `./ojos --muelle --contraplano -o cine`. La demo incluye el reparto y el audio. La mirada y la mandíbula siguen en pruebas.

[Prueba el giro nocturno con sonido](tools/lumen/MIRADA.md#prueba-sin-descargar-modelos) en esta beta. Con las dependencias de la guía instaladas, ejecuta `sh build.sh --scene` y `./muestra --demo -o pares`. Abre `pares/ojos.png` y los dos clips de `pares/70`. Se usa una actuación sintética incluida en la rama.

[Dirige a ambos personajes](tools/lumen/MIRADA.md#plano-y-contraplano) con `./ojos --demo -o duo` y abre `duo/kit/film.mp4`. Para revisar el otro ángulo usa `./muestra --demo --actor eli -o eli`.

[Prueba la luz de perfil](tools/lumen/PERFIL.md) con `./muestra --demo --perfil 100 -o giro-demo`. La medición de forma empeoró con esta opción. La demo habitual conserva su luz original.

[Prueba el giro en el muelle](tools/lumen/LATERAL.md) con `./muestra --muelle --lateral 100 -o vera`. Para los dos personajes, ejecuta `./ojos --muelle --lateral 100 -o cine` y `./fiel cine` para conservar los cuadros y el sonido sin pérdida. La película comprimida aún presenta un retroceso de forma.

## Atlas de desarrollo

[![Registro de desarrollo de NEX con evidencia](assets/atlas.png)](ROADMAP.md)

Consulta el [roadmap técnico](ROADMAP.md), el [registro de hitos](roadmap.json) y el [código de la página interactiva](docs/index.html). Los estados representan hitos acotados con evidencia, no un porcentaje de finalización. La página web estará disponible al activar GitHub Pages.

## ¿Qué es NEX?

NEX es un lenguaje de programación experimental de propósito general para desarrollar software, resolver problemas matemáticos y crear experiencias digitales.

**Propósito:** reducir el trabajo necesario para convertir una idea matemática o computacional en software, especialmente cuando números, gráficos, simulación y sonido deben trabajar juntos. NEX explora un mismo lenguaje y ecosistema de bibliotecas con semántica numérica explícita, cálculo reproducible y optimizaciones protegidas por condiciones de validez.

Por ejemplo, un instrumento modelado físicamente puede combinar parámetros de materiales, movimiento y síntesis de sonido en un programa NEX. Hoy son prototipos de investigación, no sustitutos de los motores gráficos o científicos maduros. La meta de diseño es una base temporal compartida y cómputo tipado interoperable entre dominios. La autocompilación es una decisión de ingeniería, no un motivo suficiente para cambiar de lenguaje.

NEX no afirma ser el único lenguaje con estas ideas ni superar a Python, Julia, Rust o C++. Su valor debe demostrarse con programas funcionales, mediciones y limitaciones transparentes.

Fundado por Juan Luis López en 2026. Es de código abierto y continúa en desarrollo.

## Tu primer programa

Guarda este código en `hola.nex`:

<!-- nex-example stdout=¡Hola, NEX! -->
```nex
fn main() {
    print("¡Hola, NEX!");
}
```

Ejecuta:

```sh
nex run hola.nex
```

## Cuatro ejemplos de sintaxis

### Aritmética entera exacta

`i64` hace explícita la precisión entera. La cadena de texto conserva los enteros que están fuera del rango exacto de binary64.

<!-- nex-example stdout=9007199254740994 -->
```nex
fn main() {
    let n = i64("9007199254740993");
    print(n + i64(1));
}
```

Resultado: `9007199254740994`.

### Funciones y control de flujo

<!-- nex-example stdout=3628800 -->
```nex
fn factorial(n) {
    let result = i64(1);
    while n > i64(1) {
        result = result * n;
        n = n - i64(1);
    }
    return result;
}

fn main() {
    print(factorial(i64(10)));
}
```

Resultado: `3628800`. Estos ejemplos se ejecutan en el runtime actual de NEX.

### Tipos que encuentran errores antes de ejecutar

Las anotaciones son opcionales. Donde las hay, el compilador comprueba estructuras, funciones genéricas y contratos `pure`, y señala el archivo y la línea del error en lugar de detenerse a mitad de la ejecución.

<!-- nex-example stdout=11 -->
```nex
struct Vec { x: num, y: num }

pure fn dot(a: Vec, b: Vec) -> num { return a.x*b.x + a.y*b.y; }
pure fn first[T](xs: list[T]) -> T { return xs[0]; }

fn main() {
    let points: list[Vec] = list();
    push(points, Vec(3, 4));
    print(dot(first(points), Vec(x: 1, y: 2)));
}
```

Salida: `11`. Si se escribe `first(points).z`, el compilador lo rechaza con `Vec has no field z`. Los tipos también pueden llevar unidades físicas: `fn kinetic(mass: kg, v: m/s) -> J` se comprueba dimensionalmente y no cuesta nada al ejecutar. Consulta el [sistema de tipos](docs/TYPES.md) y su suite de conformidad.

### Una imagen matemática

Guarda este ejemplo en un directorio junto a `lib/` del repositorio (por ejemplo, `examples/fractal.nex`).

<!-- nex-example png=fractal.png:64:48 -->
```nex
use "../lib/graphics.nex";

fn main() {
    let img = mandelbrot(64, 48, 40, -0.65, 0, 3.1);
    png("fractal.png", 64, 48, img);
}
```

Resultado: una imagen PNG de 64 × 48 del conjunto de Mandelbrot. El cálculo se realiza en la biblioteca NEX; la codificación PNG utiliza actualmente una primitiva del anfitrión.

Más proyectos ejecutables: [movimiento orbital](examples/physics.nex), [modelos físicos de instrumentos](examples/instruments.nex), [red neuronal pequeña](examples/intelligence.nex), [paisaje procedural](examples/aurora.nex).

Los ejemplos anteriores se ejecutan automáticamente en CI. Consulta las [pruebas de documentación](tests/readme_examples.py).

## NEX Lab

El código actual incluye un entorno interactivo: `nex repl`. Prueba expresiones, conserva variables y funciones entre entradas e inspecciona las instrucciones reales del compilador con `:inspect`. Empieza con `:learn`. Consulta la [guía](docs/LAB.md). Necesitas una compilación que incluya Lab; la versión descargable anterior no lo incorpora.

## ¿Qué puedes hacer hoy?

| Capacidad | Ejemplo |
|---|---|
| Matemáticas | Trabajar con enteros exactos de 64 bits y optimizar ciertos bucles matemáticos. |
| Gráficos | Generar imágenes y arte matemático mediante código. |
| Física | Simular movimiento, gravedad y efectos ópticos. |
| Audio | Experimentar con síntesis de sonido y modelos físicos de instrumentos. |
| Aprendizaje automático | Experimentar con redes neuronales pequeñas. |
| Código nativo | Compilar un conjunto limitado de programas a instrucciones ARM64. |
| Paquetes | Resolver versiones, fijar hashes de contenido y empacar archivos reproducibles desde un registro local ([paquetes](docs/PACKAGES.md)). |
| Código más seguro | Tipos, unidades de medida y `match` exhaustivo se comprueban antes de ejecutar ([tipos](docs/TYPES.md)). |

Consulta los [ejemplos](examples/). Son prototipos de investigación, no sustitutos completos de las herramientas especializadas existentes.

## Instalación

Descarga el paquete de tu plataforma y su archivo de verificación desde la [versión 0.0.11](https://github.com/juanlop159/NEX/releases/tag/v0.0.11-preview.1). Hay paquetes para Apple Silicon y Linux x86-64. No necesitas instalar Go para utilizarlos.

En Apple Silicon, después de descargar ambos archivos:

```sh
cd ~/Downloads
shasum -a 256 -c nex-darwin-arm64.tar.gz.sha256 &&
mkdir -p ~/Developer/nex-preview &&
tar -xzf nex-darwin-arm64.tar.gz -C ~/Developer/nex-preview &&
sh ~/Developer/nex-preview/nex/install.sh
```

Continúa únicamente si la verificación y la instalación son correctas.

```sh
export PATH="$HOME/.local/bin:$PATH"
nex version
nex doctor
```

Esta versión experimental no está notarizada por Apple ni firmada para actualizaciones automáticas. Mantén activas las protecciones de seguridad del sistema.

## Arte hecho con NEX

La hoja de la portada, la **LÁMINA 004**, la dibuja a grafito [un programa NEX](art/sketch/sketch.nex): la Fig. 1 dibuja cada byte de tres generaciones del compilador semilla (el centro es su diferencia: cero); la Fig. 2 muestra el ciclo en el que el compilador, la VM y el bytecode del compilador se reconstruyen entre sí; la Fig. 3 grafica una ejecución real del recolector de basura regulándose. Cada cifra se mide de los archivos reales al renderizar, y el programa no usa archivos de imagen ni de fuentes. Consulta las [notas de la lámina](assets/README.md) para reproducirla.

La lámina anterior, **FORGE 002** ([imagen](assets/forge-graphite.svg)), representa las llamadas recursivas de Fibonacci en ocho árboles radiales: 2,296 llamadas y 2,288 conexiones. La lámina de estilo grafito, incluida la textura del papel, el sombreado y la gráfica de profundidad, se genera con un programa NEX. Consulta también [ATLAS 001](assets/atlas.svg), la obra anterior.

```sh
nex run examples/forge.nex
```

Desde la raíz del repositorio se genera `forge.svg`. Consulta el [código fuente](examples/forge.nex) y las [notas de la obra](assets/README.md).

Cada nueva versión debe tener una obra reproducible creada con NEX. Toda anotación técnica debe corresponder a un cálculo, una construcción geométrica o un resultado comprobado. Consulta el [estándar de arte](docs/ARTWORK.md).

## ¿En qué etapa estamos?

NEX ya puede compilar su propio compilador a bytecode (un conjunto de instrucciones portátiles) y generar código máquina ARM64 para un conjunto limitado de programas. La aritmética, el control de flujo, las llamadas a funciones y la recursividad nativos han sido probados en Apple Silicon.

Todavía faltan la autocompilación completamente nativa, la gestión de memoria, los tipos opcionales y de suma, el código nativo tipado, la aceleración por GPU y las actualizaciones firmadas. Los tipos estáticos de estructuras, genéricos y funciones puras ya se comprueban ([sistema de tipos](docs/TYPES.md)). El compilador actual sigue utilizando un entorno de arranque escrito en Go. La rama principal ya genera ejecutables ARM64 completos, incluidas firmas locales ad hoc para Mach-O, sin enlazador estático. La versión descargable puede ir por detrás del código validado. Ejecuta únicamente programas de confianza.

Publicamos pruebas y limitaciones en lugar de afirmar que NEX es más rápido que todos los demás lenguajes.

## Experimentos con ejecutables nativos

El código validado incluye generación directa de Mach-O y ELF para ARM64, firmas locales ad hoc y listas acotadas de enteros. Consulta [ejecutables nativos](docs/NATIVE_IMAGE.md) y [listas nativas](docs/NATIVE_LIST.md). El estudio ANVIL se genera a partir de los bytes reales de un ejecutable; consulta su [reproducción](docs/ANVIL_ART.md).

## Para desarrolladores

Para reconstruir el entorno de arranque actual se necesita Go 1.23+.

```sh
go test ./...
sh build.sh
sh test.sh
```

Documentación técnica disponible en inglés:

- [Plan de desarrollo](ROADMAP.md)
- [Compilación ARM64](docs/NATIVE.md) y [control de flujo](docs/NATIVE_FLOW.md) y [funciones nativas](docs/NATIVE_CALLS.md)
- [Números y precisión](docs/NUMERICS.md)
- [Optimización semántica](docs/SEMANTIC.md)
- [Seguridad de las versiones y actualizaciones](docs/RELEASE.md)
- [Compilador](core/) · [Pruebas](tests/) · [Resultados de compilación](https://github.com/juanlop159/NEX/actions)

## Contribuye

Prueba NEX, reporta errores con ejemplos reproducibles o propón mejoras. Consulta la [guía de contribución](CONTRIBUTING.md) y la [arquitectura y lista de revisión](docs/COMPILER_REVIEW.md). El desarrollo cuenta con asistencia de IA; superar CI y una revisión asistida no equivale a una aprobación humana independiente. Las revisiones externas son bienvenidas.

NEX utiliza la licencia [Apache 2.0](LICENSE). Consulta [NOTICE](NOTICE).
