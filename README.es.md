<p align="center"><img src="assets/forge-graphite.svg" alt="NEX FORGE 002 — lámina de dibujo técnico de Fibonacci generada con NEX" width="100%"></p>

<h1 align="center">NEX</h1>
<p align="center"><b>Programa más allá de los límites.</b></p>
<p align="center"><a href="README.md">English</a> · <a href="LICENSE">Apache 2.0</a> · <a href="https://github.com/juanlop159/NEX/releases">FORGE 0.0.11 — versión de desarrollo</a></p>

## ¿Qué es NEX?

NEX es un lenguaje de programación experimental de propósito general para desarrollar software, resolver problemas matemáticos y crear experiencias digitales.

La idea es sencilla: escribe qué quieres calcular y permite que el lenguaje encuentre formas más eficientes de hacerlo cuando pueda conservar el resultado.

Fundado por Juan Luis López en 2026. Es de código abierto y continúa en desarrollo.

## Tu primer programa

Guarda este código en `hola.nex`:

```nex
fn main() {
    print("¡Hola, NEX!");
}
```

Ejecuta:

```sh
nex run hola.nex
```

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

La portada de este repositorio, **FORGE 002**, representa las llamadas recursivas de Fibonacci en ocho árboles radiales: 2,296 llamadas y 2,288 conexiones. La lámina de estilo grafito, incluida la textura del papel, el sombreado y la gráfica de profundidad, se genera con un programa NEX. Consulta también [ATLAS 001](assets/atlas.svg), la obra anterior.

```sh
nex run examples/forge.nex
```

Desde la raíz del repositorio se genera `forge.svg`. Consulta el [código fuente](examples/forge.nex) y las [notas de la obra](assets/README.md).

Cada nueva versión debe tener una obra reproducible creada con NEX. Toda anotación técnica debe corresponder a un cálculo, una construcción geométrica o un resultado comprobado. Consulta el [estándar de arte](docs/ARTWORK.md).

## ¿En qué etapa estamos?

NEX ya puede compilar su propio compilador a bytecode (un conjunto de instrucciones portátiles) y generar código máquina ARM64 para un conjunto limitado de programas. La aritmética, el control de flujo, las llamadas a funciones y la recursividad nativos han sido probados en Apple Silicon.

Todavía faltan la autocompilación completamente nativa, la gestión de memoria, el sistema completo de tipos estáticos, la aceleración por GPU y las actualizaciones firmadas. El compilador actual sigue utilizando un entorno de arranque escrito en Go. La rama principal ya genera ejecutables ARM64 completos, incluidas firmas locales ad hoc para Mach-O, sin enlazador estático. La versión descargable puede ir por detrás del código validado. Ejecuta únicamente programas de confianza.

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

Prueba NEX, reporta errores con ejemplos reproducibles o propón mejoras. Las nuevas capacidades deben incluir pruebas y documentación clara.

NEX utiliza la licencia [Apache 2.0](LICENSE). Consulta [NOTICE](NOTICE).
