# Prisma · beta de retratos nocturnos

Abre [visor.html](visor.html) desde la carpeta descargada junto con `study/`. Desliza la división para comparar el mismo gesto. El botón **Revisar** salta al tramo más largo en que la versión anterior conserva la coincidencia de textura y Prisma la pierde. Prueba **Parpadeo** y **Acercar**. El visor incluye resultados desfavorables y las primeras correcciones.

[Inés en el muelle](study/ines/final.mp4) · [Luz en el muelle](study/luz/final.mp4) · [Nai en el andén](study/nai/final.mp4)

## Para pedirle una toma a un asistente

> Usa la rama beta/neural-prism de NEX. Quiero una toma nocturna de Nai y Eli en el andén. Nai asiente y la música sigue la luz. Primero muéstrame cuánto cómputo necesitas. Si tienes un ejecutor autorizado con pesos verificados, dame cuatro fotos y conserva el reparto para el video. Compara el giro y el parpadeo contra la versión original. Entrega los archivos y describe los fallos.

El asistente necesita una terminal capaz de ejecutar el proyecto y acceso al cómputo autorizado. Un chat que solo produce texto puede preparar las instrucciones. El analizador admite el [reparto ficticio](../beacon/cast.json), dos personajes, tren o muelle y las [indicaciones de Faro](../beacon/README.md) en español o inglés. El nombre del comando es `./prism` desde la raíz de esta rama. La versión publicada puede carecer de estas funciones.

Con Go 1.23, Python 3.11 o 3.12 compatible, NumPy y Pillow se puede planear y probar la partitura. Las dos instrucciones de muestra calculan el presupuesto y escriben música, ambiente, acento y mezcla en tres carpetas. No descargan modelos.

```sh
export NEX_NO_UPDATE=1
sh build.sh --scene
./prism 'Nai Eli tren+asiente+pulso/pad/sostiene'
./prism 'Nai Eli tren+asiente+pulso/pad/sostiene' audio score
```

Usa una carpeta de salida nueva. La barra separa versiones acumulativas. El plan devuelve el límite de pasos U-Net, los cuadros nuevos por versión y cuatro muestras. `--scene` activa las operaciones de escena reproducibles del compilador alojado. La compilación ordinaria se conserva.

Para generar imágenes prepara el [entorno neuronal](../neural/README.md) y OpenCV con Haar. Usa los cinco archivos verificados de SD 1.5 y TAESD en `~/nex-sd15-pesos` y FFmpeg con H.264 y AAC para el video. Los pesos tienen licencias propias, CreativeML Open RAIL-M para SD 1.5 y MIT para TAESD. Se distribuyen por separado. El cómputo y el almacenamiento tienen coste.

```sh
./prism 'Nai Eli tren' --fix nai --cpu 0
./prism 'Nai Eli tren' photo fotos --fix nai --cpu 322
./prism 'Nai Eli tren' film pelicula --fix nai --cpu 0 --pause-after 43
./prism 'Nai Eli tren' film pelicula --fix nai --cpu 0 --resume
```

322 es el límite superior con caché vacía para ese reparto y dirección. En la Mac puedes usar `--metal` durante toda la secuencia. El plan `./prism 'Ines Nai muelle cuerdas+pulso' --fix ines --metal 0` reserva como máximo 388 pasos desde cero. El valor cero de foto o película exige reutilización. Conserva el ejecutable, el motor, el código, los pesos y la caché para reanudar. Usa `--weights`, `--cache` (por defecto `reparto`) y `--nex` para cambiar rutas. Mantén esas carpetas separadas de las salidas.

La opción `--fix` elige un solo personaje en una sola toma, sin `--base`. Escribe en la carpeta indicada y puede rechazar la calibración. Al omitirla se usa Faro, con salidas numeradas y hasta cinco versiones. Para el control del ejemplo ejecuta `./prism 'Nai Eli tren' film control --cpu 0` con la misma caché después de las fotos. Elige `--theme reflejo`, `giro` o `gesto` para seleccionar las fotos.

## Qué se ejecutó

Las tres tomas reutilizan retratos y fondos ficticios generados por NEX a partir de texto, sin fotos externas. Los binarios de origen provienen de 397641e. Los recibos identifican el ejecutable de cada toma. Se aprendió una superficie por personaje en 12 pasos y el cierre de ojos en 18. Los 280 cuadros por película se proyectan con geometría aproximada y movimiento programado. No se probó un modelo neuronal de video de extremo a extremo.

[material.nex](material.nex) prepara la señal latente y delimita la cara. [cornea.nex](cornea.nex) mueve un reflejo sobre una córnea esférica según el giro y la lámpara. El anfitrión Python calibra el iris, aplica la sombra del párpado y mezcla la corrección en coordenadas de la superficie. Se conservan la boca, la mandíbula y el exterior de la máscara. El proyecto aún depende del anfitrión para inferencia, proyección y exportación. El siguiente paso de portabilidad es trasladar la mezcla y la máscara al núcleo de NEX con comparación por píxel.

| Toma | Ejecutor | 30 pasos nuevos | Película con pausa | PNG original → Prisma | MP4 original → Prisma | Giro PNG / MP4, antes → después |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Inés | M4 Metal | 38.09 s | 167.24 s | 39 → 40 | 44 → 39 | 2 → 2 / 2 → 2 |
| Luz | M4 Metal | 37.99 s | 160.15 s | 58 → 52 | 49 → 55 | 3 → 3 / 3 → 3 |
| Nai | Linux ARM64 en Docker local | 233.05 s | 316.79 s | 44 → 40 | 52 → 38 | 4 → 3 / 3 → 3 |

Cada tiempo de película suma los dos procesos de render del recibo, sin la espera, las fotos ni la medición. El pico declarado por MLX fue 3.63 GB. El RSS máximo de los procesos de corrección de Nai fue 2.51 GB. Se generaron 43 cuadros, se salió y se reanudó con otros 237 sin difusión adicional. En cada pareja cambiaron 147 PNG, los otros 133 fueron idénticos y se conservaron cuatro WAV. El MP4 con pérdidas puede cambiar otros píxeles.

Se compara la textura de la mejilla con las mismas referencias de partida en los 65 cuadros del tercer plano (146–210) y en cuatro giros (61, 132, 158 y 217). El banco de Nai mantiene tres referencias y los otros dos usan cuatro. Compara cada fila con su propio control. Los cuadros contiguos están correlacionados. Esta prueba no acredita identidad biométrica ni realismo percibido. Los primeros intentos de reemplazo completo cayeron a 8 y 48 aciertos PNG para Inés y Luz. Todavía hay manchas junto a los labios de Inés y cambios en el ojo lejano. Se mantiene la corrección desactivada por defecto.

## Pruebas sin descargar pesos

Desde la raíz, con FFmpeg y ffprobe disponibles, elige el binario de tu plataforma.

```sh
NEX="$PWD/bin/nex-darwin-arm64"
# En Ubuntu x86-64 usa NEX="$PWD/bin/nex-linux-amd64"
python3 tests/prism_rows.py "$NEX"
python3 tests/prism_check.py "$NEX"
python3 tests/prism_study.py "$NEX"
(cd tools/prism/study/nai && "$NEX" run ../../review.nex)
```

El estudio verifica las huellas, la recuperación y las pistas documentadas. Vuelve a decodificar seis MP4 con las observaciones de Apple Vision archivadas. Los PNG completos y WAV se comprobaron en el ejecutor de origen. Se publican sus huellas y una selección de imágenes. [review.nex](review.nex) devuelve el cambio en aciertos, los giros perdidos, observaciones ausentes y la primera racha máxima de pérdidas para cada formato. Un total manipulado provoca un error. Una mejor puntuación global puede ocultar pérdidas en giros individuales.

[Medición de instrucciones](study/tokens.json) con `python3 tests/prism_tokens.py "$NEX" --audio` y tiktoken o200k_base en M4. Para los dos comandos de plan y audio se pasó de 77 a 42 tokens de entrada. Contando las respuestas se pasó de 140 a 105. Los 12 WAV y ambos mensajes fueron idénticos. Se excluyen la conversación, herramientas, imágenes y el coste de inferencia. El resultado depende del tokenizador.

La ejecución Linux ARM64 local reutilizó el reparto. La emulación x86-64 verificó los controles de tres escenas. El [trabajo de Ubuntu](../../.github/workflows/neural-prism.yml) exige empezar desde texto con caché vacía y verifica los recibos de cada etapa. Conserva la prueba estricta del AAC nativo de Axis. El desacuerdo de audio en x86-64 sigue pendiente de resolución.
