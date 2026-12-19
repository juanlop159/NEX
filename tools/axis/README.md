# Axis · El último tren

Abre [visor.html](visor.html) desde una copia local de la rama. Las cinco películas funcionan sin red. Salta a **Mandíbula** y alterna entre **Andén** y **Luz fija**. En **Gesto** compara el piano de **Asiente** con **Otro timbre**. El deslizador de fotos permite inspeccionar el movimiento del cuello y descargar un PNG.

[Andén](study/station/film.mp4) · [Asiente](study/station-2/film.mp4) · [Otro timbre](study/station-3/film.mp4) · [Muelle](study/pier/film.mp4) · [Luz fija](study/hold/film.mp4)

![Nai en la estación, cuadro 158](study/hold/frame_158.png)

## Para una IA con acceso a una terminal

Desde la raíz de esta rama, con Go 1.23 compatible, Python 3.11 o compatible, NumPy y Pillow, ensaya el plan sin descargar modelos ni producir archivos. Selecciona el binario que construya tu sistema.

```sh
sh build.sh
NEX=bin/nex-darwin-arm64
# En Ubuntu x86-64 usa NEX=bin/nex-linux-amd64
python3 tools/axis/direct.py 'Nai Eli tren/asiente/pad' --nex "$NEX"
python3 tests/axis_check.py "$NEX" --study
```

El plan devuelve tres tomas y anticipa 25 y 0 cambios visuales. Usa `--verbose` para ver las instrucciones expandidas. Se admite una línea de hasta cuatro tomas encadenadas. La primera usa la [gramática de Orbit](../orbit/read.nex) con dos nombres, un lugar, un desenlace y un instrumento opcionales. Las ediciones se acumulan. Prueba `Nai y Eli se miran en el tren/asiente/pad` o `Luz Nai muelle cuerdas/sostiene`. Las palabras desconocidas interrumpen el plan. Los nombres con pruebas visuales en este estudio son Nai, Eli y Luz.

Para el audio basta el ejecutable y el entorno de planificación. Cada carpeta contiene mezcla estéreo y tres pistas PCM a 48 kHz.

```sh
python3 tools/axis/direct.py 'Nai Eli tren/asiente/pad' --nex "$NEX" --audio --out musica
```

Para imágenes y películas prepara [el entorno neuronal](../neural/README.md) con sus pesos verificados, el tokenizador, OpenCV con Haar y FFmpeg con libx264 y AAC. SD 1.5 tiene términos CreativeML Open RAIL-M y TAESD tiene licencia MIT. Los pesos se obtienen por separado. El entorno que ejecuta el programa aporta el cómputo y el almacenamiento. Un chat sin acceso a ese entorno puede escribir el plan.

```sh
BACKEND=metal
PESOS=/ruta/a/pesos
crear() {
  python3 tools/axis/direct.py --nex "$NEX" --cache cache --weights "$PESOS" --render --backend "$BACKEND" "$@"
}
crear 'Nai Eli tren/asiente/pad' --out station
crear 'Nai Eli tren' --preview 61 158 217 --out fotos --replay
crear 'Luz Nai muelle cuerdas' --out pier --pause-after 45
crear 'Luz Nai muelle cuerdas' --out pier --resume
python3 tools/axis/lamp/hold.py --nex "$NEX" --source station --cache cache --weights "$PESOS" --shot 3 --lamp 61 --out hold
```

Cada toma completa genera 280 PNG, cuatro WAV, AVI, MP4 y recibos. Conserva unos 112 MiB por toma más caché, pesos y temporales. Puedes dirigir `TMPDIR` a un volumen con espacio. El render de una vista nueva puede ejecutar difusión y descartar candidatos. `--replay` exige las vistas ya preparadas. `--still` detiene la articulación añadida y conserva el giro. `--edit station asiente --out otra` dentro de la función crear aplica un cambio a una toma completa de confianza. Reanuda una sola toma pendiente con los mismos parámetros. Los lotes conservan cada destino por separado y deben usar carpetas nuevas. Las ediciones de luz reciben un plano del 1 al 4 y el cuadro donante del mismo actor del 0 al 279. Mantienen el movimiento y el audio. Fijan juntos la fuente, el ambiente y la señal de pupila.

## Qué se midió

- Las vistas de los personajes ficticios y los escenarios vienen de SD 1.5 en un M4 con Metal. La toma usa TAESD, un modelo geométrico aproximado y controles programados. La cabeza, el cuello y el abrigo suman 46 888 triángulos. La cadena de cuello y hombros se integra a 80 Hz. Una comprobación independiente aplica la transformación hacia delante y reconstruye 1 680 rayos de ambos ojos con error menor a 10⁻⁹ distancias interpupilares. La fijación matemática no garantiza una mirada natural en los píxeles.
- Se observaron 840 PNG y 840 cuadros de MP4 en las tres películas con movimiento distinto. Apple Vision detectó una cara con puntos válidos en todos. Hay 18 parpadeos programados. El máximo de apertura en esos instantes fue inferior a la mitad de la mediana vecina en ambas versiones. La proporción depende del detector.
- Se preservó la comparación de textura de mejillas contra tres retratos anteriores. Orbit y Axis acertaron **7 de 8** giros, y Axis sin la articulación adicional acertó 6. El fallo original es Nai en el andén, cuadro 158. Dos repartos adicionales dieron 3 de 4 y 4 de 4 en vistas previas. Luz también falló en el andén en 158. Esta prueba local puede fallar por pose, luz o ubicación de los ojos.
- En una prueba exploratoria se fijó la pose 158 y se intercambiaron cinco señales de luz y pupila en cuatro combinaciones. Se eligió la señal 61 después de observar los resultados. En el tercer plano del andén el parecido con Nai pasó de 27 a 59 aciertos de 65 PNG y de 34 a 56 de 65 cuadros del MP4. Al excluir el cuadro de selección quedaron 34 frente a 55 de 64 en MP4. Se conservan ambas versiones. Hace falta probar esta elección con escenas y personas nuevas. La luz fija pierde el barrido de la fuente. El pelo aún se dobla en la sien y la transición de mandíbula a cuello puede verse estirada.
- Los 50 accesos directos coincidieron con sus cuadros continuos. La pausa preservó 45 cuadros, se rechazó otra música y la reanudación produjo los 235 restantes. El gesto modificó 25 PNG y 67 cuadros tras la compresión intercuadro. El timbre conservó los 280 PNG y los 280 cuadros decodificados. Las tres mezclas independientes coincidieron con los WAV de las películas.
- La reproducción CPU de 280 cuadros en Linux ARM64 dentro de Docker partió de estados privados del M4. Diferencia máxima de 1 sobre 255 y media absoluta de 0,00000983 por canal. Las cuatro pistas fueron idénticas. También se ejecutaron pruebas sobre datos guardados con el binario AMD64 traducido. Sigue pendiente el render desde cero de esta revisión en Ubuntu externo.
- Con `o200k_base` fueron **45 tokens de entrada** frente a 128 en tres comandos o 74 al factorizar una función, con configuración equivalente. La respuesta del lote sumó 77 tokens. Esto mide texto de terminal. La factura del proveedor y los tokens internos quedan fuera del ensayo.

| Toma con vistas preparadas | Segundos | Pico RSS del proceso en MiB | PNG reutilizados |
| --- | ---: | ---: | ---: |
| Andén | 86,83 | 790,4 | 0 |
| Asiente | 30,14 | 790,4 | 255 |
| Otro timbre | 22,54 | 790,4 | 280 |
| Muelle, dos procesos | 17,25 + 91,40 | 593,6 | 45 recuperados |
| Luz fija | 33,98 | 485,0 | 215 |
| Reproducción CPU Linux | 203,29 | 1 234,1 | 0 |

Los tres primeros comparten un proceso y su máximo acumulado. La preparación de las vistas y 25 cuadros de control costó 164,95 s para el andén y 237,40 s para el muelle con estados previos parciales. Los registros MLX de las placas alcanzaron 4 710 717 520 bytes. Son mediciones con trabajo concurrente. El RSS excluye el total del sistema y procesos auxiliares.

## Raster

`img_raster(w,h,vertices,stride,indices)` se ejecuta en el intérprete anfitrión de Go. El destino autocontenido todavía requiere un puerto propio. Pantalla con Y hacia abajo, centros de píxel, rejilla de 1/1024 y aristas superior e izquierda inclusivas. Los índices empiezan en cero. Se omiten triángulos degenerados. Gana la Z mayor y en caso de empate permanece el primer triángulo. La salida lineal por píxel es ID de triángulo desde uno, Z y atributos. Cero indica fondo. Interpolación afín ortográfica.

Máximo de 8192 por lado, 16 777 216 elementos de salida, 8 388 608 números de vértice, 3 145 728 índices y 256 millones de evaluaciones de canal en cajas acotadas. Cada vértice aporta 3 a 18 números incluyendo XYZ. Coordenadas hasta ±100 000 y atributos y Z hasta ±10¹². [El ejemplo](raster.nex) usa bloques de entrada F32 de hasta 4 MiB. [La prueba en NEX](../../tests/studio_raster.nex) incluye oclusión, bordes compartidos y transporte binario.

## Reproducir las comprobaciones

```sh
python3 tests/axis_check.py "$NEX" --probe
python3 tests/axis_hold.py tools/axis/study --decoded
python3 tests/axis_lighting.py --root tools/axis/study --out tools/axis/study/lights
python3 tests/axis_tokens.py
```

El modo `--probe` utiliza FFmpeg y vuelve a medir el tercer plano de ambos MP4 con las observaciones guardadas. El recuento de tokens necesita tiktoken y la codificación indicada. Los [recibos y controles](study/SHA256SUMS) incluyen las fotos seleccionadas. Las imágenes de trabajo completas y los pesos quedan fuera de Git. La transferencia privada para CPU usa el reparto predeterminado y una huella recibida de una fuente confiable.

```sh
ID=$(python3 tests/axis_transfer.py --nex "$NEX" --receipt station/result.json --cache cache --out actor.npz)
# En el entorno CPU con el mismo código y el decodificador verificado
python3 tests/axis_transfer.py --nex "$NEX_CPU" --states actor.npz --sha "$ID" --weights "$PESOS_CPU" --out cpu
```

El primer intento de preparar las vistas agotó el espacio temporal interno. Se recuperó en un SSD. Vision devolvió el error 9 en una lectura del MP4, y la lectura por grupos cubrió todos los cuadros. Se conservan [tres variantes rechazadas](study/rejected). Quedan pendientes pruebas ciegas, diálogos más largos, perfiles completos y comparación directa frente a otros generadores.
