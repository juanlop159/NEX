# Dos miradas · NEX Duet

Dos personas comparten el encuadre durante ocho segundos. Al cambiar la luz, una gira la cabeza. La respuesta llega 17 cuadros más tarde. En el segundo final cambia solo la dirección del personaje de la derecha. En la tercera toma cambian la pareja, el vestuario generado alrededor del rostro, el lugar, la luz y la música.

[Sonrisa](study/smile/film.mp4) · [Duda](study/doubt/film.mp4) · [Jazz](study/jazz/film.mp4) · [Piano y lluvia](smile.m4a) · [Cuerdas](jazz.m4a)

[![Nai y Eli en el taxi](study/smile/frame_106.png)](study/smile/film.mp4)

Descarga esta carpeta y abre **[visor.html](visor.html)**. Pulsa **Respuesta** y alterna los dos finales. Compara los ojos a ciegas y revela qué toma mueve también las mejillas. La elección se queda en tu navegador.

## Para probarlo con una IA

Pega este encargo en ChatGPT, Claude u otro asistente con acceso a una terminal autorizada.

> Abre la beta neural-duet de NEX y lee tools/duet/README.md. Planifica «Nai Eli taxi / duda / Luz Nai jazz cuerdas». Muéstrame las tomas publicadas y compara la respuesta a los 5.30 segundos. Dime dónde puedes ejecutar NEX. Antes de generar verifica el entorno, licencias, cómputo y caché. Si están disponibles y autorizados, entrega las fotos, los videos y las pistas. Lee el resumen salvo que haya un error. Distingue archivos publicados de los que generaste.

Un chat de texto puede preparar el encargo. Para ejecutarlo hace falta un entorno con herramientas. No hay servicio remoto implícito. La beta usa una gramática acotada. Los personajes son adultos ficticios creados desde texto con semillas. La prueba local reutiliza estados neuronales previos de [Casting](../casting/README.md). No requiere cargar fotografías.

### Plan sin pesos

Desde la raíz del checkout usa Go 1.23, Python 3.11, NumPy y Pillow. Selecciona el binario que produjo el build para tu sistema. En el ejemplo se usa macOS ARM64. En Linux x86-64 usa `bin/nex-linux-amd64`.

```sh
sh build.sh
NEX=bin/nex-darwin-arm64
LISTA='Nai Eli taxi / duda / Luz Nai jazz cuerdas'
python3 tools/duet/takes.py "$LISTA" --nex "$NEX" --verbose
python3 tools/duet/scene.py 'Nai and Eli exchange glances in a taxi' --nex "$NEX" --export toma.json
python3 tools/duet/scene.py --job toma.json --nex "$NEX"
python3 tests/duet_check.py "$NEX" --study
```

- Elige dos nombres distintos de Nai, Eli, Luz y Daro. También puedes suministrar una lista compatible con Casting mediante `--cast elenco.json`. El ajuste puede rechazar un rostro. Usa una caché independiente para cada elenco.
- Escribe `Nai y Eli se miran en el taxi`, `Luz Nai jazz` o `Luz and Nai exchange glances in a jazz club`. Agrega, en ese orden, `sonrisa` o `duda` y el instrumento `piano`, `cuerdas` o `pad`. En inglés usa `smile`, `doubt`, `piano`, `pluck` o `pad`.
- Separa hasta ocho tomas con `/`. Un sufijo breve hereda solo la pareja y el lugar. Las opciones omitidas vuelven a sonrisa y piano. La opción `--verbose` incluye la dirección completa. El resumen por defecto conserva los datos extensos en `takes.json` al ejecutar.
- Para una toma, el JSON permite editar la separación, la variante de la semilla, la intensidad, los párpados, el giro y la espera. Los rangos admitidos están en [direction_pair.py](direction_pair.py). Prueba primero el plan. Un giro permitido por el lenguaje puede fallar al proyectar un rostro concreto.

### Producir y editar

El audio se sintetiza en NEX a 48 kHz sin modelos de imagen. Para fotos y video se necesitan OpenCV con Haar, el [entorno de inferencia y los pesos fijados](../neural/README.md) con tokenizador, y un destino nuevo fuera de la caché. Se probó MLX 0.32.2 con Apple M4, opencv-python-headless 4.13.0.92 y la reproducción por CPU con PyTorch en Linux ARM64. FFmpeg con libx264 y AAC permite exportar MP4. La licencia del código es independiente de las condiciones de SD 1.5, CLIP y TAESD. Conserva los pesos y la caché en privado.

```sh
python3 tools/duet/takes.py "$LISTA" --nex "$NEX" --audio --out audio
BACKEND=metal
PESOS="$HOME/nex-sd15-pesos"
python3 tools/neural/probe.py --backend "$BACKEND" --nex "$NEX" --weights "$PESOS"
tomas() {
  python3 tools/duet/takes.py "$LISTA" --nex "$NEX" --render --backend "$BACKEND" \
    --weights "$PESOS" --cache cache "$@"
}
tomas --preview 36 61 106 120 --out fotos
tomas --replay --mp4 --out videos
```

Con caché vacía la primera vista previa puede ser costosa. Genera los retratos, posibles reencuadres, los párpados y un campo de 20 pasos por pareja y ambiente. La vista previa limita los cuadros decodificados. `--replay` prohíbe nuevos muestreos. En el lote completo copia los cuadros cuyos controles y entradas coinciden. Busca `videos/0/film.mp4`, `videos/1/film.mp4` y `videos/2/film.mp4`. Cada carpeta incluye su AVI, PNG, cuatro WAV y recibos.

Para interrumpir deliberadamente el primer video y cambiar la respuesta una vez terminado, conserva la caché del ejemplo.

```sh
toma() {
  local_line="$1"
  local_folder="$2"
  shift 2
  python3 tools/duet/scene.py "$local_line" --nex "$NEX" --render --backend "$BACKEND" \
    --weights "$PESOS" --cache cache --replay --mp4 --out "$local_folder" "$@"
}
toma 'Nai Eli taxi' original --pause-after 39
toma 'Nai Eli taxi' original --resume
toma 'Nai Eli taxi duda' otro --reuse original
```

Solo reanuda una carpeta de trabajo propia. El proceso comprueba el programa, binario, toma, insumos y hashes previos. Rechazó un cuadro modificado, un cambio de encargo al reanudar, un campo alterado, un fondo libre y una pareja distinta. Los hashes sirven para verificar integridad con un origen confiable.

## Qué hace la beta

[read.nex](read.nex) interpreta el encargo, [layout.nex](layout.nex) coloca ambos pares de ojos en una retícula y [beat.nex](beat.nex) dirige dos actuaciones y la cámara. [Soundstage](../soundstage/sound.nex) sintetiza las pistas. Python coordina la inferencia, proyecta dos relieves y calcula la respuesta de la piel y la córnea en luz lineal. SD 1.5 genera un campo común de 768 × 512 que protege las celdas interiores. La última parte del decodificador TAESD se aplica a cada cuadro de 704 × 396. El movimiento procede de curvas programadas. La red no aprendió la transición temporal.

El modelo conserva parte de la luz de los retratos, puede deformar los ojos al mirar de lado y tiene margen de mejora en pelo, sonrisa y barba. Los giros son pequeños y no descubren superficies ocultas. El contacto visual exacto, la identificación biométrica y las preferencias de espectadores siguen sin demostrar. No se ha establecido paridad con plataformas comerciales.

## Evidencia del 19 de diciembre de 2026

- [Criterios previos](study/criterios.md) y [control sin actores](study/free/plate.png). En el taxi se conservaron 1742 y 1686 celdas protegidas. El primer ensayo comprimía la mandíbula y el determinante mínimo cayó a 0.058. Se suavizó el desplazamiento en el contorno. El mínimo de las tres películas quedó en 0.27967 con el mismo límite de 0.12.
- [Observaciones de Vision](study/measures.json). Dos rostros con rasgos en 480/480 PNG y en 480/480 cuadros de MP4. Se redujeron ambas aperturas en los 18 picos de parpadeo. En 24 comparaciones de textura, la referencia del personaje superó a la de su acompañante. Se reutilizaron dos finales de un mismo plano. Las muestras están relacionadas.
- [Comparación](study/diffs.json). Cambiar el gesto de Eli conservó 83 PNG y 53 cuadros decodificados del MP4. En la mitad de Nai cambiaron 47 valores de canal, cada uno un nivel sobre 255. El PCM decodificado de ambos finales coincidió. Los colores y compresión pueden cambiar al exportar de nuevo.
- Se recuperaron los primeros 39 PNG y las 20 consultas directas coincidieron con sus cuadros. El lote repitió los 480 PNG, las 12 fotos, los AVI, los MP4 y las pistas. Linux ARM64 local reprodujo los 160 cuadros del taxi desde estados privados, con 1628 diferencias de canal de un nivel y los cuatro WAV idénticos. Esta reproducción no cubre el muestreo completo en Ubuntu.
- [Tokens](study/tokens.json) con `o200k_base`. Tres órdenes individuales frente al lote, por tipo de entrega. Fotos 167 → 61, videos 146 → 54, audio 101 → 39. Los comandos usan rutas normalizadas. Las tres respuestas breves suman 60 tokens. Las extensas suman 1411 y contienen más información. Se excluyen el diálogo del asistente, envolturas de herramientas e inferencia.
- Los [campos](study/plates.log) tardaron 36.58 s y 36.62 s con el reparto en caché. MLX informó 4710717520 bytes de pico. Las [tomas](study/movies.log) tardaron 45.91, 29.33 y 51.99 s en M4, con interrupción y algunas pruebas concurrentes. La [reproducción Linux](study/linux/smile/cpu.json) duró 94.98 s con 1154297856 bytes de RSS máximo. No son pruebas de velocidad entre lenguajes.

```sh
python3 tests/duet_check.py "$NEX" --probe
python3 tests/duet_measure.py tools/duet/study
python3 tests/duet_tokens.py "$NEX"
```

La primera prueba requiere FFmpeg y ffprobe. La segunda usa las observaciones de Vision guardadas. La tercera requiere tiktoken con su vocabulario. [SHA256SUMS](study/SHA256SUMS) cubre los archivos de estudio. [duet_transfer.py](../../tests/duet_transfer.py) valida el traslado privado de una toma con el mismo código. El [flujo de Ubuntu](../../.github/workflows/neural-duet.yml) solicita desde cero el taxi, una pausa y recuperación con los pesos verificados. El resultado se consulta por commit en Actions.

### Pausar con el reparto inicialmente vacío

La pausa exige una escena que ya se pueda reproducir. El flujo de Ubuntu crea esa escena al pedir cuatro PNG desde texto, con carpetas nuevas. Los cuadros 38 y 39 quedan a los lados del corte de recuperación. Las dos llamadas posteriores deben reutilizar la escena sin ejecutar difusión ni copiar cuadros de otra toma.

```sh
# Desde la raíz, en Linux x86-64 y con los pesos verificados en $PESOS
rodar() {
  python3 tools/duet/scene.py 'Nai Eli taxi' --nex bin/nex-linux-amd64 --render \
    --cache reparto --set taxi --backend cpu --weights "$PESOS" "$@"
}
rodar --out resultado/sample --preview 0 38 39 159
rodar --out resultado/film --mp4 --replay --pause-after 39
cp resultado/film/progress.json resultado/pause.json
rodar --out resultado/film --mp4 --replay --resume
python3 tests/duet_cold.py bin/nex-linux-amd64 resultado taxi --sample resultado/sample
```

La prueba exige que las etapas de los dos actores se hayan muestreado sin caché, que sus pasos y los de la escena sumen el total de la primera orden y que los cuatro PNG coincidan con la película de 160 cuadros. Una prueba con pesos o escenas ya preparados no acredita este caso.
