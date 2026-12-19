# Órbita · Último tren

Nai y Eli coinciden en un andén de noche. Él va a apartar la mirada. Cambia una palabra y la sostiene hasta el final. En el muelle, Nai pasa al contraplano junto a Luz.

[![Eli se vuelve en el andén](study/station/frame_132.png)](study/station/film.mp4)

[Andén](study/station/film.mp4) · [Otro final](study/hold/film.mp4) · [Muelle](study/pier/film.mp4) · [Piano](rail.m4a) · [Cuerdas](pier.m4a)

Para comparar las películas descarga la carpeta completa y abre [visor.html](visor.html). Pulsa **Final** y cambia de toma. En la prueba a ciegas puedes alternar entre el contorno del rostro y las pupilas. Todo se reproduce sin conexión. Hay música y ambiente, sin diálogo.

## Primer encargo para una IA

> Trabaja desde la raíz de NEX en un entorno con terminal. Lee tools/orbit/README.md. Comprueba primero el plan de “Nai y Eli se miran en el andén”. Produce un final donde Eli sostiene la mirada, tres fotos del giro y la música aislada. Respeta la caché, avisa si faltan pesos o cómputo y comprueba los archivos antes de describir el resultado. Si solo puedes escribir texto, entrega la orden para el equipo de ejecución.

Usa Go 1.23, Python 3.11 o compatible, NumPy y Pillow. El plan y las comprobaciones guardadas funcionan sin modelos. Selecciona el ejecutable del sistema que generó el build. El ejemplo usa macOS ARM64. Para Linux x86-64 usa `bin/nex-linux-amd64`.

```sh
sh build.sh
NEX=bin/nex-darwin-arm64
ESCENA='a=Nai Eli tren/b=@a sostiene/f=@a 61 132 158/m=@a music'
python3 tools/orbit/desk.py "$ESCENA" --nex "$NEX"
python3 tools/orbit/scene_turn.py 'Nai y Eli se miran en el andén.' --nex "$NEX" --verbose
python3 tests/orbit_check.py "$NEX" --study
```

- `a` nombra una película de cuatro planos. `@a` recupera esa película dentro de la orden. Cada destino necesita un nombre único en minúsculas. Se admiten hasta seis películas y 16 destinos.
- Usa dos nombres distintos del reparto de Casting. Aquí se probaron Nai, Eli y Luz. Elige `tren` o `muelle`, después `aparta` o `sostiene` y por último `piano`, `cuerdas` o `pad`. También sirve `Nai and Eli exchange glances at the platform`. La gramática rechaza detalles ajenos a [read.nex](read.nex).
- `b=@a sostiene` cambia el final. `b=@a lejos` aleja el punto de fijación. `b=@a cuerdas` conserva todas las instrucciones de imagen y cambia de instrumento. Cada variación admite una instrucción. El destino puede ser el origen de la siguiente.
- `f=@a 61 132 158` extrae PNG numerados desde cero. `m=@a music air accent resonance` copia música, ambiente, acento y mezcla en WAV estéreo a 48 kHz. El selector comprueba los hashes. Para obtener solo fotos o solo música usa directamente `scene_turn.py` como se muestra abajo.

## Renderizar

Usa el [entorno neuronal y los modelos verificados](../neural/README.md) con su tokenizador, OpenCV con Haar y FFmpeg con libx264, AAC y ffprobe. El ejemplo de Metal utiliza MLX. En Linux se usa PyTorch y `BACKEND=cpu`. Guarda los pesos y la caché fuera del repositorio y revisa las condiciones de los modelos. Los scripts de Órbita trabajan con pesos locales. El cómputo depende del equipo disponible para el asistente.

```sh
BACKEND=metal
PESOS="$HOME/nex-sd15-pesos"
TRABAJO=$(mktemp -d)
mkdir "$TRABAJO/cache"
python3 tools/neural/probe.py --backend "$BACKEND" --nex "$NEX" --weights "$PESOS"

# Basta el binario para la síntesis, junto con el entorno Python del plan.
python3 tools/orbit/scene_turn.py 'Nai Eli tren' --nex "$NEX" --audio --out "$TRABAJO/sonido"

# Preparar los personajes y decodificar tres imágenes.
python3 tools/orbit/scene_turn.py 'Nai Eli tren' --nex "$NEX" --backend "$BACKEND" \
  --weights "$PESOS" --cache "$TRABAJO/cache" --render --preview 61 132 158 --out "$TRABAJO/fotos"

# La pareja y el lugar ya están en caché. Se prohíbe difundir de nuevo.
python3 tools/orbit/desk.py "$ESCENA" --nex "$NEX" --backend "$BACKEND" \
  --weights "$PESOS" --cache "$TRABAJO/cache" --replay --out "$TRABAJO/entrega"
```

Para generar directamente con una caché vacía, sustituye `--replay` por `--generate`. Cuenta con el costo de crear todas las vistas y las poses. Una vista previa reduce los cuadros decodificados, pero sigue preparando los dos personajes. Cambiar de modelo, backend o ejecutable puede invalidar las entradas. Utiliza otra caché en ese caso. Los destinos deben ser nuevos.

Busca `entrega/a/film.mp4`, `entrega/b/film.mp4`, `entrega/f/` y `entrega/m/music.wav`. Cada carpeta de película guarda también el AVI, los 280 PNG, cuatro WAV y recibos. El lote del estudio ocupó unos 342 MiB sin modelos. La salida corta resume el trabajo y `book.json` conserva los detalles. Para reanudar una interrupción con las vistas ya preparadas usa la misma orden y destino con `--replay --resume`. Se verifican programa, caché, entradas y medios. Una interrupción durante la preparación de pesos o vistas puede requerir preparar una caché nueva.

## Un ensayo desde texto en otro equipo

Desde la raíz y con `NEX`, `PESOS` y `BACKEND` definidos en el ejecutor, registra el commit y usa una carpeta nueva. El verificador exige todas las etapas sin reutilización previa, la película completa, la música y los cuatro cuadros de control. Añade `--exact` al verificador para exigir además igualdad byte por byte con la salida publicada del M4.

```sh
git rev-parse HEAD
PRUEBA=$(mktemp -d)
mkdir "$PRUEBA/cache"
orbita_prueba() {
  python3 "$@" --nex "$NEX" --cache "$PRUEBA/cache" --weights "$PESOS" \
    --backend "$BACKEND" --out "$PRUEBA/toma"
}
orbita_prueba tools/orbit/desk.py 'a=Nai Eli tren/f=@a 61 132 158 217/m=@a music' --generate
orbita_prueba tests/orbit_cold.py > "$PRUEBA/auditoria.json"
```

## Cómo se hizo

1. [shell.nex](shell.nex) modela 193 anillos de 321 vértices a partir de las proporciones de cada cara. [mesh.py](mesh.py) proyecta la superficie y resuelve las oclusiones por profundidad.
2. [sculpt.py](sculpt.py) genera con SD 1.5 una vista a 32° por personaje y orientación. Son nueve pasos adicionales por vista sobre el estado frontal. La máscara protege el triángulo facial. Se exige igualdad exacta fuera de la zona editable del latente.
3. [focus.nex](focus.nex) controla la anticipación ocular, dos rayos hacia un blanco común, la luz de los vagones y el retardo pupilar. [projector.py](projector.py) combina rasgos neuronales por visibilidad, decodifica con TAESD y aplica foco e iluminación. El movimiento está programado. La reconstrucción de la zona oculta es una hipótesis visual.
4. [desk.py](desk.py) calcula qué instrucciones de imagen coinciden, verifica los archivos antes de reutilizarlos y entrega cada variante por separado. NEX sintetiza el audio de acuerdo con los mismos tiempos. El segundo final conserva los primeros 232 PNG. El cambio de nota empieza en la muestra 576001 de música. Al normalizar la mezcla cambia la ganancia desde el principio. El H.264 recodificado empieza a diferir en el cuadro 202.

## Qué se comprobó

- [Generación completa en Apple M4](study/cold/cold.json) con la caché inicialmente vacía. La orden corta creó dos personajes, un reencuadre, dos poses de párpados, dos fondos y dos vistas laterales. Los 147 pasos U-Net y la entrega completa tomaron 287,94 s de reloj. Las 280 imágenes, cuatro pistas, MP4 y AVI coincidieron por SHA-256 con el ensayo por etapas. El [registro](study/cold/cold.log) informa 1.964.163.072 bytes RSS máximos. El mayor pico de MLX registrado por un proceso fue de 4.710.717.520 bytes. Son medidas distintas y no se suman.
- [Ensayo de iluminación](study/lamps/peaks.json) con el gesto, la cámara y la pupila congelados. Al pasar la lámpara de izquierda a derecha, 15 de 16 máximos de contraste locales se desplazaron hacia la derecha. En el segundo ojo del muelle en el cuadro 132 el detector marcó −2 px. El blanco del ojo, el borde del párpado o un reflejo fuera del área de búsqueda pueden confundirlo. El visor permite ver ambos extremos reales. Esta prueba de sensibilidad tampoco demuestra que la variación sea perceptible en movimiento.

- [Tres películas](study/measure.json) de 14 segundos, 704 × 396 a 20 fps. La observación independiente con Vision encontró una cara con ojos, nariz y boca en 840/840 PNG y 840/840 cuadros tras decodificar. Hay cuadros compartidos entre finales. Las 18 ventanas de parpadeo redujeron la apertura de ambos ojos. La trayectoria ordenada va de −30,94° a +31,04°. La medición de nariz respalda el sentido del giro. El ángulo físico exacto queda sin medir.
- En ocho giros de las dos escenas, las 16 pupilas se desplazaron en el sentido previsto frente al control rígido. Algunas diferencias son subpíxel. La intersección matemática de los rayos se verifica por separado de la impresión de contacto visual.
- La comparación de textura contra tres personajes acertó 7/8 en giros y 12/13 al incluir las otras muestras. En [el cuadro 158](study/station/frame_158.png) Eli gana por 0,328 frente a 0,321 de Nai. El cabello, la piel junto a la sien y la unión de mandíbula y cuello aún se deforman. Las texturas locales no certifican identidad. Los tres ensayos de geometría ocular [quedaron registrados](study/trials.json). Ninguno mejoró ambos indicadores.
- [Metal y CPU](study/compare.json) coincidieron en las cuatro pistas WAV. Al reproducir los estados privados en Docker Linux ARM64 cambiaron 2.289 de 234.178.560 componentes RGB por una unidad. El máximo observado fue de 1.177.554.944 bytes RSS en la ejecución CPU de 154,32 s. Esto mide transferencia y decodificación local. La generación en Ubuntu alojado se registra aparte.
- [Texto para asistentes](study/tokens.json) medido con o200k_base. Para tres películas, 13 fotos y cinco WAV, la orden ocupa 99 tokens frente a 167 factorizando el shell y 231 en llamadas individuales. El resumen ocupa 28 frente a 78 para los tres recibos breves. La comparación cubre el texto de comandos y respuestas de ejemplo. Excluye razonamiento, instalación, mensajes de diagnóstico y costos de cómputo. Otras IA pueden usar otro tokenizador.

### Reproducir las comprobaciones

```sh
python3 tests/orbit_check.py "$NEX" --probe
python3 tests/orbit_measure.py tools/orbit/study --nex "$NEX"
python3 tests/orbit_tokens.py "$NEX"
```

`--probe` añade FFmpeg y ffprobe. El tercer comando requiere tiktoken con o200k_base disponible. Para repetir la detección nativa compila `swiftc -O tools/orbit/observe.swift -o "$TRABAJO/observe"` en macOS y pásale las rutas de los PNG. [orbit_eyes.py](../../tests/orbit_eyes.py) ensaya las cuatro geometrías desde las vistas privadas. [orbit_transfer.py](../../tests/orbit_transfer.py) exporta los estados a una carpeta privada y requiere la huella del índice transmitida por separado. No se incluyen pesos ni latentes. Conservamos los [criterios](study/criterios.md), [pausa](study/pause.json), [registros](study/films.log) y [huellas](study/SHA256SUMS).
