# Orilla · retrato nocturno, giro y sonido

**Beta experimental** · [Abrir MP4](turn.mp4) · [Cuadro inicial](moon.png) · [Cuadro final](end.png) · [Control anterior](warm.png)

| Sin compensación lunar | Luz lunar | Fin del giro |
|---|---|---|
| ![Puerto de cielo naranja](warm.png) | ![Puerto con cielo azul](moon.png) | ![Giro breve hacia las lanchas](end.png) |

Personajes adultos ficticios desde texto, dos semillas y ruido. Se emplean los pesos verificados SD 1.5 y TAESD. NEX calcula los campos de la escena, la luz, las proyecciones de cabeza, el reloj y la partitura. Python conecta los motores neuronales, OpenCV, los cálculos de transporte y FFmpeg. El resultado es un plano experimental de 1.5 s a 512 × 512 y 16 fps. El mismo modelo de imagen predice cuatro pasos finales por pose. No hay modelo entrenado para video ni entrada de fotos terminadas.

## Para una IA con terminal

Desde la raíz, construye NEX y pide un plan. Sin motor y presupuesto sólo se devuelve JSON. Un asistente sin acceso a la terminal puede preparar la orden, pero no afirmar que generó el video.

```sh
sh build.sh --scene
./orilla Eli muelle -n6
```

Usa el [entorno neuronal](../README.md) con NumPy, Pillow y OpenCV. En Apple silicon se usa MLX. En CPU o CUDA se necesita PyTorch y safetensors. Para el giro se requieren FFmpeg con libx264 y AAC y, para la auditoría, ffprobe. Los pesos, sujetos a su propia licencia, se buscan en `~/nex-sd15-pesos` o en `--weights RUTA`. La orden local no descarga pesos. Usa salidas nuevas.

```sh
# Un retrato nuevo con prefijo reutilizable
./orilla Eli muelle --luna -m36 -o actor
# Girar y crear sonido con el prefijo de ese actor
./orilla Eli muelle -r actor -n6 -m112 -o clip
# O bien producirlo todo en una sola ejecución
./orilla Eli muelle -n6 -m128 -o toma
```

`-n6` equivale a `--luna --cuello --giro 6`. Para la otra dirección usa `-n-6`. Los valores admitidos van de 1 a 14 en ambos sentidos. Expresan grados solicitados a la malla. El ángulo físico observado puede ser diferente. Usa `--giro 6` para el campo original y añade cada control por separado. Hay tres ambientes predefinidos, `muelle`, `faroles` y `anden`. También se admite una descripción corta en inglés ASCII. La localización y el sujeto tienen semillas diferentes. La detección exige un rostro frontal.

El presupuesto es el número exacto de llamadas guiadas a U-Net. Sustituye `-m` por `-c` para CPU o `-g` para CUDA. La cobertura medida aquí corresponde a Metal. La columna de reutilización requiere un prefijo local de confianza con el mismo sujeto, semilla, motor, ejecutable y firmas. Guarda juntos `prefix.f32` (2 MiB) y `prefix.json`, generados en una ejecución sin `-r`. No intercambies modos de carga de pesos al reanudar en CPU. Las firmas de esta versión no cubren ese ajuste.

| Salida | Desde cero | Con prefijo |
|---|---:|---:|
| Foto | 36 | 20 |
| Foto, día y contorno geométrico con `--compare` | 60 | 44 |
| Giro y audio | 128 | 112 |
| Giro, audio y comparación | 152 | 136 |

## Cómo funciona

1. El sujeto aporta 16 pasos sin terminar. Del último predictor se miden los rasgos y una silueta aproximada. Cada celda de 8 × 8 aporta un recuento. [Orilla](../orilla.nex) calcula cuánto ruido conservar del paisaje, cómo proteger los ojos y cuándo liberar la trayectoria.
2. El lugar se genera en otra trayectoria de 20 pasos. Los pasos 1–16 usan el lugar. Los cuatro últimos usan la descripción completa. Se transportan el estado y la historia de predicción. La mezcla desaparece al paso 17.
3. Con `--luna`, [la luz](../orilla_moon.nex) mide colores medios en 64 × 64 y corrige tres veces los cuatro canales de entrada al decodificador. El campo se mantiene fijo durante el giro. El objetivo cromático depende de altura y cobertura. No mide lux ni reconstruye la geometría real del muelle.
4. [La cabeza](../head.nex) proyecta anillos con profundidad. [La extensión cervical](../orilla_neck.py) aproxima el cabello y la mandíbula con un elipsoide. La guía conserva activaciones visibles de 256 × 256. Las zonas ocultas usan la nueva predicción. El [reloj](../orilla_clock.nex) alinea tres notas originales, 3 000 muestras estéreo por cuadro y un final de 72 000 muestras por canal a 48 kHz.

## Qué se midió

El [registro](data.json) publica mediciones y huellas. Cada comparación tiene su propio control.

* En el ensayo de detalle se mantuvieron los 20 estados de escena, 24 proyecciones, 92 predicciones finales, el primer cuadro y el WAV. La correlación mediana de ventanas oculares con la primera pose pasó de 0.823 a 0.954 a la izquierda de pantalla y de 0.896 a 0.977 a la derecha. Se buscó una plantilla de 26 × 14 en un margen de ±32 y ±4 px. Mide conservación de textura. No identifica personas.
* En el ensayo lunar se compararon los mismos 20 estados previos a la iluminación. La mediana Y′ del cielo en (430,108,81,37) pasó de 186 a 78. En el control cálido se pidieron 12 grados y en el lunar 6 con extensión cervical. Cambiaron varias variables. Una ventana de la nariz pasó de 18 a 8 px de desplazamiento. En los ojos se observaron 8 y 6 px en la nueva toma. En una ventana de pelo se observaron 3 px, y 4 en una de barba. Otras zonas bajas permanecen rígidas. La estimación independiente de distancia horizontal entre ojos osciló entre 75.7 y 77.4 px frente a 77.3–86.9 px. El ángulo menor facilita este resultado.
* En el M4, la toma lunar reutilizó 16 pasos previos que habían costado 20.16 s. Sus 112 llamadas nuevas y la entrega tardaron 190.25 s en una máquina compartida. El máximo de MLX fue de 3 638 294 262 bytes. El archivo pasó 24 proyecciones recalculadas, 24 cuadros distintos tras decodificar H.264, la prueba de audio estéreo y ocho controles negativos. No se midió velocidad comparada entre lenguajes.
* La orden de giro abreviada con `-r actor -n6 -m112 -o clip` ocupa 18 tokens frente a 58 con la descripción del actor, ambas semillas, la luz y las opciones explícitas. Los planes resultaron iguales. La cuenta usa tiktoken 0.12.0 con o200k_base sobre las órdenes completas. Excluye la conversación, herramientas, respuestas, precios y el cómputo de inferencia. La reutilización ahorra 16 de 36 llamadas para otra foto o 16 de 128 para otro video.

Una ejecución nueva desde ruido y con los controles de día y geometría tardó 93.39 s para 60 llamadas. Coincidieron byte por byte el prefijo de 2 MiB, el retrato de día anterior y el primer cuadro nocturno del video. Un segundo dictamen a ciegas de cuatro capturas por toma dio 6/10 a la nocturna y 4/10 al control cálido con cobertura del 40 %. La ventana de 19 × 15 centrada en (291,336) no se desplazó. El dictamen de capturas no juzga la fluidez ni el audio.

## Dónde falla

La transición del cielo a la oreja conserva una banda y los párpados se ven rígidos. El plano sigue pareciendo un retrato de estudio. El giro corto aún puede leerse como un deslizamiento. [Luz en el andén](rail.png) mantiene un halo junto al pelo. La prueba de Nai en el andén se detuvo al paso 16 por ausencia de detección frontal. Los resultados no acreditan identidad entre poses extremas, calidad cinematográfica, equivalencia con servicios comerciales ni funcionamiento del recorrido completo en Linux.

## Verificación

Usa el ejecutable de tu plataforma y el mismo código que generó cada recibo. Verifica el prefijo únicamente desde una fuente confiable. Los controles de integridad no autentican un paquete de terceros. En la toma publicada se verificaron cinco activos de modelo y tokenizador. Las versiones previas a la iluminación lunar pertenecen al control histórico de esta rama.

```sh
EXE=bin/nex-darwin-arm64
python3 tests/neural_orilla_plan.py "$EXE"
python3 tests/neural_orilla_replay.py "$EXE"
python3 tests/neural_orilla_neck.py "$EXE"
python3 tests/neural_orilla_moon.py "$EXE"
python3 tests/neural_orilla_edges.py --self-test
python3 tests/neural_orilla_audit.py "$EXE" clip 112 --reuse actor
python3 tests/neural_orilla_turn.py clip --nex "$EXE"
# Opcional, con tiktoken y la codificación disponible
python3 tests/neural_orilla_tokens.py
```

Las comparaciones de ventanas están en [eyes](../../../tests/neural_orilla_eyes.py) y [regions](../../../tests/neural_orilla_regions.py). Exigen las carpetas completas de los respectivos ensayos. La [prueba de Ubuntu](../../../.github/workflows/neural-orilla.yml) debe generar de nuevo los archivos, comparar los PNG y verificar el resultado en CPU.
