# Faceta · textura de la piel durante un giro

**Beta experimental** · [Eli en el muelle](muelle.mp4) · [Luz en el andén](anden.mp4) · [Datos de las siete variantes](mediciones.json)

| Control de Vigía | Faceta, mismo cuadro al girar |
|---|---|
| ![Eli 041 antes](eli-base.png) | ![Eli 041 con Faceta](eli.png) |
| ![Luz 051 antes](luz-base.png) | ![Luz 051 con Faceta](luz.png) |

Dos personajes adultos ficticios, dos tomas de 4 s a 512 × 512 y 20 fps, con una campana estéreo a 48 kHz. La receta parte de texto y de los pesos locales de SD 1.5 y TAESD. La segunda toma usa otra identidad. El estudio mide continuidad dentro de cada plano. Falta evaluar identidades nuevas, cambios de escena, giros de perfil y secuencias largas.

## Para una IA con terminal

> Desde la raíz de NEX, consulta el plan breve de Vigía. Genera la toma nocturna de Eli en el muelle con Faceta y conserva la toma previa a la luz. Valida los dos MP4 y su audio. Devuelve las rutas y las llamadas U-Net que realmente usaste. Para otra actuación del mismo personaje y fondo vuelve a usar el banco.

Se necesita una copia de esta rama compilada con `sh build.sh --scene` o el [kit de cine](../../acting/CINE.md) de esta revisión, Python 3.11, NumPy, Pillow, OpenCV y FFmpeg con libx264, AAC y ffprobe. Sigue la [preparación neuronal](../README.md) para MLX en Apple silicon o PyTorch y safetensors en CPU. El kit se distribuye sin pesos. Usa los archivos verificados en `~/nex-sd15-pesos` o añade `--weights DIRECTORIO`. Los modelos conservan sus licencias propias. Elige destinos nuevos fuera del kit.

```sh
# Plan sin muestreo
./vigia Eli muelle -nq

# Toma nueva, seguida del acabado y de la comprobación de ambos pases
./vigia Eli muelle -n -m70 -o ../clip
python3 tests/neural_faceta_session.py bin/nex-darwin-arm64 --session ../clip

# Cuatro fotogramas con detalle antes de la iluminación
./vigia -k ../clip/take -d -m0 -f0,12,41,79 -o ../muestra

# Nueva interpretación del mismo banco
./vigia -k ../clip/take -n -y-6 -t16 -m0 -o ../otra

# Receta de la segunda persona
./vigia "Luz en el andén oye una campana a la izquierda y vuelve tarde" --seed 5957 -n -m70 -o ../luz
```

Los vídeos quedan en `take/film.mp4` y `night/film.mp4`. Con `-k`, pasa también `--bank ../clip/take` a la auditoría. Conserva juntos banco, motor y binario. Para CPU sustituye `-m70` y `-m0` por `-c70` y `-c0` y usa el binario correspondiente. [La prueba para Ubuntu ARM](../../../.github/workflows/neural-faceta.yml) utiliza un kit aislado. Un plan o un kit verificado por sí solo no acredita que ya pasó la generación.

Para el caso con salida `clip` medimos 14 tokens de entrada con `./vigia Eli muelle -n -m70 -o clip`, frente a 36 al pedir los mismos dos pases por separado con `./vigia Eli muelle -d -m70 -o clip/take && ./faro clip/take --rim clip/take -s -1 -o clip/night`. En la segunda forma el directorio padre debe existir. Medición con o200k_base y tiktoken 0.12.0, reproducible con `python3 tests/neural_faceta_session.py bin/nex-darwin-arm64 --tokens`. Solo incluye esas cadenas. El coste de inferencia, el diálogo y las llamadas a herramientas se contabilizan aparte.

## Qué cambió

- `-d` registra las activaciones de la superficie a resolución nativa antes de la última convolución aprendida de TAESD. NEX genera 1,025 fases de muestreo, la región facial protegida y el control de visibilidad. La proyección de luminancia ayuda a estimar el desplazamiento. La textura proviene de las activaciones de la pose frontal. El cálculo conserva la curvatura del campo de giro e interpola la corrección local, con menor peso para los extremos de cada ventana.
- `-n` añade el acabado de Faro a la toma detallada. Una máscara verificada permite suavizar un segundo contorno neutro junto a la piel usando fondo cercano reflejado. Este paso opera en RGB con cámara estática. Puede repetir textura, por lo que se abstiene si falta evidencia. La corrección del borde actuó en Eli y se abstuvo en los 80 cuadros de Luz.
- Sin esas opciones se conserva el camino previo de [Vigía](../vigia-study/README.md). Cada banco contiene seis latentes. Repetir una toma desde ese banco requiere el decodificador y trabajo de cálculo, con cero evaluaciones nuevas de U-Net.

## Qué pasó en la Mac M4

Los controles corresponden al commit `2e3b2ab`. Ésta es la variante 7 en `5d3a7b1`. La prueba H3 compara gradientes horizontales de la frente en una ventana de 24 × 20. Una relación de 1 indica que se conserva la magnitud del detalle inicial. La correlación y el error de desplazamiento buscan detectar ruido o un parche congelado. Las ventanas se eligieron antes del barrido. Estos dos casos son de desarrollo.

| Escena y pase | Detalle en el giro, antes → después | Cuadros en movimiento dentro de banda | Máxima divergencia de seguimiento | H3 completo |
|---|---|---|---|---|
| Eli antes de Faro | 0.898 → 1.006 | 69.6 % → 100 % | 0.216 px | Pasa |
| Luz antes de Faro | 0.826 → 0.975 | 16.7 % → 100 % | 0.370 px | Pasa |
| Eli con Faro | 0.900 → 0.991 | 100 % → 100 % | 1.325 px | Falla |
| Luz con Faro | 0.823 → 0.971 | 18.8 % → 100 % | 0.575 px | Falla |

La banda es (0.90, 1.10] y la divergencia máxima permitida es 0.5 px. Con Faro fallan también la fidelidad mínima y la estabilidad en reposo. El control iluminado de Eli pierde confianza en el cuadro 022. El diagnóstico adicional de fotometría fija la trayectoria del control sin iluminar. En Eli, la luz por sí sola mueve la estimación hasta 1.84 px en el control y 0.60 px en Faceta. Las decisiones H3 de la tabla conservan la prueba original. Para reproducirla usa `python3 tests/neural_faceta_texture.py CONTROL CANDIDATO --actor eli` o `--actor luz` y consulta el campo `passed` del JSON.

En la zona junto a la oreja de Eli, la diferencia absoluta media RGB respecto al agua vecina bajó de 44.87 a 6.77 sobre 255. El máximo entre cuadros consecutivos subió de 0.019 a 0.022. Las ventanas fijas de los ojos coincidieron con los controles en los 329,760 píxeles comparados entre ambos actores y ambos pases. Esto mide aislamiento de la intervención. La anatomía, la mirada y el parecido requieren evaluación adicional. Los registros de movimiento heredados de Vigía usan puntos calibrados para Eli. Para Luz se usan sus propias ventanas H3 y oculares.

El kit limpio de macOS arm64 generó Eli desde texto en 179.68 s de pared, con 70 evaluaciones U-Net y una huella máxima de 4.07 GB según `time -l`. La repetición con banco tardó 49.58 s y usó cero evaluaciones U-Net. Coincidieron byte por byte los 160 PNG, los dos WAV y los dos MP4, además de las poses. Son mediciones individuales con distinta carga de la máquina.

Un jurado independiente eligió Faceta en ambos pares tras comparar a ciegas 30 cuadros fijos. Su nota visual parcial fue 7/10, con cobertura del 70 %. Observó mejor continuidad del fondo junto a la oreja de Eli y más textura sobre la ceja de Luz. Persisten un trazo fino bajo el lóbulo y pérdida de pestañas al cierre. El jurado no evaluó la reproducción continua ni el sonido.
