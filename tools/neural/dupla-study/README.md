# Dupla · retratos desde texto con iluminación dirigida

**Beta de investigación.** Estas personas adultas son sintéticas. La pregunta es si podemos cambiar la luz de una segunda foto sin volver a dibujar toda la cara. La señal que más cuesta conservar es la textura alrededor de los ojos. El entorno todavía falla. Un fondo oscuro por sí solo no describe un muelle, una calle ni una estación.

| Objetivo | Inicio de día | Misma trayectoria sin luz dirigida | Luz durante la difusión |
| --- | --- | --- | --- |
| Calle con faroles | ![Inés de día](calle/day.png) | ![Control calle](calle/plain.png) | ![Resultado calle](calle/pair.png) |
| Muelle | ![Eli de día](puerto/day.png) | ![Control muelle](puerto/plain.png) | ![Resultado muelle](puerto/pair.png) |
| Andén | ![Luz de día](estacion/day.png) | ![Control andén](estacion/plain.png) | ![Resultado andén](estacion/pair.png) |

## Para probarlo con un asistente

Usa esta rama en un ejecutor autorizado. Se requiere el repositorio, Go 1.23, Python 3.11, NumPy y Pillow. Para renderizar, prepara [el ejecutor y los cinco archivos verificados](../README.md), con MLX en Apple silicon o PyTorch y safetensors en CPU o CUDA. Los pesos se licencian por separado y pueden vivir fuera del repositorio. La ejecución local no descarga nada. No presupongas que el chat tiene acceso a una terminal, un acelerador o los pesos.

```sh
sh build.sh --scene
./dupla Eli muelle
```

Sin presupuesto devuelve un plan JSON, con los dos textos, semillas, momento de separación y coste. Con autorización y los archivos ya disponibles en `~/nex-sd15-pesos`, elige una orden y un destino nuevo. Para otro directorio añade `--weights RUTA`. El número tras el motor autoriza exactamente esa cantidad de llamadas a U-Net con guía positiva y negativa.

```sh
./dupla Eli muelle -m34 -o toma
./dupla Luz anden -c34 -o andenes
./dupla 'adult man with white hair' 'candlelight at midnight' --side 1 -g34 -o vela
```

`-m` selecciona Metal, `-c` CPU y `-g` CUDA. Se ejecutó la variante Metal en un M4. El flujo de Ubuntu valida CPU sobre su propia revisión cuando hay ejecutor disponible. CUDA sigue sin probar. Asegúrate de tener espacio temporal en el ejecutor y comprueba su capacidad con [probe.py](../probe.py).

Abre `day.png` y `pair.png`. Lee `dupla.json` si necesitas los prompts, tiempos, huellas de los modelos y estados de cada paso. El nombre de la primera salida corresponde al encuadre diurno. Las escenas predefinidas `faroles`, `muelle` y `anden` activan luz lateral. Un texto inglés propio usa la luz del modelo hasta indicar `--side -1` (izquierda del cuadro) o `--side 1` (derecha). `--side 0` apaga esa intervención. NEX admite las descripciones ASCII del tokenizador actual hasta 256 bytes por prompt expandido. `--seeds A B` cambia ambas semillas.

## Comparación con controles

```sh
./dupla Eli muelle --compare -m82 -o puerto
./dupla Luz anden --compare -m82 -o estacion
./dupla 'adult woman, wavy copper hair, a few freckles, grey green eyes, forest green raincoat' faroles --seeds 5957 5581 --compare -m82 -o calle
```

| Evidencia | Segunda foto libre | Solo comparte el inicio | Recibo |
| --- | --- | --- | --- |
| Calle | [Cuerpo entero](calle/free.png) | [Encuadre común](calle/start.png) | [82 llamadas](calle/dupla.json) |
| Muelle | [De espaldas](puerto/free.png) | [Encuadre común](puerto/start.png) | [82 llamadas](puerto/dupla.json) |
| Andén | [Toma libre](estacion/free.png) | [Encuadre común](estacion/start.png) | [82 llamadas](estacion/dupla.json) |

1. El programa [sample.nex](../sample.nex) genera los ruidos y la trayectoria DPM++ 2M. El primer retrato empieza desde ruido. La segunda rama comparte los seis primeros pasos y recibe una perturbación con otra semilla. Esta elección ahorra 6 de 40 llamadas en el par de producción. Las dos fotos están acopladas. Ninguna imagen o cara terminada entra al modelo.
2. [dupla.nex](../dupla.nex) preserva estructura dentro de una elipse fija de retrato. Comunica tanto el estado siguiente como la memoria del solucionador. Resta la media local por canal en una ventana de 13×13 celdas para que la segunda foto pueda responder a otra luz. La intensidad se desvanece. Los pasos 17 a 20 refinan por separado.
3. [dupla_light.nex](../dupla_light.nex) calcula una distribución suave de luz con una clave lateral cálida y sombras frías. Su base de cuatro canales se calibró midiendo la respuesta de TAESD a ruido sintético. El anfitrión [Python](../dupla.py) aplica ocho incrementos entre los pasos 9 y 16 antes de terminar la difusión. Es una aproximación a la respuesta del decodificador. No calcula geometría de la escena, materiales ni lux.
4. La prueba completa suma 20 pasos de día, 20 libres y tres ramas de 14. `start` comparte el encuadre, `plain` añade la transferencia de estructura y `pair` añade la luz. Con `--compare --side 0` se omite el duplicado `plain` y el presupuesto es 68. Los controles cuestan más que la orden normal.

## Qué se midió en el M4

La [medición de Vision](vision.json) alinea los centros oculares y evalúa después nariz y boca. El error medio se expresa en porcentaje de la distancia entre ojos. El índice de mejilla es la mediana de los máximos de correlación en cuatro parches de alta frecuencia. La luma es la media en escala de grises de 8 bits. Ninguna de estas cifras es una probabilidad de identidad.

| Caso | Error solo inicio → transferencia → con luz | Luma día → con luz | Mejilla con luz | Duración con controles |
| --- | --- | --- | --- | --- |
| Calle | 4.2 → 0.4 → 0.8 % | 115 → 53 | 0.527 | 102.8 s |
| Muelle | 2.3 → 1.3 → 1.9 % | 136 → 69 | 0.640 | 95.8 s |
| Andén | 3.1 → 1.2 → 1.2 % | 117 → 54 | 0.850 | 96.7 s |

La mayor correlación de mejilla entre personajes distintos fue 0.466 en seis cruces. Un caso libre no tenía rostro frontal detectable. Las seis ventanas bajo los ojos perdieron correlación al añadir luz. La prueba ciega sobre dos personajes dio **4/10** al conjunto evaluado. Persisten una mancha clara junto al hombro de Eli, una irregularidad en el labio de Inés y pérdida de detalle en los iris. El parecido mejora respecto al inicio compartido, pero estos ejemplos quedan como diagnóstico. Falta probar poses libres, giros, más sujetos y fondos que se reconozcan por sí mismos. Son imágenes estáticas.

## Coste para el asistente

La orden corta de Eli y su [equivalente expandida](tokens.json) reprodujeron los mismos dos PNG y las 20 filas de estados en el M4. Con tiktoken 0.12.0 y `o200k_base`, el texto enviado pasó de 88 a 12 tokens. La salida pasó de 195 a 11 al conservar el detalle en disco. El intercambio completo pasó de 283 a 23 (91.87 % menos). Destino normalizado a `shot`, sin prefijos del sistema ni historial de conversación. La inferencia fue idéntica en esas dos ejecuciones de 34 llamadas. El ahorro de cómputo por compartir seis pasos se mide aparte.

[Prueba reproducible](../../../tests/neural_dupla_tokens.py) con los archivos de texto de ambas salidas. Ejecuta cada orden en una carpeta de salida nueva, captura stdout en `worker.log` y `compact.log`, y stderr en los archivos homónimos `.err`. Luego usa `python3 tests/neural_dupla_tokens.py bin/nex-darwin-arm64 LARGA CORTA worker.log compact.log` con los dos directorios. Los conteos de salida pueden variar al cambiar los tiempos.

## Reproducir las comprobaciones

```sh
exe=bin/nex-darwin-arm64
python3 tests/neural_dupla.py "$exe"
python3 tests/neural_dupla_plan.py "$exe"
python3 tests/neural_dupla_audit.py "$exe" puerto calle estacion
python3 tests/neural_dupla_vision.py tools/neural/dupla-study/{calle,puerto,estacion}
```

Cambia el ejecutable a tu plataforma. El auditor requiere el mismo binario y las fuentes usados para producir los recibos que se auditan. La última orden relee los PNG públicos y las observaciones guardadas sin requerir macOS. Para volver a detectar puntos con Apple Vision, compila [landmarks.swift](../landmarks.swift) y ejecuta el observador con los PNG de cada carpeta, redirigiendo la salida a su propio `obs.jsonl`. La comparación se puede revisar independientemente de la ejecución de los pesos.
