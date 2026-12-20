# Una toma nocturna con foto, video y audio

Después de rodar puedes [revisar párpados e iris y comprobar la mirada por ojo](OJOS.md) sin repetir la inferencia.

Para revisar un segundo con sonido, usa `./muestra set giro -o foco`. La [guía de recortes y luces](EMISOR.md) explica cómo seleccionar un parpadeo, el acento musical o un cuadro exacto.

Para un asistente con terminal en un ejecutor autorizado. La persona puede pedir *«Nai ve a Eli en el andén de noche. Quiero el giro, la música y cuatro fotos»*. El asistente traduce el pedido a [la gramática breve de Faro](../beacon/README.md). La interfaz admite dos personas y los ambientes de tren y muelle. El movimiento usa retratos neuronales y geometría aproximada.

Prepara Go 1.23, Python 3.11, NumPy, Pillow, OpenCV con Haar, FFmpeg con H.264 y AAC y ffprobe. Consulta [los pesos verificados, sus licencias y los motores de inferencia](../neural/README.md) para el rodaje. Consulta el plan desde la raíz del repositorio.

```sh
sh build.sh --scene
./toma 'Nai Eli tren'
```

Esta consulta calcula el plan sin descargar modelos ni iniciar difusión. Con el reparto vacío devuelve `{"pair":["nai","eli"],"frames":280,"max_unet":292}`. El máximo cuenta pasos U-Net. El tiempo, la memoria y el costo del ejecutor se miden aparte. Con presupuesto autorizado y los pesos en `~/nex-sd15-pesos`, usa CPU con PyTorch o, en Apple silicon con MLX, cambia `--cpu` por `--metal`.

```sh
./toma 'Nai Eli tren' --cpu 292 -o set
```

Abre **`set/kit/film.mp4`**. El kit incluye cuatro PNG a 704 × 396, el ambiente, la música, el acento y la mezcla estéreo a 48 kHz en WAV. El manifiesto registra las huellas, el tiempo de cada foto y la posición del acento. Con `--master` se añade un MKV FFV1 con PCM. La respuesta JSON indica el número de archivos multimedia y el total de pasos U-Net registrado en el control, incluidos los previos a una pausa. Un paso de difusión fallido antes de crear el control puede quedar fuera del total.

El comando encadena `./lumen`, `./noche` y `./entrega`. Conserva tres secuencias de 280 cuadros a 20 fps y sus películas en `set/scene/control`, `set/scene/final` y `set/turn`. Reserva varios GB. Elige una carpeta de salida nueva y separada del reparto y los pesos. La caché predeterminada es `reparto`. Las opciones `--cache`, `--weights` y `--nex` permiten rutas explícitas. Con `--cpu 0` exige un reparto CPU reutilizable. Aun así hace falta el decodificador TAESD. Un plan con presupuesto cero sigue sujeto a la comprobación completa de cada material durante el rodaje.

## Pausa y recuperación

```sh
./toma 'Nai Eli tren' --cpu 292 -o otra --pause 43
./toma 'Nai Eli tren' --cpu 292 -o otra --resume
```

La pausa ocurre tras 43 cuadros **del pase nocturno**, una vez terminados el control y Lumen. Conserva el ejecutable, los programas, el reparto, los pesos y los argumentos originales. Al reanudar hace falta la caché completa y un estado recuperable. La toma se detiene si cambia el pedido o ya existe el kit. Para intentar otro reparto usa una nueva carpeta de salida.

Para un personaje ficticio nuevo, pide primero un plan como `./toma 'Ciro Nai muelle cuerdas+pulso' --new 'adult man with hazel eyes and short black hair' --seed 6431`. La descripción corresponde al primer nombre. Usa hasta 98 caracteres ASCII en inglés. La calibración puede rechazar al personaje.

## Auditoría

```sh
python3 tests/toma_check.py bin/nex-linux-amd64
python3 tests/toma_check.py bin/nex-linux-amd64 --job set
python3 tests/toma_tokens.py 'Nai Eli tren' --cpu 0 --cache reparto -o comparacion
```

Ajusta el ejecutable y el motor al equipo. La primera prueba ejecuta planes y rechazos reales y simula únicamente el diálogo interno de las etapas. La segunda también revisa la toma terminada. La tercera necesita `tiktoken` y el vocabulario `o200k_base` disponible. Ejecuta **dos rodajes completos con el mismo reparto en caché**. Compara el plan y los tres comandos separados contra el plan y una sola orden. Cuenta cada orden y por separado la salida estándar y los diagnósticos, sin los saltos de línea finales. Ambos usan los mismos alias de rutas. Exige coincidencia byte a byte de los archivos entregados y de los 840 PNG intermedios. Conserva ambos rodajes y emite el desglose en JSON. Quedan fuera la conversación, la preparación del ejecutor y el costo del cómputo.

## Qué se midió en la beta

La [ejecución en Ubuntu](https://github.com/juanlop159/NEX/actions/runs/50559910687) usa el motor de `7c6fa2c`. La verificación de la entrega y la calidad visual se evalúan por separado. En Apple M4 con reparto vacío, Vera y Eli consumieron 154 pasos U-Net registrados, incluidos los intentos de calibración. Se preservaron los primeros 43 PNG al reanudar y se comprobaron los 840 PNG y los diez archivos de entrega con máster.

Con Ciro y Nai ya preparados, dos rodajes en Metal produjeron los mismos nueve medios y los mismos 840 PNG. En esta única prueba, `o200k_base` contabilizó 199 tokens por etapas y 150 con `./toma` al incluir el plan. Solo para rodar, 133 y 84. Cada ruta incluye 20 tokens de advertencias. Hubo actividad de disco concurrente y los tiempos fueron 190,15 y 294,86 segundos respectivamente. El ahorro medido corresponde al texto de la terminal. El número de pasos U-Net fue cero en ambos rodajes. Para recalcular los totales de la [transcripción](measurements/comparison.json) con tiktoken 0.12.0, sin ejecutar su contenido, usa

```sh
python3 tests/toma_recount.py tools/lumen/measurements/comparison.json
```

### Pupilas durante el giro

[El programa NEX](pupils.nex) separa ojo y giro para que una mejora de un lado no oculte un fallo del otro. Los [datos de prueba](measurements/pupils/) contienen distancias con signo en milésimas de píxel del retrato neutro de 512 px, además de las huellas de los MP4 y de sus observaciones. Para repetir el cálculo con intérprete, máquina virtual y NumPy, desde la raíz, ajusta el ejecutable al equipo.

```sh
python3 tests/lumen_pupils.py bin/nex-linux-amd64 --replay tools/lumen/measurements/pupils/*.json
```

Cada una de las cuatro filas da cantidad, error medio anterior y actual, sesgo X e Y actual, peor incremento y cuadro correspondiente. El orden es izquierda y derecha para menos de 15 grados y luego para 15 grados o más, según el giro programado. Cada caso tiene 68 y 64 cuadros por ojo. Se excluyen los contraplanos y los parpadeos. El observador es Apple Vision sobre el MP4 decodificado. Una observación requerida ausente impide la medición original. La repetición con JSON prueba la aritmética. Para volver a observar se necesitan los dos rodajes completos, su control y la caché, con `decoded.jsonl` en cada rodaje y `--measure CONTROL ANTERIOR NOCHE CACHE` en lugar de `--replay`.

| Personaje | Comparación | Error previo en px | Beta en px |
|---|---|---:|---:|
| Nai | #198 frente a #199 | 3,362 | 2,855 |
| Luz | #198 frente a #199 | 2,738 | 2,512 |
| Ciro | #198 frente a #199 | 4,228 | 4,347 |
| Inés | #198 frente a #199 | 3,880 | 4,097 |
| Vera | Su propio pase Lumen frente a noche | 2,907 | 3,893 |

La medición de la pupila izquierda empeoró en los cuatro controles de #198. Vera tiene el mayor aumento individual, +5,628 px en el ojo derecho durante el giro, cuadro 185. Vision y el objetivo geométrico son aproximaciones. Estas distancias no certifican identidad ni realismo. La revisión visual también localizó un doble borde del párpado en Nai (169 y 172).

### Reproducción de luz y audio

Los [resultados por máquina](measurements/hosts.json) usan cinco cuadros de control y un mismo H.264 anterior. Se regeneraron las pistas en cada equipo. Las tres salidas H.264 con FLAC son idénticas byte a byte. En los PNG de Ubuntu ARM64 y x86-64, 4 de 4 181 760 canales difieren en una unidad. El comparador mide esas diferencias sin aceptar una tolerancia de imagen. La discrepancia del AAC nativo anterior sigue abierta. Para repetir, extrae los dos artefactos `lights-*` del mismo commit en carpetas distintas mientras estén disponibles.

```sh
mkdir local
python3 tests/lumen_night.py bin/nex-linux-amd64 local/fixture > local/night.json
python3 tools/lumen/print_audio.py local/fixture/kit > local/write.json
python3 tests/lumen_hosts.py local lights-arm lights-amd
```

Para guardar por separado el audio sin pérdida de tu propio rodaje y volver a comprobarlo, usa

```sh
python3 tools/lumen/print_audio.py set/kit
python3 tools/lumen/print_audio.py set/kit --verify
```

El archivo `print.mkv` conserva el video H.264 existente. El máster FFV1 con PCM sigue siendo la opción para conservar también los cuadros sin pérdidas.

### ¿Conviene quitar el segundo reflejo?

En un [ensayo de diagnóstico](measurements/glints.json) sobre PNG emparejados, se puso a cero solo la contribución `.12*window+.55*core` de `night.py`. Se mantuvieron los demás términos, incluida la luz de relleno en piel y esclerótica. Al repetir la variante original se exigió igualdad de píxeles en los 660 cuadros. La primera coordenada de cada par es la pupila izquierda de Vision. La segunda es la derecha.

Al apagar el reflejo, la media izquierda pasó de 3,301 a 3,315 px y la derecha de 3,848 a 3,822 px. En Vera y Ciro mejoraron ambas, en Luz empeoraron ambas y en Nai e Inés cambiaron en sentidos opuestos. Son diferencias medidas en imágenes sin codificar. El observador podría responder al brillo. El ensayo no sustenta quitar el reflejo para todos. El motor de la beta sigue intacto.
