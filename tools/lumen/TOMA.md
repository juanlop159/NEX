# Una toma nocturna con foto, video y audio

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

Ajusta el ejecutable y el motor al equipo. La primera prueba ejecuta planes y rechazos reales y simula únicamente el diálogo interno de las etapas. La segunda también revisa la toma terminada. La tercera necesita `tiktoken` y el vocabulario `o200k_base` disponible. Ejecuta **dos rodajes completos con el mismo reparto en caché**. Compara el plan y los tres comandos separados contra el plan y una sola orden. Cuenta cada orden y su salida estándar sin el salto de línea final. Ambos usan los mismos alias de rutas. Exige coincidencia byte a byte de los archivos entregados y de los 840 PNG intermedios. Conserva ambos rodajes y emite el desglose en JSON. Quedan fuera la conversación, la preparación del ejecutor y el costo del cómputo.
