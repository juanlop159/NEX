# Penumbra · tres retratos de noche

[Nai bajo los faroles](nai.mp4) · [Eli en el muelle](eli.mp4) · [Luz en el andén](luz.mp4) · [Mediciones y fallos](mediciones.json)

La campana marca una reacción breve. Fíjate en los párpados de Nai a los 400 y 500 ms y en el borde del cabello al girar. Cada toma tiene 80 cuadros de 512 × 512 a 20 fps con sonido estéreo de 48 kHz. El material sale del modelo de imagen SD 1.5, poses calculadas y un decodificador local. El giro usa proyección y transporte de activaciones. Es una beta con un reparto y un vocabulario limitados.

| Primera recuperación nítida | Pestañas transportadas | Reapertura pendiente |
|---|---|---|
| ![Se pierde el borde de los ojos](antes.png) | ![El párpado conserva un arco](cierre.png) | ![Doble línea en el ojo derecho de la pantalla](apertura.png) |

![Nai durante el giro](giro.png)

## Pruébalo con un asistente

> Usa la terminal del entorno que tengas disponible. Consulta el plan corto de NEX para Nai. Con los pesos verificados, produce el plano bajo los faroles con giro a la izquierda y campana temprana. Entrega el MP4 nocturno, un cuadro del giro y el recibo. Si falta la máquina o el modelo, indica qué falta y devuelve el plan sin simular la ejecución.

En una copia de esta rama usa `sh build.sh --scene` o extrae el [kit de cine](../../acting/CINE.md). Requiere Python 3.11, NumPy, Pillow, OpenCV, FFmpeg con libx264 y AAC, y ffprobe. Sigue la [guía neuronal](../README.md) y las licencias de cada modelo. Los pesos no se incluyen. Cada salida necesita una carpeta nueva. Desde la raíz, con los pesos configurados o agregando `--weights "$PESOS"` a cada generación, ejecuta

```sh
./vigia Nai faroles -paxq -y-6 -t2
./vigia Nai faroles -pax -y-6 -t2 -m70 -o clip
./vigia -k clip/take -p -y-6 -t2 -m0 -f0,7,8,9,10,11,37,79 -o prueba
./vigia -k clip/take -pa -y6 -t16 -m0 -o otro
```

La frase `"Nai bajo los faroles oye una campana a la izquierda y vuelve pronto"` o `"Nai under the lanterns hears a bell on the left and turns back early."` sustituye a `Nai faroles -y-6 -t2`. La gramática rechaza variantes fuera del catálogo. `-p` activa los párpados y la luz lateral. Con `-f` entrega una selección previa a la iluminación. `-x` pide primer plano al generar. `-a` verifica los dos pases y guarda `audit.json`. El resultado nocturno vive en `night/film.mp4`. En CPU con PyTorch usa `-c70`, `-c54` o `-c0`, según el presupuesto. Genera el banco en el mismo motor que usará el replay.

Para volver a calcular el reencuadre y comparar en la **misma máquina** con los mismos modelos y binario, conserva los 16 pasos iniciales de `clip`. Si el primer plano ya cumple la geometría en otro equipo, la prueba específica de zoom no aplica.

```sh
./vigia Nai faroles -pax -y-6 -t2 -r clip/take -m54 -o recuperado
./vigia -k recuperado/take -pa -y-6 -t2 -m0 -o repetido
python3 tests/neural_penumbra_recovery.py bin/nex-darwin-arm64 clip repetido recuperado/take clip/take
python3 tests/neural_penumbra_turn.py clip
python3 tests/neural_penumbra_turn.py --self-test
```

El último diagnóstico vive en el repositorio. Para Eli el pedido fue `Eli muelle -y6 -t6`, y para Luz, `Luz anden --seed 5957 -y-6 -t16`. Los dos videos de esta página reutilizan bancos de Vigía con `-k` y cero evaluaciones U-Net. La comparación usa el mismo audio, trayectoria y pesos por persona.

## Qué cambió y qué queda por resolver

- **Cámara.** Cuatro intentos de Nai fallaron antes del arreglo. Dos no tenían detección frontal y otros dos quedaron fuera del rango de distancia ocular. Sólo ante el segundo error, con una cara frontal pequeña, NEX puede recalcular los estados latentes de la cámara, repetir la detección y recuperar detalle en el séptimo paso de la escena. El banco registra ambos estados, el filtro y las huellas. La primera solución aprobaba la geometría y producía una [mirada borrosa](borrosa.png). Conservamos ese rechazo. El caso de Nai se usó para ajustar el método y dejó de ser una muestra independiente.
- **Párpados.** El guion de NEX evalúa el perfil de cierre y el motor utiliza la transición superior de la pose abierta en los canales neuronales cuando falta contraste. En el pase previo a la luz, sólo cambian cinco cuadros de Eli frente a Faceta. La línea inferior estimada pasa de +14/+13 a +6/+6 px. El segundo ojo todavía presenta una segunda línea en parte de las columnas. En Luz el ajuste se abstuvo y coinciden 80/80 cuadros. En Nai se prefirió el cierre nuevo en una revisión ciega de 21 imágenes, con 6 frente a 4.5 sobre 10 en oficio visual. Cobertura de 3 de 10 dimensiones, sin nota global de video.
- **Iluminación.** Una tabla NEX con 4097 valores controla la respuesta angular. Invertir la fuente invirtió el cambio de luminancia en las dos mejillas de las tres personas en cuatro instantes cada una. H3 conserva los umbrales de Faceta y compara cada candidato con Vigía bajo la misma luz. Pasaron los cuatro casos. La correlación mínima del detalle en la ventana nocturna fue 0.626 para Eli y 0.675 para Luz. Son dos pequeñas zonas calibradas. No se aplicaron las ventanas a Nai.
- **Giro.** Los desplazamientos horizontales de la zona de nariz y boca en el pase nocturno fueron +8.00, −9.63 y −10.26 px para Eli, Luz y Nai. En Luz los bordes permanecen casi inmóviles. En Nai el borde izquierdo retiene 45 de 99 puntos y se declara sin medida. Hay que resolver la continuidad entre cara, cabello y nuca antes de ampliar el ángulo. Los grados pedidos describen el control del giro. La prueba no mide identidad biométrica ni certifica un perfil 3D.

## Coste y reproducibilidad

En el M4, Nai desde texto tardó 188.80 s de pared y alcanzó una huella de proceso de 4,154,247,304 bytes, con 70 evaluaciones U-Net. El estado previo a la cámara conservó las primeras 16. La reanudación con 54 evaluaciones en la revisión de cámara tardó 175.41 s. Tras corregir el párpado, repetir esa actuación con el decodificador y cero evaluaciones U-Net tardó 82.22 s. La generación completa y esa última reproducción coinciden byte por byte en 160 PNG, dos WAV y dos MP4. La carga de la máquina varió y los tiempos incluyen la auditoría. Reutilizar las primeras 16 evaluaciones evita repetirlas si ya existen.

Con `o200k_base` y tiktoken 0.12.0 se contaron 42 tokens de entrada al invocar el render y la auditoría por separado, frente a 22 con `-a` integrado. La síntesis de consola ocupó 13 y el JSON completo 809. El ahorro de entrada del 47.6 % corresponde a estas dos órdenes equivalentes con rutas abreviadas. El recibo omite el detalle de las pruebas, disponible en disco. El cálculo no representa la conversación completa ni el coste de inferencia del modelo de video.

Los controles se ejecutaron en `99e853f6f43397fb1830abc144f33394c39b3ec4` para el motor y en `1146ad72fdcb1ea838428d7603b157da64e2a932` para el banco recuperado. Se rechazaron 24 alteraciones del banco nuevo y se mantuvo la lectura del formato anterior. Los kits, de 310 archivos cada uno, se verificaron en Mac y se reprodujeron ocho cuadros desde la extracción de macOS.

La producción local se hizo en Apple M4. El [flujo de Ubuntu ARM](../../../.github/workflows/neural-penumbra.yml) compila el kit, genera a Eli y contrasta la reproducción, la iluminación y el audio. Comprueba el estado del flujo para el commit que utilices. Las pruebas de otras ramas y plataformas son independientes.
