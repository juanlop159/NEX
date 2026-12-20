# El pelo al girar · Prueba de caída

| Inés atiende a un lado | Vuelve al otro |
|---|---|
| ![Mecha entre dos franjas azules](giro.png) | ![Inés cambia de dirección](vuelta.png) |
| [Control de 8 s](../finish/ines.mp4) | [Caída de 8 s](ines.mp4) |

[Receta para un asistente](../../CINE.md#recuperar-el-guion-de-un-rodaje-y-mover-el-cabello) · [Inercia en NEX](../../cascade.nex) · [Mediciones de Inés](ines.json) · [Luz de 14 s](luz.mp4) · [Control de Luz](../finish/luz.mp4) · [Eli, pelo corto](../finish/eli.mp4)

Al mirar a ambos lados, la boca de Inés se desplaza 59 píxeles. En el control la mecha exterior se queda fija. El nuevo tratamiento la mueve 5 píxeles y la punta recorre 2. El tramo inferior responde un cuadro después a 20 fps. Estas medidas se repiten en los PNG y el MP4, comparando los instantes 28 y 76 y correlacionando el recorrido durante los 160 cuadros. La franja azul entre las hebras conserva 12 y 11 píxeles de abertura. En la zona amplia inferior la coincidencia del movimiento es débil. La prueba sólo respalda el desplazamiento de la punta en la ventana estrecha.

Una evaluación visual independiente de Inés dio **8.2/10, iterar**, con 7 dimensiones de 10 evaluadas. La diferencia es discreta. Falta juzgar la reproducción a velocidad normal y en el dispositivo de destino. El [rastreo del labio](labio.json) muestra una pequeña marca oscura que ya aparece en el retrato sintético de entrada. [El diagnóstico](trace.py) localiza el punto en la superficie de Inés. No intenta eliminarlo.

## Qué cambió

La cabeza anima dos guías laterales de distinta respuesta. La cobertura del retrato debe alcanzar la sien y mantener conexión con la zona que se mueve. El ensayo de desconexión detectó 1,248 celdas de una prenda movidas antes del arreglo y cero después. La estimación puede confundir cabello, accesorios y tela cuando se tocan. En [Eli](eli.json) la zona de soporte queda vacía y el MP4 conserva su huella original. En [Luz](luz.json) la prueba atraviesa dos cortes y combina el movimiento con el tratamiento de sonrisa. El nuevo movimiento se observa en 207 de sus 280 imágenes sin comprimir.

En 600 cuadros se midieron dos ojos y la boca, 1,800 ventanas por formato. El máximo de la correlación se mantuvo en cero píxeles de desplazamiento respecto al mismo gesto con la opción desactivada. Las cuatro pistas PCM y los paquetes AAC con sus tiempos coinciden con cada control. Los píxeles alejados de la edición pueden variar por la compresión. No se midió reconocimiento biométrico.

Los planos de 896 × 504 se produjeron en Apple silicon con placas y estados verificados de SD 1.5, relieve estimado, máscara de primer plano, decodificación neuronal de TAESD por Metal y composición asistida por Python. Las nuevas tomas no necesitaron otra evaluación de difusión. Crear los recursos iniciales sí la requiere. Las licencias y los requisitos se explican en [Cine](../../CINE.md). No se incluyen pesos.

## Pruebas

Desde la raíz de esta rama, con el binario de escenas en `EXE` y las dependencias de Cine, se pueden ensayar las trayectorias sin modelos. Para los conteos de entrada se usó tiktoken 0.12.0 con o200k_base.

```sh
python3 tests/acting_volume.py "$EXE"
python3 tests/acting_cascade.py "$EXE"
python3 tests/acting_cascade_tokens.py
```

Para un rodaje completo con los archivos originales conservados, usa una toma de control y una con `-g`. La dirección, los escenarios y el resto de las opciones deben ser los mismos. Los controles `--ines` y `--short` corresponden a los casos descritos arriba. En Ubuntu la prueba del flujo exige una segunda película completa con zonas activas.

```sh
python3 tests/acting_cascade_movie.py "$EXE" noche base toma ancho-base ancho --moving
python3 tests/acting_cascade_guard.py "$EXE" rodaje noche toma
```

En un rodaje compatible de Eli, `./dirige -gr r -o t` reduce de 24 a 9 los tokens que necesita escribir el asistente frente a la [orden con la dirección explícita](tokens.json). Los dos caminos produjeron los mismos 160 PNG y el mismo MP4. El ahorro corresponde a la entrada del comando. No se mide la factura de la sesión ni el coste de generación.
