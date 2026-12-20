# Cambiar el lugar y conservar al protagonista

Beta experimental para un retrato frontal de una persona. Mantiene la actuación y la partitura cuando cambias el escenario. La ropa y los rizos pueden ocupar casi todo el plano. Revisa cuánto fondo se alcanza a ver antes de rodar otra toma.

| Costa, cuadro 98 de 280 | Cine, cuadro 76 de 160 |
|---|---|
| ![Costa anterior](measurements/contour/costa-before.png) | ![Cine anterior](measurements/contour/nai-before.png) |
| ![Costa con contorno](measurements/contour/costa-after.png) | ![Cine con contorno](measurements/contour/nai-after.png) |

Arriba está el control de la [versión anterior](https://github.com/juanlop159/NEX/commit/9be10c0b0553f54d8f757d0f3ff4b6d84cfb09a0). Abajo, el modo nuevo. Ambos usan los mismos archivos de retrato y párpados, la misma dirección y el mismo audio. El método de generación del fondo también cambia. Se evalúa la combinación.

## Para pedirlo a una IA

> Con NEX crea un retrato nocturno de Eli en un faro. Que gire a la izquierda con duda y después a la derecha en alerta. Mantén la misma persona y música en una librería. Dame el plan, verifica el presupuesto y conserva ambas tomas.

Sigue [Rueda](RUEDA.md) para preparar el binario con escenas, Python, FFmpeg y los [pesos con sus licencias](../neural/README.md). Usa una carpeta nueva en cada salida. En Linux ARM cambia `--metal` por `--cpu`. Si hace falta, indica `--weights RUTA` en las órdenes que generan video. Desde la raíz del repositorio puedes pedir primero el plan sin pesos.

```sh
linea='izq15 duda der12 alerta frente calma pad'
faro='lighthouse lantern room, brass rails, black sea at night'
./rueda Eli "$linea" --place "$faro" --cine --contorno
./rueda Eli "$linea" --place "$faro" --cine --contorno --metal 58 -o rodaje
./ajusta rodaje --side -1
./ajusta rodaje --side -1 --metal 0 -o luz
./ajusta rodaje --lugar 'late night bookstore, dark wood shelves and amber lamp light' --metal 20 -o libros
./encuadre rodaje/noche luz/noche libros/noche
```

Abre `rodaje/toma/film.mp4`, `luz/toma/film.mp4` y `libros/toma/film.mp4`. Sin `-o` ni presupuesto, `ajusta` devuelve el plan. La luz lateral y añadir lluvia reutilizan el escenario. El cambio de lugar o activar el contorno en un rodaje clásico cuesta 20 pasos U-Net. Usa el mismo motor y la versión con que grabaste. Si la edición se interrumpe después de preparar `noche` y antes de publicar `toma`, repite la orden con `--reanudar` y presupuesto 0. Un cambio de receta requiere otro destino.

Para comparar lugares antes de animar, prepara sólo el fondo y pide fotos en el giro.

```sh
./nocturno rodaje/noche --preparar --contorno --metal 20 --place 'rocky coast, distant white lighthouse on cliff, moonlit ocean' --rain --side -1 -o costa
./encuadre costa
./dirige costa "$linea" --cine --foto 23,76,130 --cache vistos -o fotos
./dirige costa "$linea" --cine --cache vistos -o pelicula
```

## Qué significa la lectura

[El programa de encuadre](framing.nex) da un resultado por entrada, en orden. Sobre una cuadrícula de 64 × 64 en postura neutra, `area` mide el porcentaje de fondo visible. `contrast` expresa qué porcentaje de las diferencias RGB entre celdas contiguas de la placa nocturna queda disponible. Pondera cada diferencia por la menor transmisión de sus dos extremos y devuelve `null` si la placa es uniforme. No reconoce objetos ni predice la calidad del plano en movimiento. Una lectura baja sugiere revisar una foto y pedir detalles a los lados.

En el club de jazz quedó visible un 20.5 % de área y sólo un 7.9 % del contraste. El piano ocupaba el centro detrás de Luz. Dos descripciones alternativas dieron 11.7 % y 4.9 %. Ninguna resolvió la lectura del club. La librería dejó visible el 54.1 % del contraste con Eli.

| El piano generado | Lo que ve el espectador |
|---|---|
| ![Placa antes de la iluminación](measurements/contour/piano.png) | ![Rizos y escaso fondo visible](measurements/contour/jazz-after.png) |

## Implementación y límites

OpenCV propone la silueta sobre el retrato neutro a partir del foco y el color. [NEX](../casting/contour.nex) ajusta los dos perfiles por programación dinámica. Minimiza el error cuadrático más 16 por tramo, con un máximo de 24 vértices por lado. [La verificación](../casting/contour.py) comprueba los ojos, la boca y cada celda que cambia al cerrar los párpados. Si faltan datos se conserva la vía clásica y se registra `contour.applied=false`. En ese caso `encuadre` rechaza la medición.

Cuando se acepta el perfil, el modelo genera una placa independiente de 20 pasos. [La composición](../casting/backdrop.py) estima la transparencia en el borde y la transporta con el giro antes de la lluvia. La placa se conserva en un plano fijo. El cuerpo no se reconstruye en 3D. La fuente de identidad sigue siendo un solo retrato generado con SD 1.5. Se proyecta y se ilumina en movimiento con los controles de NEX y el motor anfitrión. Los pliegues, reflejos, pelo y orejas todavía pueden fallar. El seguimiento del iris es el de [Ajusta](AJUSTA.md).

## Ensayo local con Metal

| Escena | Cuadros | Error previo en px | Polígono NEX | Borde al 50 % | Dictamen previo → nuevo |
|---|---:|---:|---:|---:|---:|
| Costa | 280 | 32.54 | 6.92 | 3.23 | 6.0 → 7.0 |
| Jazz | 160 | 85.78 | 7.44 | 4.96 | 4.5 → 6.0 |
| Cine | 160 | 33.51 | 5.17 | 2.04 | 4.5 → 7.0 |
| Metro | 280 | 71.97 | 5.19 | 3.35 | 5.5 → 7.0 |

[Mediciones y muestras](measurements/contour/check.json). Se anotaron de forma independiente los extremos izquierdo y derecho de los cuatro retratos a 13 alturas. El error medio horizontal pasó de 55.95 a 6.18 px para el polígono y a 3.39 px en el borde de composición. Empeoraron 3 de los 104 puntos y el peor error nuevo fue de 26 px. Son etiquetas aproximadas, especialmente en rizos. La revisión a ciegas por otra instancia comparó 32 imágenes fijas y dio 6.5/10 a la selección con cobertura de cuatro dimensiones de diez. La oreja lejana de Eli aún se difumina. La prueba no demuestra fidelidad facial biométrica ni calidad comparable a modelos comerciales.

Se verificaron los 880 cuadros, los mismos controles de ojos y de actuación, las cuatro pistas WAV y el AAC idéntico por par. Un quinto par del faro añadió 160 cuadros de control. En una interrupción real tras 17 cuadros se recuperaron los 17 y coincidieron 167 archivos multimedia con los de la edición continua.

Con `o200k_base`, el texto de las órdenes de luz pasó de 58 a 16 tokens y el de cambio de sitio con lluvia y luz pasó de 80 a 36. Incluye crear la carpeta en la secuencia larga. El ahorro depende del texto y del tokenizador. Quedan fuera el razonamiento del asistente, sus respuestas, las imágenes y el cómputo de generación. [Pruebas y ejemplos completos](../../tests/acting_location_edit.py).

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_contour.py "$exe"
python3 tests/acting_framing.py "$exe"
python3 tests/acting_location_edit.py "$exe" --check rodaje libros
```
