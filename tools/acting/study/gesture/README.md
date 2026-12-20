# Gesto · tres interpretaciones de noche

[Cómo dirigir una toma](../../CINE.md) · [Texto de las órdenes y tokens](tokens.json) · [Huellas de los archivos](SHA256SUMS)

| En el andén | En el metro |
|---|---|
| ![Eli mira hacia el andén](eli.png) | ![Inés sigue el tren con la mirada](ines.png) |
| [Eli con sonido, 8 s](eli.mp4) · [Mediciones](eli.json) | [Inés con sonido, 8 s](ines.mp4) · [Mediciones](ines.json) |

En los primeros 250 ms los ojos se adelantan al giro. Al segundo, las cejas reaccionan de manera distinta. El segundo giro busca la alerta y la mirada vuelve al frente al final. Eli gira −15°, +12° y 0°. Inés invierte los signos. La señal roja del andén y el reflejo del suelo son elementos programados sobre un fondo neuronal. La iluminación y la lluvia siguen el reloj de la toma original.

## Repetir sin regenerar el personaje

Partiendo del proyecto de Eli ya rodado en la [guía](../../CINE.md), con el nombre `p` y el decodificador en su ubicación habitual, estas dos rutas generan los mismos fotogramas y el mismo sonido. Usa carpetas nuevas en cada ensayo.

```sh
./actua p g -s
```

```sh
mkdir g
./dirige p/rodaje/noche 'izq15 duda der12 alerta frente calma pad gesto' --cine -o g/toma
./plano p/rodaje/noche g/toma -fts -o g/ancho
```

Una prueba en Apple M4 con Metal dio 7 frente a 48 tokens en o200k_base, excluido `mkdir`, para escribir las órdenes de NEX. No cuenta el chat completo, la inferencia inicial ni el análisis de imágenes. Coincidieron byte por byte los 320 PNG, los dos MP4 y los cuatro WAV. La toma usa estados generados previamente con SD 1.5 y el decodificador TAESD. El guion resuelve el movimiento en NEX y no repite U-Net. Se necesita un entorno con ejecución de programas, dependencias, binario y pesos compatibles.

Para inspeccionar las pausas antes del montaje usa `./actua p fotos -s -f 0,5,20,73,91,159`. La cámara calcula la cobertura del giro entero aunque sólo decodifica los instantes solicitados.

## Qué cambió

En cada comparación de ocho segundos contra `vivo` se mantuvieron los 160 mapas de giro, los controles de luz, el origen del actor, los cuatro WAV y los 376 paquetes AAC con tiempos. [Prueba reproducible para ambas composiciones](../../../../tests/acting_gesture_movie.py). Estos controles comprueban la continuidad del material empleado. No miden el reconocimiento humano.

La primera versión suavizaba la línea de los labios. La segunda distribuye el movimiento alrededor del centro de contacto. En el cuadro 73 de Eli, el contraste local del video cuadrado pasó de 27.2 a 20.8 y volvió a 26.0. En Inés pasó de 35.4 a 27.6 y volvió a 34.5. Se midió la media del salto vertical máximo por columna, en gris de 8 bits, en ventanas de 57 × 20 px centradas en (308,265) y (186,303). Esta medida depende también de la postura. El centro de la boca se mueve menos. Aún coinciden los tres parpadeos y el regreso a la calma de Eli es tenue.

## Un fallo que conviene ver

[Club de jazz con sonido, 14 s](jazz.mp4) · [Auditoría del archivo](jazz.json)

El guion `der17 alerta izq15 dudax2 frente sonrie cuerdas largo gesto` reserva la sonrisa para el final. El retrato base ya sonríe con los dientes visibles y sigue haciéndolo en la duda. El video cumple el tiempo y conserva los 658 paquetes de sonido, pero falla la intención. La orden `./actua carpeta-de-noche -r` detectó una franja clara en esa boca y devolvió `check_mouth=true`. En Eli e Inés devolvió `false`. Es una ayuda para decidir si revisar el retrato. Todavía puede fallar con reflejos, otras poses o dientes en sombra.

Los tres videos muestran adultos ficticios sintetizados en NEX. No usan imágenes externas como guía. Son salidas de desarrollo a 896 × 504 y 20 fps. Las muestras de esta carpeta se reproducen tal como salieron de la cámara.
