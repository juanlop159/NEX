# Recuperar una costura al cambiar de escenario

Beta para un retrato de una persona, de frente o con un giro corto. Prueba con un asistente que pueda ejecutar NEX, Python y FFmpeg. La opción es `--tejido` o `-t` en `./plano`.

> Pon a la pasajera en el andén. Que el reloj dé las doce cuando cierre los ojos. Conserva la bufanda, los rizos y la música. Revisa si la pared se ve a través de la ropa y enséñame el giro antes de terminar el video.

| Control | Tejido |
|---|---|
| ![Andén, cuadro 76, control](measurements/cloth/anden-before.png) | ![Andén, cuadro 76, recuperación](measurements/cloth/anden-after.png) |
| ![Club, cuadro 0, control](measurements/cloth/jazz-before.png) | ![Club, cuadro 0, recuperación](measurements/cloth/jazz-after.png) |

Abre las imágenes a tamaño real. Mira junto a la costura de la bufanda roja y el tirante negro bajo la mezclilla, ambos en la parte inferior derecha de la persona. [Mediciones y huellas](measurements/cloth/results.json).

## Desde la raíz

Prepara el ejecutor con `sh build.sh --scene`, Python, NumPy, Pillow, OpenCV y FFmpeg con ffprobe. Para generar desde texto consulta la [preparación y licencias de los pesos](../neural/README.md) y la [receta de estación](DIAL.md). Usa un rodaje ya terminado con `--cine --contorno` de esta rama o de [Reflejo al girar](CORNEA.md). Conserva la carpeta completa de cada rodaje. Todos los directorios de salida deben ser nuevos.

```sh
./plano estacion -ft
./plano estacion -ftmr 235956 -c lista -o fotos
./plano estacion -ftr 235956 -c lista -o pelicula
```

La primera orden informa el plan con el campo `cloth`. El recuento describe el retrato neutro de 512 px. Parte de esa zona puede quedar fuera de cámara. Si `pixels` vale cero, la opción no retoca el plano. La segunda orden elige ocho instantes. La última recupera los cuadros guardados y exporta `pelicula/film.mp4`. Para una toma sin reloj usa `./plano rodaje -ft -o pelicula`. También se puede usar `-t` solo o junto a `--pelo`. Al cambiar de opciones crea otra caché.

El ejemplo de reloj empieza a las 23:59:56. `./plano estacion -ftmr 235956 -o fotos` produjo las mismas ocho fotos que especificar manualmente las coordenadas de la esfera, la hora y los cuadros. Se midieron 13 y 49 tokens con o200k_base, sólo en la orden. La reducción de 36 tokens depende de ese caso. El encuadre usa el PNG original, las señales de luz y la actuación guardada. No descarga modelos ni ejecuta difusión adicional.

## Cómo funciona

1. La máscara anterior dejaba ver el fondo dentro de la prenda. Donde la opacidad llega a cero se pierde el color de la persona en el fotograma compuesto. Se recupera desde el retrato neutral anterior a la mezcla.
2. El anfitrión identifica huecos bajo la boca, a más de 1.20 veces la separación entre ojos. Exige soporte horizontal por ambos lados y encima, incluso cuando el hueco llega al borde inferior. Toma muestras del interior del fondo para evitar confundir una segunda parte recortada con pared.
3. [El programa NEX](cloth.nex) compara el color de cada candidato con tres muestras de primer plano y una del fondo. Modula el voto por separación de colores, anchura y profundidad. El anfitrión exige una componente con al menos cuatro votos plenos de opacidad original ≤ 0.25. Sólo se admiten huecos secundarios próximos con suficiente superficie perdida. La zona total está limitada a 8,192 píxeles.
4. [La composición en Python](cloth.py) comprueba que el cuello permanezca fijo en la proyección. Recalcula la luz en RGB lineal, integra las gotas delanteras y atenúa las traseras según la cobertura recuperada. Los píxeles opacos no cambian. El plan y la caché incluyen las huellas del código y el mapa. El límite actual está en recuperar tela parcialmente perdida sin capturar el exterior de la silueta. Patrones transparentes, vestuario en movimiento, abrazos y oclusiones complejas quedan fuera de esta prueba.

Se toman como referencias de mezcla y selección de muestras [Levin, Lischinski y Weiss, CVPR 2006](https://people.csail.mit.edu/alevin/papers/Matting-Levin-Lischinski-Weiss-CVPR06.pdf#page=1) y [He y colaboradores, 2011](https://www.microsoft.com/en-us/research/publication/a-global-sampling-method-for-alpha-matting/). La regla de NEX es una aproximación local diseñada para estos retratos.

## Evidencia reproducible

Con los pesos de la misma versión del decodificador, este control independiente repite seis cuadros originales y guarda el RGB opaco antes del fondo. Exige que al recomponer normalmente se obtengan los PNG originales byte por byte. En Ubuntu ARM cambia el ejecutable a `bin/nex-linux-arm64` y proporciona `--weights` si los modelos están fuera de la ruta predeterminada.

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_cloth.py "$exe"
python3 tests/acting_cloth_movie.py --self-test
python3 tests/acting_cloth_reference.py "$exe" estacion/noche estacion/toma original --frames 0,23,54,76,130,159
./plano estacion -r 235956 -o liso
./plano estacion -fr 235956 -o rizos
python3 tests/acting_cloth_movie.py "$exe" estacion/noche estacion/toma liso rizos pelicula --reference original
```

Se probaron cuatro películas de Apple silicon, 760 cuadros en total. La comparación de color con el decodificador se hizo en seis cuadros del andén y seis de jazz, sólo sobre los píxeles modificados. El error absoluto medio por canal de 8 bits bajó de 28.92 a 0.14 en el andén y de 28.04 a 0.12 en jazz. En dos estaciones, una zona de 4 × 4 identificada en una revisión anterior mostró la misma tela a lo largo de los 160 cuadros. El error medio entre fondos en ese punto pasó de 59.67 a cero en PNG y de 59.92 a 0.83 después de comprimir. La toma de control de 280 cuadros sin daño detectado conservó el MP4 idéntico. Son pruebas sobre tres personas generadas y cuatro escenarios específicos. La corrección no reconstruye partes completas del cuerpo.
