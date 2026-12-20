# Mandíbula durante el giro

Prueba de geometría de NEX · 20 de diciembre de 2026. En la escena del andén, Mara giraba la boca con la cabeza mientras la punta de la barbilla se quedaba rezagada. Esta prueba vuelve a proyectar a un intérprete de una toma existente y conserva al otro.

| Cuadro | Faro original | Mandíbula con soporte |
| --- | --- | --- |
| 057 | ![Original 057](measurements/jaw/control-057.png) | ![Revisión 057](measurements/jaw/revised-057.png) |
| 156 | ![Original 156](measurements/jaw/control-156.png) | ![Revisión 156](measurements/jaw/revised-156.png) |
| 189 | ![Original 189](measurements/jaw/control-189.png) | ![Revisión 189](measurements/jaw/revised-189.png) |

## Reproducir

Parte de una toma local completa creada con [Toma](TOMA.md), el mismo ejecutable, su reparto y los pesos locales verificados. Para el caso de Mara, sigue la [orden de generación del andén](PUNTO.md#dirigir-la-mirada-en-una-toma-propia). La vista incluida del muelle sólo tiene una fracción de esos materiales.

```sh
python3 tools/lumen/jaw.py set --cache cast -o giro-nuevo --pause 57
python3 tools/lumen/jaw.py set --cache cast -o giro-nuevo --resume
python3 tools/lumen/jaw.py set --cache cast -o giro-cero --amount 0
```

Abre `giro-nuevo/film.mp4` y compáralo con `set/scene/control/film.mp4`. La opción `--amount` admite enteros de 0 a 100 y por omisión vale 100. El primer personaje es el elegido por omisión. `--actor` admite un nombre del reparto. El caso medido corresponde al primer personaje. La salida conserva la mezcla y las pistas WAV del control. El decodificador TAESD sigue siendo necesario. Se reutilizan los estados neuronales sin pasos U-Net.

### Qué cambia

El [modelo de cabeza](../orbit/shell.nex) va reduciendo la rotación a partir de 0.20 distancias interoculares debajo de la boca. En perfiles largos ese límite cae sobre la propia mandíbula. [jaw.nex](jaw.nex) conserva el peso completo hasta 0.69 y lo atenúa a lo largo de otras 0.55 unidades. Estos parámetros son experimentales. La capa de [proyección](jaw.py) usa los ángulos nuevos para los anillos de la superficie y el mapa de cobertura original para la piel. Un primer ensayo que compartía los dos parámetros también modificaba la bufanda en vistas frontales.

El punto de partida es el control Faro, anterior a la revisión de [ojos y luz](PUNTO.md). Los dos pases se prueban por separado. En esta versión la nueva mandíbula aún no forma parte de `./ojos` ni de `./toma`.

### Verificar

```sh
EXE=bin/nex-darwin-arm64
python3 tests/lumen_jaw.py "$EXE"
python3 tests/lumen_jaw.py "$EXE" --jobs set/scene/control giro-cero giro-nuevo
```

La primera prueba funciona sin pesos. Compara ambos motores, aplica tres ángulos a dos mallas con tres intensidades y comprueba que diez entradas inválidas se rechacen. Para la segunda usa el binario de la toma. Si conservaste el archivo de avance antes de reanudar, añade `--checkpoint copia.json`.

En Apple M4 la ejecución con valor cero reprodujo los 280 registros de imagen y sus píxeles. Con soporte completo cambiaron 98 cuadros de Mara. Los 49 frontales con giro cero y los 133 del segundo personaje conservaron sus píxeles. El primer cambio en la imagen aparece en la fila 266, contando desde cero. Se comprobó el audio de ambos MP4, las cuatro pistas y el rechazo de un intento de continuar con intensidad 95. Dos procesos de 18.55 y 33.00 segundos completaron el pase con pausa, con un máximo de 538 345 472 bytes de memoria residente.

Sigue siendo una prueba sobre dos adultos sintéticos en una escena. En la sonrisa aún se ve una punta estrecha y queda una franja de color junto a la bufanda. La [ejecución de Ubuntu ARM](../../.github/workflows/lumen-jaw.yml) debe generar su propio reparto partiendo del texto y comprobar también el contraplano. El resultado en Apple silicon sólo sirve para comparar la ejecución local.
