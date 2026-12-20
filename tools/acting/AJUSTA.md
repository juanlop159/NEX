# Cambiar la mirada, un gesto o la música · beta

Desde una terminal con NEX, las [dependencias y los pesos verificados](RUEDA.md), pide a tu asistente que haga una toma corta de Eli, primero con dudas y después alerta. La primera orden imprime el plan. Elige una carpeta nueva para cada resultado.

```sh
linea='izq15 duda der12 alerta frente calma pad'
lugar='lighthouse lantern room, brass rails, black sea at night'
./rueda Eli "$linea" --place "$lugar" --cine
./rueda Eli "$linea" --place "$lugar" --cine --metal 58 -o rodaje
```

En Linux usa `--cpu 58` con un ejecutor que disponga de memoria y tiempo suficientes. El ejemplo se midió en Metal. El archivo principal queda en `rodaje/toma/film.mp4`. `--cine` activa el giro con volumen, el ajuste de los ojos, el párpado y los reflejos. Para probar sólo la corrección óptica en una toma de `dirige` agrega `--iris`.

## Editar sin volver a describir la escena

```sh
./ajusta rodaje piano
./ajusta rodaje piano -o musica
./ajusta rodaje '1 der14 duda' --foto 23,54,76,130 -o fotos
./ajusta rodaje '1 der14 duda' -o cambio
```

La primera línea devuelve el plan, la segunda cambia el instrumento y conserva la imagen. Las dos últimas prueban un giro a la derecha en el primer gesto, primero como fotos y luego como película. Cada llamada parte de la misma toma completa de `rueda` y entrega una variante independiente. Conserva sus archivos y su caché. El número de gesto empieza en 1. Se respeta la duración de los demás gestos y se conserva la opción `largo`. Si cambias el sufijo de duración de un gesto se recalcula la distribución del tiempo total.

[El programa de edición en NEX](revise.nex) cambia sólo las palabras elegidas. El lanzador comprueba el rodaje y vuelve a compilar la dirección completa. Se requiere la misma versión del generador y del binario. `ajusta` agrega cuadros a la caché de ese rodaje. Para conservar la versión inicial usa otra carpeta de salida. No hacen falta nuevas evaluaciones U-Net. Para decodificar un cuadro nuevo se sigue usando el decodificador verificado.

| Encargo | Tokens de la orden completa de dirige | Tokens con ajusta | Cuadros recuperados al editar por primera vez |
|---|---:|---:|---:|
| Piano | 29 | 9 | 160 de 160 |
| Cambiar el primer giro | 28 | 14 | 33 de 160 |

Medición con `o200k_base` y tiktoken 0.12.0. La comparación ya usa `--cine` en la orden completa. El recuento excluye el chat, la respuesta, los archivos y los costes de cómputo. Tras la edición, pedir otra vez el mismo giro recuperó los 160 cuadros. La salida coincidió byte a byte con una ejecución sin caché.

## Giro a ambos lados

| Control anterior | Con registro bilateral |
|---|---|
| ![Faro antes](measurements/iris/faro-control.png) | ![Faro después](measurements/iris/faro.png) |
| ![Librería antes](measurements/iris/libro-control.png) | ![Librería después](measurements/iris/libro.png) |

En el ojo a la derecha de la imagen, el centro de respaldo estaba en x=319. Una anotación independiente del retrato lo situó en x=331 con un margen de dos píxeles. [El programa NEX](iris.nex) midió x=331.5. Busca un centro oscuro con contraste a ambos lados a cinco alturas y tres escalas en la vista neutral. Si el registro cromático ya funcionó, si los candidatos son ambiguos o si el desplazamiento apenas cambia el centro, mantiene el original. Sólo el sombreado recibe las aperturas nuevas. La geometría de la cabeza, los estados neuronales y el reloj permanecen intactos.

Un agente independiente revisó 18 pares a ciegas del faro y la librería. Prefirió la corrección en ambas escenas y calificó el oficio ocular con 8/10 frente a 4/10. Persisten estrías en el cierre parcial. La prueba cubre dos escenas del mismo personaje. El puntaje no evalúa el producto completo ni la fluidez de todo el video. En otros tres retratos el sistema mantuvo la imagen original. Consulta [datos y hashes](measurements/iris/report.json).

## Cambiar el escenario y la luz

```sh
./nocturno rodaje/noche --metal 20 --preparar --place 'rocky coast, distant white lighthouse on cliff, moonlit ocean' --side -1 --rain -o escena
./dirige escena 'frente alerta der16 dudax2 izq20 calma frente sonrie piano largo' --cine -o costa
```

| Luz cálida | Luz fría |
|---|---|
| ![Costa en el cuadro 98](measurements/iris/costa-98.png) | ![Costa en el cuadro 180](measurements/iris/costa-180.png) |

El cambio de escenario reutiliza el retrato y la pose de párpados cerrados. El resultado es una toma de 14 segundos con audio estéreo a 48 kHz. La roca y el mar aparecen, pero no hay un faro reconocible a lo lejos. En el primer escenario la lámpara parece rodear la cabeza. Las fotos muestran límites reales de la composición y del recorte del cabello.

## Comprobarlo

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_iris.py "$exe"
python3 tests/acting_shoot.py "$exe" --result rodaje
python3 tests/acting_revise.py "$exe" --result rodaje --tokens
```

El último indicador requiere tiktoken. Puedes quitarlo para probar sólo la edición. La [prueba de Ubuntu ARM](../../.github/workflows/lumen-iris-vivo.yml) incluye la referencia sin el nuevo ajuste, la comprobación del audio y la edición sin caché.
