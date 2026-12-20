# Solapa · girar la cabeza y mantener quieta la ropa

Para un asistente con terminal que ya tiene una [toma](TOMA.md), el mismo ejecutable, el reparto y el decodificador local. La opción experimental `--solapa` de [Actuar](ACTUAR.md) concentra la rotación adicional en la zona central de la mandíbula. Conserva la dirección de mirada de la toma por omisión.

```sh
./actuar set --solapa -o cine
python3 tests/lumen_actuar.py set cine
```

Abre `cine/final/film.mp4`. Si creaste la toma con `--cache cast`, añade ese argumento a las órdenes que usan el reparto. Conserva los pases y genera cada revisión en una carpeta nueva. Cuando cambie el código de la mandíbula, vuelve a calcular ese pase. Las firmas de los programas forman parte de las comprobaciones.

## Prueba con Luz y Eli en el muelle

El caso de estudio usa `./toma 'Luz Eli muelle cuerdas+asiente+pulso'`. El plan indica el tope de pasos según tu reparto. Para rodar, añade `--metal N -o set` o `--cpu N -o set` sustituyendo N por el tope del plan. Para repetir el control completo con ese reparto, ejecuta también lo siguiente.

```sh
./actuar set -o completo
./actuar set --solapa --contraplano -o dirigido
./parpadeo set dirigido -o suave
python3 tests/lumen_collar.py bin/nex-darwin-arm64 --luz set completo cine
python3 tests/lumen_actuar.py set dirigido
python3 tests/lumen_reopen.py bin/nex-darwin-arm64 --film set dirigido suave
```

En otro sistema apunta al binario de la plataforma. También puedes reutilizar un pase ocular de un contraplano validado con un pase de mandíbula nuevo. Por ejemplo, `./actuar set --solapa --pases dirigido/ojos cine/menton -o repeticion`. La prueba de color está calibrada para la chaqueta ocre y el arete turquesa concretos de Luz en la Mac. Un reparto diferente puede dar otras prendas aunque el texto y la semilla coincidan.

## Qué se vio en el muelle

| Giro con toda la mandíbula | Giro con protección lateral |
| --- | --- |
| ![Luz, giro anterior](measurements/collar/full-156.png) | ![Luz, giro localizado](measurements/collar/limited-156.png) |

El [cuadro de la toma de partida](measurements/collar/source-156.png) pierde la forma del mentón al sonreír. Al aumentar el giro se desplazaron el arete y la solapa. En los cuadros 57, 156 y 189, el borde de la tela a la altura 300 avanzó 23, 34 y 24 px respecto al punto de partida. Con la rotación localizada las diferencias fueron 1, 0 y 1 px. El punto de color del arete a la altura 265 volvió a su posición original en las tres muestras. Estas mediciones acotan una regresión en una escena. La luz puede cambiar la posición estimada de un borde y las transiciones en la sombra del cuello aún merecen revisión.

[collar.nex](collar.nex) calcula la contribución de los 321 meridianos de la malla a cada anillo. El centro conserva el giro. La contribución adicional disminuye entre el 27 y el 81 % del semiancho local. Se conserva el campo de cobertura y se limita el cambio de iluminación a partir de la altura de los labios en coordenadas de la cara. El cálculo ocular mantiene la proyección del actor original, incluso al tomar las muestras de párpado cerrado.

En la primera prueba, el ensamble dirigido se detuvo al detectar una diferencia en el cuadro 69. El cambio de la malla usada para el párpado afectaba seis píxeles en 69, ocho en 72 y uno en 172. Ahora los 293 801 píxeles del pase ocular de esta escena coinciden exactamente. Los controles de igualdad se conservan.

Para comprobar sólo la geometría, `python3 tests/lumen_collar.py bin/nex-darwin-arm64` usa los dos motores y las dos mallas incluidas en el proyecto. La prueba completa de la ropa se hizo en Apple M4. Los movimientos de cuello, prendas y accesorios no se simulan de manera independiente.

### Iluminación de la boca y control de vestuario

En `4500f89`, la primera fila con cambios pasó de 254 a 263 en la toma original de Mara. El primer cambio del control era un solo nivel de color en un píxel del cuadro 191. La luz difusa de la mandíbula completa alcanzaba el labio aun cuando la geometría superior permanecía quieta.

Esta rama calcula la iluminación en dos proyecciones de la misma toma. Una conserva la rotación de la cara y la otra atenúa la de los laterales. [La combinación](silhouette.py) usa la profundidad de la cabeza, la nariz, el labio y los meridianos de [collar.nex](collar.nex). La proyección ocular sigue siendo independiente. Se conserva la primera fila 254 y los 98 cuadros en la prueba original de Mara tanto con la mirada natural como con la dirigida. El arete se conserva y la solapa queda a un píxel o menos del control en los tres cuadros de Luz.

El coste adicional es un pase completo de mandíbula y una segunda evaluación de la luz en los cuadros de giro. Se reutiliza el reparto sin repetir la difusión. Cuando guardes los dos pases puedes ejecutar `./actuar set --solapa --menton cine/menton --entero cine/entero -o repeticion`. Para dirigir la mirada sustituye `--menton cine/menton` por `--pases dirigido/ojos cine/menton`. Si omites `--entero`, el pase se vuelve a calcular con los pesos locales. Las dos proyecciones tienen que coincidir en toma, actor, intensidad, ejecutable y versiones de los programas.
