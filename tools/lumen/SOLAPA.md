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

### Límite conocido en el andén

La prueba de regresión de Mara con la opción experimental `--solapa` falla en `tests/lumen_actuar.py` en la toma de referencia. La primera fila con cambios en la película se desplaza de 254 a 263. Se conserva el control exacto de la fila 254 y los 98 cuadros de giro. Usa la versión sin `--solapa` para reproducir la actuación original del andén. Falta validar si ese cambio preserva el contorno de todas las caras.
