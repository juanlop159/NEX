# Parpadeo · luz en la reapertura

Al separar el párpado de la córnea, el último instante entrecerrado podía recuperar por un cuadro el reflejo de la mirada original. En el plano de Eli la luz desaparecía 50 ms después. `./parpadeo` corrige ese instante en el [contraplano de Actuar](ACTUAR.md). Es una operación opcional sobre una película terminada.

## Uso desde una terminal

Partiendo de la toma `set` y del mismo reparto que usó [Actuar](ACTUAR.md), conserva el ejecutable y los programas de la toma.

```sh
./actuar set --contraplano -o dirigido
./parpadeo set dirigido -o suave
python3 tests/lumen_reopen.py bin/nex-darwin-arm64 --film set dirigido suave
```

Si ya tienes `dirigido`, omite la primera orden. Si diste un directorio de reparto con `--cache cast`, añade ese argumento a las tres órdenes. En Ubuntu sustituye el nombre del ejecutable por el que produjo `sh build.sh --scene`. Abre `suave/film.mp4`. La carpeta también contiene 280 PNG, las cuatro pistas, el máster FFV1 con audio PCM y el recibo `result.json`. La película anterior se conserva. La nueva etapa usa el material existente sin cargar pesos ni ejecutar difusión. Requiere disponer del siguiente cuadro, así que se usa en montaje.

[reopen.nex](reopen.nex) recibe el calendario de [lash.nex](lash.nex). Selecciona la salida parcial al final del parpadeo sólo si la siguiente muestra ya está abierta y corresponde al mismo actor. El programa calcula el peso complementario de la capa de pestañas. El operador reconstruye los dos mapas de la cara, localiza el iris y muestrea el material de la primera apertura completa en las coordenadas de cada ojo. El borde de los párpados, la visibilidad y la validez de la proyección limitan la mezcla. Puede suavizar detalle fino o anticipar un cambio de luz que coincida exactamente con la apertura. Revisa a velocidad normal antes de elegir la versión.

## Ejemplo de Eli a los 11.45 s

| Antes | Después |
| --- | --- |
| ![Control en 229](measurements/opening/before-229.png) | ![Reapertura en 229](measurements/opening/after-229.png) |

En el ojo a la derecha de la pantalla, el pico de brillo en los cuadros 228, 229 y 230 pasó de 95, 178, 74 a 95, 73, 74 sobre 255. En el MP4 pasó de 96, 182, 72 a 95, 74, 72. Medición de esta toma en un rectángulo de 20 × 14 px con origen (450,159), sin umbral general para otros intérpretes. El [cuadro previo](measurements/opening/before-228.png) y el [siguiente](measurements/opening/before-230.png) permanecieron idénticos en PNG.

En la Mac M4, el ensayo con Mara y Eli tardó 15.06 s y registró 189 317 120 bytes residentes. Cambiaron 5 114 píxeles entre los cuadros 22, 73, 129, 173, 229 y 273. Los otros 274 PNG coincidieron byte por byte. El cotejo incluyó los 280 cuadros decodificados del máster y 672 000 muestras estéreo. Una segunda ejecución produjo el mismo MP4 y el mismo máster. La revisión ciega de seis pares de secuencias cortas prefirió la corrección en los seis momentos. Falta medir más parpadeos, oclusiones y cambios de iluminación.

## Pruebas independientes

```sh
python3 tests/lumen_reopen_peak.py
python3 tests/lumen_reopen.py bin/nex-darwin-arm64
```

La primera usa las imágenes incluidas. La segunda ejecuta cinco secuencias y diez rechazos en cada motor. La prueba con `--film` también coteja la región, los cuadros, las pistas y el máster de una actuación nueva. Sólo para el mismo material del ejemplo se puede ejecutar `python3 tests/lumen_reopen_peak.py --film dirigido suave`. Para comprobar rechazos de procedencia utiliza `python3 tests/lumen_reopen_guard.py set reparto dirigido cine otra_toma`, donde `cine` conserva la mirada de escena y `otra_toma` es una toma distinta.
