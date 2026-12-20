# Actuar · una toma nocturna con dos direcciones de mirada

Una IA con terminal puede terminar una actuación de NEX con la mandíbula unida al giro de la cabeza. La orden más corta conserva el brillo y la dirección de los ojos de la toma nocturna. El contraplano permite que la mirada de ambos personajes converja hacia marcas simétricas al oír el acento y al regresar al plano.

Si la ropa o los aretes acompañan el giro, prueba [la protección lateral](SOLAPA.md) con `./actuar set --solapa -o cine`. Es una opción experimental.

## Desde texto

Usa una copia de la rama `beta/lumen-ensamble`. Instala los [requisitos de Toma](TOMA.md) en un equipo autorizado con Go, Python 3.11, NumPy, Pillow, OpenCV, FFmpeg y ffprobe, el motor neuronal y los pesos verificados. Los pesos tienen sus propias condiciones de uso. Para ejecutar en Linux con PyTorch sustituye `--metal` por `--cpu`. La validación de este ensamble se hizo en Apple silicon con MLX.

```sh
sh build.sh --scene
./toma 'Mara y Eli se miran en el andén cuerdas+asiente+pulso' \
  --new 'adult woman with short dark curls, amber eyes, arched brows, burgundy wool coat' \
  --seed 6827 --metal 292 -o set
./actuar set -o cine
python3 tests/lumen_actuar.py set cine
```

Abre **cine/final/film.mp4**. En la misma carpeta encontrarás el máster **master.mkv** en FFV1 con PCM, 280 PNG, cuatro WAV y las huellas de la ejecución en **result.json**. Conserva el directorio del reparto. Si lo creaste con `--cache cast`, usa el mismo argumento también en `./actuar`. Para una prueba sin pesos está la [escena del muelle](PUNTO.md).

## Cambiar la intención sin volver a generar el reparto

```sh
./actuar set --contraplano -o dirigido
python3 tests/lumen_actuar.py set dirigido
```

Conserva los componentes en `dirigido/ojos` y `dirigido/menton`. Si ya existen pases completos verificados, puedes repetir el acabado en nuevas carpetas con el mismo binario y los materiales de reparto.

```sh
./actuar set --menton dirigido/menton -o otra
./actuar set --pases dirigido/ojos dirigido/menton -o otra-dirigida
```

El pase de [mandíbula](MANDIBULA.md) debe tener intensidad 100 y corresponder al protagonista. El pase de [ojos](PUNTO.md) requiere las marcas `p8/3/0@acento,p8/3/0@regreso:65` y `p8/-3/0@regreso:65`, con pestañas, máster y fuente RGB original. Se comprueban el reparto, las posiciones, las órdenes, las versiones del motor y los archivos. No se acepta la versión central `--fijar 8` en lugar de esos pases.

En los cuadros afectados se vuelve a proyectar la superficie, con la nueva rotación y la cobertura de piel anterior. Se recalculan material, iluminación y, si se pidieron, las córneas y los párpados. Se comprueba la coincidencia exacta de los píxeles que cambió el pase ocular. Se reutiliza la banda sonora original. El resultado depende de la identidad que produjo el modelo y del ajuste inicial de la malla.

Para estabilizar la luz durante la reapertura de los párpados en el contraplano usa [Parpadeo](PARPADEO.md) con `./parpadeo set dirigido -o suave`.

## Comparación con los mismos actores y el mismo sonido

| Momento | Mirada de la escena | Contraplano |
| --- | --- | --- |
| Mara 057 | ![Mara 057, escena](measurements/ensemble/original-057.png) | ![Mara 057, dirigida](measurements/ensemble/directed-057.png) |
| Mara 156 | ![Mara 156, escena](measurements/ensemble/original-156.png) | ![Mara 156, dirigida](measurements/ensemble/directed-156.png) |
| Mara 189 | ![Mara 189, escena](measurements/ensemble/original-189.png) | ![Mara 189, dirigida](measurements/ensemble/directed-189.png) |
| Eli 221 | ![Eli 221, escena](measurements/ensemble/original-221.png) | ![Eli 221, dirigida](measurements/ensemble/directed-221.png) |

En la revisión ciega de estos cuatro pares y sus ventanas de 21 fotogramas se prefirió la mirada de escena en los cuatro casos, por poco en 189. Por eso se mantiene como opción inicial. El contraplano ayudó cuando se comparó contra una mirada paralela a la cámara, pero en esta escena la mirada original comunica mejor a quién mira cada personaje. El riesgo más claro del contraplano es el salto del reflejo en el ojo de Eli tras el parpadeo. El mentón de Mara aún termina en punta y pierde textura en la sombra. Falta repetir con otros encuadres y actores.

En la prueba local de 14 s a 20 fps se recalcularon 98 cuadros. El contraplano mantuvo idénticos los 345 268 píxeles intervenidos por la revisión ocular en el conjunto de la película. Se verificaron ambos másteres contra todos los cuadros y las 672 000 muestras estéreo. La revisión no ejecutó pasos U-Net. El decodificador neuronal se usa al crear el pase de mandíbula.

El ensayo opcional `python3 tests/lumen_actuar_tokens.py` con tiktoken 0.12.0, o200k_base, obtuvo 26 → 7 tokens para la mirada original y 77 → 11 para el contraplano al comparar las órdenes completas con el atajo, con las rutas predeterminadas. Los conteos excluyen el texto del usuario, respuestas del asistente, generación inicial y cómputo.

### Para un asistente con acceso a los archivos

> Usa NEX en la rama beta/lumen-ensamble. Comprueba si tienes una toma y su reparto. Si ya existen, usa ./actuar y conserva el sonido. Si faltan los pesos, prueba la escena del muelle y di qué material usaste. Devuélveme el MP4, el cuadro de la sonrisa y el resultado de la verificación. Señala si los ojos dejan de mirar a la otra persona.
