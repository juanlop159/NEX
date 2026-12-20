# Medianoche en la estación

Beta de un objeto animado en un plano de NEX. Pídele a un asistente que tenga acceso al repositorio, una terminal, FFmpeg y un ejecutor compatible lo siguiente.

> En el andén, la pasajera mira a ambos lados. Haz que den las doce cuatro segundos después del inicio. Quiero lluvia, reloj de latón y luz cálida. Conserva la identidad y el piano. Enséñame el giro, el parpadeo y el instante de las doce.

![Giro y reloj al inicio de la segunda toma](measurements/dial/sala.png)

[Antes](measurements/dial/sala-base.png) · [Cruce de las doce en el otro fondo](measurements/dial/anden.png) · [Medidas](measurements/dial/results.json)

## Desde texto o desde una actuación guardada

Desde la raíz, prepara el ejecutor con `sh build.sh --scene` y sigue las [dependencias y licencias de los pesos](../neural/README.md). En Linux ARM usa `--cpu` en la primera orden. Los pesos se obtienen aparte. Si ya tienes una [actuación compatible](FIBER.md), empieza en la segunda orden.

```sh
./rueda 'adult woman, short curly black hair, red scarf, dark wool coat' \
  'izq16 duda der17 alerta frente calma piano' --seed 5957 \
  --place 'railway station, brass clock, amber light, midnight' \
  --cine --contorno --rain --side -1 --metal 58 -o estacion
./plano estacion -fr 235956
./plano estacion -fmr 235956 -c lista -o fotos
./plano estacion -fr 235956 --foto 79,80,81 -c lista -o cruce
./plano estacion -fr 235956 -c lista -o ancho
```

Abre `ancho/film.mp4`. La orden sin salida imprime cámara y anclaje. Cada salida necesita una carpeta nueva. Repite una exportación interrumpida con la misma caché y los mismos argumentos. Para cambiar la hora, usa una caché nueva. Conserva la carpeta completa del rodaje, incluido `estacion/cache/identity.json`, si vas a usar `./ajusta`.

```sh
./ajusta estacion --lugar 'amber railway hall, large round brass wall clock at midnight' --metal 20 -o sala
./plano sala -fr 101032 -o otro
```

- `-f` aplica la transmisión de luz entre mechones. `-m` entrega ocho cuadros de inspección. `-r` o `--reloj` acepta HHMM, HHMMSS, HH:MM o HH:MM:SS. Sin hora, requiere una sola indicación entre midnight, noon, medianoche y mediodía en el lugar.
- El detector busca un círculo frontal con borde y marcas radiales en la placa de 512 × 512 cuando el lugar menciona clock, clockface o reloj. Puede equivocarse con otra forma circular. Revisa el anclaje. Sin candidato único, usa por ejemplo `--esfera 324,174,98` con `-r`. Es el centro y radio en píxeles de la placa del primer ejemplo en esta Mac. El radio admite de 36 a 160 px y la esfera debe caber en la cámara. La colocación manual es explícita y puede sustituir otro objeto.
- `dial.nex` genera las cifras, el metal y las tres direcciones a 20 Hz desde el tiempo absoluto. El anfitrión proyecta las manecillas, los reflejos en el cristal y la sombra en RGB lineal antes de integrar cabello y lluvia. Es un reloj nuevo sobre el fondo de SD 1.5. No descifra cifras deformadas ni resuelve perspectiva oblicua. La luz es local al muro.
- Con `./plano estacion -fmr -o fotos` se obtuvieron los mismos ocho PNG de medianoche que al especificar hora, región y cuadros. Con o200k_base esas dos órdenes ocupan 10 y 46 tokens respectivamente. Solo se midió la línea de comandos.

## Prueba local en Apple silicon

En dos fondos generados a partir de texto para la misma actriz, el control sin reloj y su variante compartieron cámara, semilla, audio y gestos. Las dos exportaciones de 160 cuadros midieron errores máximos de 0.432° y 0.313° o menos en el segundero al decodificar H.264. Se conservaron los 376 paquetes AAC por toma y todos los píxeles de los ojos y la boca en los PNG. El giro cubre de −16° a +17°. Estos resultados verifican conservación de la toma, sin probar identidad en poses arbitrarias. Un jurado independiente eligió ambas variantes en 16 fotos y puntuó la selección con 7/10. Persiste una discontinuidad de la prenda en el hombro. La prueba en Ubuntu se registra por separado.

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_dial.py "$exe"
python3 tests/acting_dial_movie.py --self-test
./plano estacion -f -o control
python3 tests/acting_dial_movie.py "$exe" estacion/noche estacion/toma control ancho
```

La última prueba espera los dos ojos visibles, protagonista opaco y un reloj despejado con segundero rojo legible. La duración y los límites de error se comprueban también en el video. Para Ubuntu ARM cambia la ruta del binario a `bin/nex-linux-arm64`.
