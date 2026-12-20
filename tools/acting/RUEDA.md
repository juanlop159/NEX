# Del texto al retrato con sonido · beta

También puedes [ajustar una toma y probar el registro de iris](AJUSTA.md).

Desde la raíz del repositorio, usa un asistente que tenga una terminal. Elige una persona del reparto o escribe una descripción breve en inglés. Para la dirección usa la [gramática de gestos y música](README.md). Un ejemplo para pedirle al asistente es «Genera un primer plano de Luz en un club de jazz de noche. Mira alerta a la derecha, duda al girar hacia la izquierda y termina de frente sonriendo. Usa cuerdas. Enséñame el plan antes de gastar cómputo».

Prepara un entorno aislado con las [dependencias de Toma](../lumen/TOMA.md), FFmpeg y el binario con escenas. Para generar, prepara también [los modelos verificados y sus licencias](../neural/README.md). Los pesos se obtienen aparte. Se puede añadir `--weights RUTA` si están fuera de la ruta habitual.

```sh
sh build.sh --scene
linea='der17 alerta izq15 duda frente sonrie cuerdas'
lugar='small jazz club stage, grand piano, amber lamps, midnight'
./rueda Luz "$linea" --seed 5957 --place "$lugar" --volumen
./rueda Luz "$linea" --seed 5957 --place "$lugar" --volumen --metal 58 -o rodaje
```

La primera llamada a `rueda` imprime el plan sin gastar pasos de difusión. Usa una carpeta nueva para la segunda. En Linux cambia `--metal 58` por `--cpu 58`. El presupuesto comprende 20 evaluaciones U-Net de retrato y 38 de preparación nocturna. Si falla la detección de la cara o los ojos, inspecciona `rodaje/foto/subject.png` y cambia la semilla en otra carpeta. Si una ejecución se interrumpe, conserva sus archivos y repite la misma orden con `--reanudar` y el presupuesto pendiente. Usa 38 si ya se aceptó la foto y 0 si también está listo el escenario. Una petición distinta debe ir en otra carpeta.

Abre `rodaje/toma/film.mp4`. En esa misma carpeta quedan los PNG originales, la mezcla estéreo de 48 kHz en `resonance.wav`, las pistas de música, ambiente y acento y la partitura `cue.json`. En esta prueba se generaron 160 cuadros de 512 × 512 a 20 fps. El programa de dirección calcula el giro, los párpados, los reflejos y la partitura a partir de los estados ya preparados. Prueba otro gesto sin volver a ejecutar el modelo.

```sh
./dirige rodaje/noche 'der14 duda izq15 duda frente sonrie cuerdas' --reflejos --parpado --volumen --cache rodaje/cache -o cambio
```

En la prueba con Luz se recuperaron 60 de 160 cuadros. El MP4 fue idéntico al de la edición calculada desde cero. Un cambio exclusivo de música recuperó los 160. Una interrupción después de 17 cuadros permitió continuar sin repetir difusión. La orden completa de Luz pasó de 85 a 50 tokens de entrada y la de Nai de 81 a 46 en `o200k_base`. Se cuentan solo las órdenes equivalentes medidas en [la prueba reproducible](../../tests/acting_shoot_tokens.py). El coste del chat depende del asistente y sus respuestas.

## Qué cambia al girar

| Puerto, control | Puerto, con volumen | Giro opuesto |
|---|---|---|
| ![Control](measurements/volume/original.png) | ![Giro](measurements/volume/puerto-28.png) | ![Vuelta](measurements/volume/puerto-98.png) |

| Librería | Club | Contraplano del giro |
|---|---|---|
| ![Eli](measurements/volume/libreria-76.png) | ![Luz](measurements/volume/luz-23.png) | ![Luz gira](measurements/volume/luz-76.png) |

| Cine, primera petición | Mismo rostro, escenario regenerado |
|---|---|
| ![Entrada](measurements/volume/sala-23.png) | ![Interior](measurements/volume/interior-23.png) |

`--volumen` es experimental. [El programa NEX](inertia.nex) mueve tres masas acopladas según la aceleración angular. [El transporte de píxeles](transport.py) usa las orientaciones locales del retrato para limitar la deformación lateral, anclar la prenda y conservar la trayectoria central. La foto de origen aporta una sola vista. El sistema no reconstruye orejas ocultas, pelo individual ni perfiles completos.

[Seis comparaciones en Metal](measurements/volume/report.json) cubren 1 200 cuadros de salida y cuatro identidades. La desviación máxima del mapa en el centro de la cara fue inferior a 0.000001 px frente al control. Esa cifra mide coordenadas, no parecido humano. El primer prototipo perdió los cuatro grupos en revisión ciega. El segundo ganó tres de cinco, perdió uno y empató otro. Dos grupos favorables usaban la misma persona. El segundo escenario del cine se añadió después y queda fuera de la votación. La sonrisa de Luz aún domina los cambios de expresión y la petición de un piano de cola no garantizó que apareciera en el fondo. En una toma adicional de Eli en un faro, la lámpara rodea la cabeza y aparece una segunda marca oscura junto al iris durante el giro. Conviene revisar la foto y el video antes de compartirlos.

Para repetir las comprobaciones locales usa el ejecutable de tu plataforma.

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_shoot.py "$exe" --result rodaje
python3 tests/acting_volume.py "$exe"
python3 tests/acting_movie.py "$exe" rodaje/noche "$linea" rodaje/toma --edit cambio
```
