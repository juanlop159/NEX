# Tres miradas en el andén

[Película de 8 segundos](eli/film.mp4) · [Mezcla estéreo](eli/mix.wav) · [Recibo](eli/result.json) · [Guía de Cine](../../CINE.md)

| Primer giro | Contracampo de la mirada | Regreso |
|---|---|---|
| [![Primer giro](eli/23.png)](eli/23.png) | [![Segundo giro](eli/75.png)](eli/75.png) | [![Regreso](eli/130.png)](eli/130.png) |
| 1.15 s | 3.75 s | 6.50 s |

## Prueba sin pesos ni acceso a la Mac original

Con esta revisión, el ejecutable de escena para tu plataforma y el entorno descrito en la guía, desde la raíz del repositorio ejecuta lo siguiente.

```sh
sh build.sh --scene
./accion --check tools/acting/study/shutter/eli --sha 7027d0298e1dda35ba594faa5db7d2792441b00c60e24b2a07bac9a3503ee55f
python3 tests/acting_action.py ./accion tools/acting/study/shutter/eli
```

El primer comando compila. Puedes omitirlo si ya tienes el ejecutable de escena. El segundo verifica la entrega y debe devolver `{"frames":160,"photos":[23,75,130],"unet":0}`. El tercero ensaya rechazos sobre copias temporales. El hash sólo es confiable si conoces la procedencia de esta revisión. No instales nada sin autorización.

La película procede de un rodaje sintético previo de Eli. En una Mac con Apple silicon, el kit de `ec71b367804218545d80b69b2b1c860856b7d712` repitió la actuación con gesto, dos lugares preparados y una señal de andén. La salida de `accion` conserva exactamente el MP4, los tres PNG y el WAV correspondientes a la ruta manual. El comando antiguo sigue siendo útil si necesitas todas las capas y los PNG intermedios. La beta siguiente avisa si un ojo tiene poco contraste. La lectura se probó con ffprobe 6.1.1 y 8.1 en macOS. La prueba externa está en el flujo de Ubuntu ARM de esta rama. Los pesos tienen licencias separadas y no se distribuyen.

## Por qué se adelanta la segunda foto

El cuadro 76 coincide con el segundo gesto. Una raya azul de lluvia atraviesa un ojo. La ventana de 17 opciones conserva la pose y elige 75. Los otros dos instantes se quedan donde los pidió quien dirigió. El movimiento, la lluvia en el video y la partitura siguen en su sitio. El programa [shutter.nex](../../shutter.nex) recibe dos medidas de detalle y una de recorte por ojo, la proximidad al gesto, el movimiento local y el cierre del párpado. Se limita a su propio plano y al intervalo más próximo a ese gesto. Conserva el centro con un margen de 0.01. No reconoce identidades ni emociones. La evidencia es una prueba acotada a retratos con geometría registrada.

## Coste del intercambio

Cada fila suma órdenes normalizadas a rutas cortas equivalentes y stdout real, incluidos los saltos de línea finales. Se cuenta cada mensaje por separado con tiktoken 0.12.0 y o200k_base.

| Ruta | Entrada | Respuesta | Total |
|---|---:|---:|---:|
| `./dirige -gr r -o t` y `./plano r/noche t -qsv v -o w` | 23 | 120 | 143 |
| `./accion r o -sv v` | 7 | 18 | 25 |
| La misma acción y `./accion --check o` | 12 | 36 | 48 |

Repite la cuenta con `python3 tests/acting_action_tokens.py tools/acting/study/shutter/exchanges` si ya tienes tiktoken y su vocabulario. La comparación usa la salida estándar de éxito de ambas rutas. Redirigir la salida de las herramientas o cambiar de tokenizador cambia el resultado. No incluye el mensaje del usuario, razonamiento, protocolo, visión, reintentos ni inferencia. No establece un ahorro de facturación o tiempo.
