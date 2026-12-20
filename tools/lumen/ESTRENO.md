# Estreno e Iris · beta de dos personajes

Para una IA con terminal o una persona que quiera rodar una conversación nocturna. Elige tren o muelle, dos personajes y las señales que admite [Faro](../beacon/README.md). El video dura 14 segundos, con 280 cuadros de 704 × 396 a 20 fps. Se sintetizan los retratos y las vistas laterales. NEX anima la geometría, dirige la mirada, calcula la luz, compone y mezcla el sonido. La identidad puede cambiar al girar. El sistema todavía no interpreta escenas arbitrarias.

Para estudiar la mirada en una toma ya dirigida, ejecuta `./iris cine --film -o ojos`. Consulta [Iris y Anillo](ANILLO.md) para comparar los reflejos de la iluminación nocturna y las pupilas al girar.

Con una película de Iris y el proyecto dirigido puedes unir el giro y la reapertura en un solo montaje con `./estreno cine --iris ojos --master -o final`. Consulta [Arco y montaje](ARCO.md) para separar la luz del párpado y comprobar el resultado.

Para integrar los párpados y la iluminación en el mismo comando usa [Arco y Pivote](PIVOTE.md). Ambas opciones son independientes.

Prueba [Foco y Retrato](FOCO.md) para corregir el fondo junto a la mejilla en el contraplano o llevar una cara por dos ambientes nocturnos.

## De una frase al video

Prepara el [entorno de Toma](TOMA.md) con los [pesos verificados](../neural/README.md) en el equipo que ejecutará la orden. Una IA necesita acceso a ese equipo o a un entorno compatible. La prueba de CPU usa Linux ARM. La prueba de Metal usa Apple silicon. El primer comando de Estreno calcula el presupuesto antes de rodar.

```sh
sh build.sh --scene
./estreno 'Luz Eli muelle cuerdas+asiente+pulso'
./estreno 'Luz Eli muelle cuerdas+asiente+pulso' --cpu 292 --solapa --master -o cine
```

Sustituye 292 por el máximo del plan y elige `--cpu`, `--metal` o `--cuda` según el motor configurado. Con el reparto en caché el máximo puede ser cero. Para guardar fuera del disco interno usa rutas independientes en `--cache`, `--weights` y `-o`. La descarga de modelos es independiente del comando. CUDA queda pendiente de prueba en esta tanda.

Abre **cine/kit/film.mp4**. En esa misma carpeta están las fotos PNG de la última actuación, las pistas estéreo a 48 kHz de música, ambiente, acento y mezcla, el manifiesto y, si pediste `--master`, la copia del máster FFV1 con PCM. El reloj empieza en cero. Un cuadro equivale a 50 ms o 2 400 pares de muestras. En la selección automática, [premiere.nex](premiere.nex) deja margen para los cortes y los parpadeos y pondera el acento, la expresión y la diferencia RGB con la toma nocturna. Para elegir el orden tú, añade `-f 191,22,156`.

El presupuesto neuronal real del proceso completo sale por stdout. El campo `unet` del manifiesto mide solo la entrega. Se conservan las tomas intermedias para poder auditarlas. Reserva varios GB por trabajo. Cada salida necesita una carpeta nueva. La publicación atómica se limita al kit. Si falla una etapa, quedan los pases anteriores.

## Aprovechar los pases guardados

```sh
./estreno set --solapa --master -o otra
./estreno set --natural -o original
./estreno cine/set cine/actuacion cine/apertura -f 57,156 -o dos-fotos
./estreno cine/set cine/actuacion -o antes-de-reabrir
```

Una ruta de toma sin presupuesto usa el reparto y el decodificador para crear la actuación. Sin `--natural`, dirige a los dos actores y ajusta la reapertura de los ojos. [Solapa](SOLAPA.md) añade un segundo pase geométrico que separa la iluminación central de los movimientos laterales del cuello. Las dos últimas órdenes reutilizan actuaciones completas con el mismo ejecutable, sin acceder a pesos ni repetir la difusión. El kit contiene copias verificadas. La comprobación enlaza las huellas de origen, la toma nocturna, la actuación y la reapertura solicitada. Verifica cuadro por cuadro el máster contra los PNG y la mezcla original. La procedencia asume recibos locales de confianza.

## Cuando el acento cae en un corte

La dirección automática de `./actuar --contraplano` y `./estreno` comprueba quién está en pantalla en el momento del acento. Usa las posiciones calculadas por [reaction.nex](reaction.nex) para colocar una señal de 21 cuadros en el mismo plano. Busca el centro más próximo con el ojo abierto y conserva el acento dentro del intervalo. En caso de empate elige el centro anterior. Los gestos de regreso de cada actor mantienen sus propias marcas. El recibo de actuación guarda el acento, el centro elegido, el actor y la huella del programa en `identity.reaction`.

Una orden explícita a `./ojos` sigue exigiendo que el intervalo pertenezca al personaje solicitado. La dirección automática se detiene si no hay una ventana válida en los primeros dos planos. Si el acento ya está en un plano de regreso, dirige la mirada explícitamente. Se conserva el audio en las cuatro pistas.

```sh
./estreno 'Luz Eli muelle cuerdas+asiente+pulso+lento+bruma' --metal 292 --solapa --master -o lento
python3 tests/lumen_reaction.py bin/nex-darwin-arm64 --slow lento/set lento/actuacion
```

En esta toma el acento cae en la muestra 196 800, justo al entrar Eli en el cuadro 82. La ventana del contraplano ocupa los cuadros 82 a 102, con centro en el 92. En la toma habitual del andén la primera señal sigue en el cuadro 57 de Mara.

Si una versión anterior ya terminó `lento/set` antes de fallar en la actuación, recupérala con `./estreno lento/set --solapa --master -o otra` y el mismo reparto. Comprueba el resultado con `python3 tests/lumen_reaction.py bin/nex-darwin-arm64 --slow lento/set otra/actuacion`. Puedes correr la verificación sintética en ambos motores omitiendo `--slow` y las carpetas.

## Prueba de óptica separada

```sh
./iris cine/set cine/actuacion -f 57,78,120,156 -o fotos
./iris cine/set cine/actuacion --film -o estudio
```

Usa el mismo reparto. Si se reutilizó un pase ocular externo, indica `--ojos RUTA`. Compara **cine/actuacion/final/film.mp4** y **estudio/film.mp4**. Ambos se sitúan antes de la reapertura opcional. La variante deja intactos los párpados en movimiento. [bundle.nex](bundle.nex) estima cuánto se comprime el haz local después de descontar la perspectiva de la cabeza. Limita la ampliación a 1.5 veces, conserva el rayo central y vuelve a calcular refracción, dos fuentes de luz y película lagrimal en los ojos abiertos. Puede suavizar el destello del ojo lejano. Se mantiene fuera de la salida automática.

### Evidencia del andén con bruma

Estas fotos proceden de la toma indicada abajo, con el código de actuación de `4500f89` y la prueba de Iris de esta rama. Abre los PNG para comparar a resolución nativa. El cuadro 78 es uno de los empates del ensayo ciego.

| Cuadro | Actuación | Iris |
| --- | --- | --- |
| 57 · giro | [Control](measurements/iris/control-057.png) | [Corrección](measurements/iris/iris-057.png) |
| 78 · ojo lejano | [Control](measurements/iris/control-078.png) | [Corrección](measurements/iris/iris-078.png) |
| 120 · reflejo | [Control](measurements/iris/control-120.png) | [Corrección](measurements/iris/iris-120.png) |
| 156 · gesto | [Control](measurements/iris/control-156.png) | [Corrección](measurements/iris/iris-156.png) |

```sh
./estreno 'Mara y Eli se miran en el andén cuerdas+asiente+pulso+bruma' \
  --new 'adult woman with short dark curls, amber eyes, arched brows, burgundy wool coat' \
  --seed 6827 --metal 292 --master -o anden
./iris anden/set anden/actuacion --film -o rayos
```

En Apple M4 se reutilizó el reparto verificado con presupuesto cero. Hubo cambios en 76 cuadros de cada actor. Se conservaron 30 cuadros de párpados y 75 frontales con los ojos abiertos. En 214 ojos vistos a 25° o más, la mediana de la relación de escalas de la proyección local pasó de 1.293 a 1.000. Esta cifra mide geometría. En una revisión visual ciega de nueve pares se prefirió la corrección en cinco y hubo cuatro empates. Es una muestra pequeña con un único evaluador asistido. Persisten la pupila estrecha en algunos giros, el pelo estirado de Eli y la bruma que corta la barbilla.

## Repetir las comprobaciones

```sh
exe=bin/nex-darwin-arm64
python3 tests/lumen_premiere_check.py "$exe"
python3 tests/lumen_bundle.py "$exe"
python3 tests/lumen_actuar.py cine/set cine/actuacion
python3 tests/lumen_estreno.py cine/set cine/actuacion cine/kit --apertura cine/apertura --master
python3 tests/lumen_bundle.py "$exe" --film cine/set cine/actuacion estudio --stills fotos
```

En Ubuntu ARM cambia el ejecutable a `bin/nex-linux-arm64`. El [flujo de validación](../../.github/workflows/lumen-estreno.yml) parte de un reparto vacío. Para medir únicamente el texto de órdenes equivalentes con tiktoken, ejecuta `python3 tests/lumen_estreno_tokens.py`. En `o200k_base` la orden dirigida baja de 66 a 30 tokens desde la frase y de 40 a 12 desde la toma. El costo del cómputo, los mensajes del chat y las respuestas de herramientas se contabilizan aparte.
