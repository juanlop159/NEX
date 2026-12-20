# Cine portátil para asistentes · beta

Pídele a un asistente con terminal y un ejecutor autorizado que planifique una toma. Puede preparar un archivo JSON pequeño y probar la música antes de usar los modelos. La terminal puede estar en otro equipo. No hay un servicio de cómputo incluido.

> Quiero un adulto con barba y abrigo gris, bajo la lluvia en un andén de noche. Que mire a la izquierda con duda, gire alerta a la derecha y vuelva al frente. Enséñame el plan y la música antes del video. Usa NEX y dime qué parte del pedido no aparece en el resultado.

## Preparar el ejecutor

Elige una copia confiable de esta rama o un kit generado por el [flujo público de prueba](https://github.com/juanlop159/NEX/actions/workflows/lumen-cine.yml). Los artefactos de Actions son temporales y pueden requerir iniciar sesión. No es una versión firmada. Desde el código fuente, usa Go 1.23.x, Python 3.11 y Git. Para crear el kit en la plataforma donde compilas, desde la raíz, usa una salida nueva y selecciona el destino correspondiente al ejecutable.

```sh
sh build.sh --scene
python3 tools/acting/package_cine.py --target linux-arm64 -o ../cine.tgz
```

También se puede usar `linux-amd64` o `darwin-arm64`. No se necesitan Go ni Git para usar el kit extraído. Antes de extraerlo o ejecutar código, comprueba su procedencia y SHA-256 con una fuente confiable. Si tu asistente no dispone de terminal o permisos, puede entregar la dirección, pero debe decir que no ejecutó el rodaje.

En una carpeta vacía, extrae el archivo con permisos estándar y comprueba su inventario. Mantén las salidas fuera de `nex/`. Al terminar puedes volver a verificarlo.

```sh
umask 022
tar -xzf ../cine.tgz
cd nex
python3 -I -B tools/acting/package_cine.py --verify
```

El plan, la música y la prueba óptica requieren Python 3.11, NumPy, Pillow y OpenCV. Usa un entorno aislado. Para un rodaje completo necesitas FFmpeg con H.264 y AAC, ffprobe y los modelos por separado. En Apple silicon se probó MLX 0.32.2. El flujo de Linux especifica PyTorch 2.8.0, safetensors 0.6.2 y packaging 25.0. No descargues pesos ni instales dependencias sin autorización. Las [instrucciones sobre pesos y licencias](https://github.com/juanlop159/NEX/blob/545abd9c42d4013b3e6c991194137904276b50ec/tools/neural/README.md#prepare-the-worker) distinguen SD 1.5 bajo CreativeML Open RAIL-M y TAESD bajo MIT. El sondeo comprueba tres pesos y dos archivos del tokenizador. La disponibilidad de memoria, almacenamiento y tiempo depende del ejecutor.

## Acción · Video, audio y fotos para un asistente

Si ya existe un rodaje Cine de confianza, pide «Entrega el plano final, una foto de cada mirada y la mezcla. Conserva el tiempo de cada indicación y verifica el archivo». Con el mismo ejecutable, los recursos locales de decodificación y un destino nuevo fuera del kit y de las entradas, el asistente puede ejecutar una sola orden.

```sh
./accion ../p/rodaje ../final
```

Se requiere un rodaje completo con contorno aplicado, iris y volumen, antes de añadir gesto. Se conserva la partitura. El asistente recibe un JSON corto con la duración en cuadros, los índices de foto desde cero y el gasto adicional de U-Net. Si aparece `review`, hay instantes con riesgo de cierre ocular o desvío de pose. Si aparece `contrast`, revisa el ojo en sombra. Mide un rango de gris P95 menos P5 menor de 55 niveles en ambos ojos o menor de 55 en uno y del 65 % del otro. Es una alerta experimental sin calibración poblacional. Inspecciona siempre el resultado. Entrega `film.mp4` (896 × 504 a 20 fps), `mix.wav` (48 kHz estéreo), cada `<índice>.png` y `result.json`. La mezcla conserva los bytes de resonance.wav. Las fotos proceden del plano antes de comprimir. No se retoca la cara.

- Se puede indicar `--weights CARPETA`, una clave previa `-m CLAVE` y `-c CACHE` para recuperar cuadros del actor. La cámara se vuelve a calcular. El rodaje inicial y la clave cuestan inferencia. La retoma usa el decodificador, composición y cámara. No sintetiza video por difusión temporal.
- Se admiten `-s` (señal en un andén compatible), `-j` (escenario), `-v LUGARES` o `-d NOCHE1 NOCHE2` y `--faro` con los mismos requisitos de plano. Las opciones de valor variable se ponen al final. Cada salida es exclusiva. Deja espacio temporal para las dos secuencias PNG y sus mezclas.
- Para aprovechar una actuación terminada con `dirige -g` y una línea con gesto, usa `./accion ../noche ../final -t ../actuacion`. Este camino no necesita pesos. Mantén el mismo ejecutable, la noche y los archivos originales.
- Para comprobar una entrega en otro ejecutor con el kit de esa revisión, Python, NumPy, Pillow, OpenCV, FFmpeg y ffprobe, usa `./accion --check ../final --sha "$HUELLA"`. HUELLA es el SHA-256 de result.json obtenido por un canal confiable. No hacen falta pesos ni la noche. Sin huella externa sólo se comprueba la coherencia interna. Los hashes no son firmas.

NEX escoge entre hasta 17 instantes cercanos a cada indicación dentro del mismo plano. Valora el ojo más débil, el cierre, la estabilidad y la desviación del giro. Una mejora marginal deja el centro intacto. Python mide los píxeles en los mapas proyectados y conserva la tabla de candidatos. Esta regla no determina identidad facial, atractivo ni emoción. El receptor repite la elección sobre esas mediciones, compara cada foto con su tiempo del video, contrasta la mezcla con el AAC y verifica sus paquetes y tiempos. La comprobación íntegra de todos los PNG frente a H.264 ocurre al crear el plano. El receptor no dispone de esos PNG descartados.

### Rebote nocturno · opcional

Pide «Que la pared se refleje en el iris mientras gira, sin borrar la sombra». Añade `-l` o `--rebote` a la entrega. Con una actuación ya dirigida y salida nueva basta una orden.

```sh
./accion ../noche ../iluminada -lt ../actuacion
```

Para comparar, usa la misma actuación sin la `l` y otro destino. En cámara, compara `./plano ../noche ../actuacion -q -o ../base` con `./plano ../noche ../actuacion -l -o ../prueba`. Se puede añadir `--foto 23,28,54` para inspeccionar antes de exportar. Usa una caché distinta por configuración. El recibo incluye el reloj de luz y la huella del programa. Conserva la huella externa para detectar cambios.

El ajuste sigue la mirada interpretada y usa la orientación, la luz y el color del lugar en cada instante. Mantiene la asimetría entre ojos y se apaga al cerrar los párpados. Observa particularmente el iris en sombra durante el giro y después de cada corte. El beneficio cambia según la escena. [Comparación a tamaño completo y límites](https://github.com/juanlop159/NEX/tree/beta/lumen-rebote/tools/acting/study/bounce).

## Enlace · dos actuaciones durante un giro

Usa `./enlace noche-a toma-a noche-b toma-b` para buscar una continuación con la misma persona sintética en escenarios y actuaciones distintos, creados en el mismo ejecutor. Emplea tomas completas con `dirige -g`, la misma fuente de retrato y pose, lado, lluvia y clave de boca. Se necesitan al menos tres cuadros seguidos con movimiento del mismo signo y ojos abiertos a ambos lados. Si falla el empalme, cambia la segunda dirección. No se rellenan cuadros a la fuerza.

Añade `-fo muestra` para ocho fotos o `-o final` para entregar también el video y la mezcla estéreo sin inferencia adicional. Usa `./enlace --check final --sha "$HUELLA"` para verificar la entrega con el SHA-256 externo de result.json. Las claves `cut` y `enter` indican el primer cuadro de salida tras el corte y el índice que se tomó del segundo video. [Ejemplo descargable, comandos y mediciones](https://github.com/juanlop159/NEX/tree/beta/lumen-enlace/tools/acting/study/splice).

## Conservar la dirección y ensayar el audio

```sh
./cine Eli 'izq15 duda der12 alerta frente calma pad' --place 'night train platform, wet pavement, red signal light' --rain -o ../p
./cine ../p -a
```

Revisa `../p/job.json` y escucha `../p/audio/resonance.wav`. Puedes compartir sólo el plan con otro ejecutor que tenga la misma revisión y su propio binario. Copia también la carpeta `audio/` si quieres que compruebe que la mezcla y las pistas del video sean idénticas al ensayo en PCM. Los registros de ejecución del render quedan en el proyecto. Un plan no autoriza inferencia y carece de rutas de pesos y de comandos ejecutables. La huella detecta cambios accidentales, no autentica a quien escribió el encargo. Usa entradas confiables.

El actor puede ser Eli, Inés, Luz, Nai, Daro o una descripción breve de un adulto en inglés. El lugar admite hasta 64 caracteres ASCII. Para la mirada usa `izq1` a `izq20`, `der1` a `der20` o `frente`. Añade `calma`, `duda`, `alerta` o `sonrie` a cada gesto. Cierra con `pad`, `piano` o `cuerdas`. Añade `largo` para 14 segundos en lugar de ocho. NEX distribuye las duraciones y genera la partitura. El asistente traduce el pedido a esta gramática.

## Rodar en el equipo autorizado

Define `NEX_WEIGHTS` con una ruta ya preparada y verificada. En Linux ARM64 con CPU, ejecuta desde el paquete extraído.

```sh
python3 -B tools/neural/probe.py --backend cpu --nex bin/nex-linux-arm64 --weights "$NEX_WEIGHTS"
./cine ../p --cpu 58 --weights "$NEX_WEIGHTS"
./plano ../p/rodaje -ft -o ../ancho
```

En Linux x86-64 cambia el nombre del binario. En Apple silicon usa `--backend metal`, `bin/nex-darwin-arm64` y `--metal 58`. En un ejecutor de poca memoria configura `NEX_CPU_WEIGHTS=stream` para la ruta CPU. La inferencia requiere recursos adicionales. Este flujo puede tardar muchos minutos y el sondeo no garantiza que el trabajo quepa.

- Abre `../p/rodaje/foto/subject.png`, `../p/rodaje/toma/film.mp4` y `../ancho/film.mp4`. La foto, la pose y el escenario suman 58 pasos U-Net. La cámara y el audio usan cero pasos de difusión. La actuación usa geometría, estados generados y un decodificador. No es difusión de video cuadro por cuadro.
- Si el proceso se interrumpe con una foto válida, usa el mismo backend y 38 pasos. Si ya hay una noche válida, usa 0. Conserva la misma carpeta y el mismo ejecutable. La migración entre plataformas cubre el plan, no los checkpoints.
- Para probar sólo la óptica usa `python3 -B tests/acting_iris_plate.py bin/nex-linux-arm64 tools/acting/measurements/iris_edges ../optica`. El retrato sintético incluido proviene del [ensayo 50644763217](https://github.com/juanlop159/NEX/actions/runs/50644763217). Se usa sólo en este diagnóstico. El rodaje desde texto nunca recibe esta imagen.

## Alcance medido

En Apple silicon, un kit extraído con una carpeta de usuario vacía produjo la película del ejemplo. Se ejecutó la misma dirección a partir del archivo de 748 bytes creado fuera del kit. Se verificaron cuatro WAV idénticos, 160 cuadros, 384,000 muestras por canal y 376 paquetes AAC preservados en el reencuadre. En la revisión visual faltó una señal roja reconocible. Algunos cierres de ojo siguen perdiendo textura. No hay garantía de que el modelo reproduzca todos los elementos.

Con tiktoken 0.12.0 y o200k_base, las órdenes para planear y luego rodar pasaron de 81 a 41 tokens en el caso de Eli, de 109 a 55 en Luz y de 107 a 54 en el retrato descrito. Las dos rutas activan contorno y cine. El contador compara entradas de consola en igualdad de condiciones, excluye la audición opcional, instalación, respuesta, revisión y archivos. No estima el costo total del chat. Se puede repetir desde el código fuente con `python3 tests/acting_cine_tokens.py`. Para comprobar una película usa `python3 tests/acting_cine.py --movie ../p`.

## Construir la señal que faltaba

Para el encargo de arriba, abre un plano con `-s` en el mismo rodaje. Se buscan dos franjas de luz en el techo que converjan sobre el andén. La señal es geometría adicional programada en NEX. El programa no comprueba si el modelo ya dibujó una. Revisa primero una muestra. Si la estación es distinta o ya contiene la señal, usa la toma original o define los puntos de apoyo adecuados.

```sh
./plano ../p/rodaje -fts
./plano ../p/rodaje -fts --foto 0,23,52,76,130 -c ../planos -o ../muestra
./plano ../p/rodaje -fts -c ../planos -o ../anden
```

La primera orden solo imprime la cámara y los anclajes. La última reutiliza los cinco cuadros y copia el audio del rodaje. La lámpara roja permanece fija. Otra luz cálida se mueve sobre el piso al ritmo de la iluminación de los ojos. Es una aproximación en pantalla a la reflexión de una superficie húmeda. No calcula un mapa de profundidad del edificio ni cambia los ojos.

Si no se reconoce la perspectiva, añade por ejemplo `--poste 132,317,10 --horizonte 272,247` para esta composición. Son coordenadas de la panorámica de 896 × 504 medidas desde la esquina superior izquierda. Indica el pie del poste y radio de lente, luego el punto de fuga. Usa otra caché al cambiar anclajes. La cámara reserva el lado libre completo para esta luz. El reloj y la señal se excluyen.

Con el código fuente puedes cotejar el plano original `-ft` y la nueva toma con `python3 tests/acting_platform_movie.py ../ancho ../anden`. En la ejecución local de Eli quedaron iguales los 41 287 680 píxeles del área de retrato en PNG y los 376 paquetes AAC. La compresión H.264 puede cambiar los píxeles. El verificador comprueba en ambas versiones de la imagen que se distinguieron el emisor rojo, el reflejo y la luz en tránsito. No juzga la anatomía ni la naturalidad de la actuación.

## Mantener la mirada durante una alerta

Añade una sola palabra al final de la dirección, después de `largo` si lo utilizas.

```sh
./cine Eli 'izq15 duda der12 alerta frente calma pad vivo' --place 'night train platform, wet pavement, red signal light' --rain -o ../v
./cine ../v -a
./cine ../v --cpu 58 --weights "$NEX_WEIGHTS"
./plano ../v/rodaje -fts -o ../v-ande
```

Si ya tienes una noche guardada con el mismo ejecutable y los estados necesarios, puedes ensayar el gesto sin difundir otra foto. Usa el mismo equipo de ejecución que creó esa noche. El siguiente ejemplo parte del proyecto inicial `../p` y sólo necesita los pesos verificados del decodificador para la actuación.

```sh
./dirige ../p/rodaje/noche 'izq15 duda der12 alerta frente calma pad vivo' --cine --weights "$NEX_WEIGHTS" -o ../gesto
./plano ../p/rodaje/noche ../gesto -fts -o ../gesto-ancho
```

El programa protege la llegada a `alerta` o `alert`. Si un cierre interfiere, busca otro momento en los siguientes 18 cuadros y después en los anteriores. Conserva el número de parpadeos y un intervalo mínimo de ocho cuadros entre sus picos. La luz de la piel entra en una curva gradual alrededor del nivel 220 de 255 antes de añadir lluvia y reflejos de los ojos. Con `--cine`, la porción visible del iris conserva más textura mientras avanza el párpado. No reutilices un plan guardado con un código distinto. El plan identifica su versión de los programas.

[Ver el caso de Eli, los cuadros y las mediciones](https://github.com/juanlop159/NEX/tree/beta/lumen-latitud/tools/acting/study/platform). El diagnóstico exige primero reproducir el defecto en la toma de control. Las ventanas de píxeles de esa prueba son específicas de esa composición. En otros encuadres se deben medir por separado.

## Repetir la toma con intención

Después de rodar el proyecto de Eli, estas órdenes permiten dirigir otra actuación sobre la misma escena. Usa carpetas de salida nuevas.

```sh
./actua ../p
./actua ../p ../prueba -s -f 0,5,20,73,91,159 --weights "$NEX_WEIGHTS"
./actua ../p ../g -s --weights "$NEX_WEIGHTS"
```

La primera orden comprueba la toma y devuelve el guion. La segunda genera seis fotos en cada encuadre sin película ni mezcla. La tercera escribe `../g/toma/film.mp4`, las cuatro pistas WAV y `../g/ancho/film.mp4`. Elige `-s` para el andén con señal, `-a` para el encuadre ancho sin señal u omite ambos si sólo quieres el cuadrado. Funciona también con una carpeta de rodaje terminada. Si el decodificador verificado ya se encuentra en la carpeta habitual de pesos, omite `--weights`.

`actua` acepta una toma Cine original o con `vivo` y el mismo ejecutable de NEX que la rodó. Usa las huellas de la toma, el actor y el sonido. La dirección y la iluminación se recalculan. Para ejecutar en otra arquitectura lleva el plan y genera la toma base en el destino. Usa sólo proyectos de confianza. La nueva toma reutiliza los estados neuronales del actor y el fondo y requiere decodificar las imágenes. El coste adicional de U-Net es cero.

Para cambiar el texto, añade `gesto` o `act` al final de la dirección, después de `largo` si lo usas. Incluye la protección del parpadeo de `vivo`. No combines esos dos modos. El NEX de `gesture.nex` adelanta la mirada a la cabeza, separa los tiempos de las cejas y los labios y relaja la mandíbula al volver a la calma. El modelo de boca está pensado para expresiones cerradas. Para mover la cámara sobre fotos sueltas, pasa a `plano` la opción `--boceto --foto` y exactamente los mismos índices en el mismo orden. Acepta de 1 a 16 fotos sin caché.

En la prueba de Eli con el decodificador en su ruta habitual, `./actua p g -s` usó 7 tokens frente a 48 al escribir las dos órdenes equivalentes. Se midió sólo el texto de las órdenes con o200k_base. Repite el conteo desde el repositorio con `python3 tests/acting_retake.py ../p ../prueba/toma --tokens` si tienes tiktoken. [Ver las dos películas y los límites del ensayo](https://github.com/juanlop159/NEX/tree/beta/lumen-gesto/tools/acting/study/gesture).

Antes de invertir tiempo en otra actuación, prueba `./actua ../p -r`. Acepta también `../p/rodaje/noche`. Si devuelve `check_mouth=true`, comprueba si el retrato ya muestra los dientes aunque el guion pida duda, calma o alerta. La señal busca una franja clara entre zonas más oscuras de la boca. Puede confundir un reflejo y puede pasar por alto una sonrisa. Es una advertencia, jamás autoriza otro render ni cambia el personaje. Se muestra también en el plan de repetición cuando se activa.

## Reservar la sonrisa para la última nota

Pídele a tu asistente que use un ejecutor de NEX con los pesos verificados. Puede usar el siguiente encargo de prueba.

> Luz escucha algo a la derecha del escenario. Mira a la izquierda, duda unos segundos y sólo al volver la mirada al público sonríe. Haz una toma continua de 14 segundos, con la misma cara, el piano a la vista y tres notas de cuerda. Comprueba la alerta y la duda antes de entregarme el video.

**Plan y sonido.** Usa nombres de proyecto nuevos, fuera del paquete. La semilla forma parte de este ensayo.

```sh
./cine Luz 'der17 alerta izq15 dudax2 frente sonrie cuerdas largo' --seed 5957 --place 'small jazz club stage, grand piano, amber lamps, midnight' -o ../p
./cine ../p -a
```

**Rodaje inicial con presupuesto explícito.** Este ejemplo en Apple silicon cuenta con los pesos en la ubicación habitual. En un ejecutor Linux con CPU usa `--cpu` en ambos pasos de generación. Si hace falta, añade `--weights "$NEX_WEIGHTS"` al rodaje, a la generación de la postura y a las retomas. El proyecto y la postura se validan en la misma arquitectura que los genera.

```sh
./cine ../p --metal 58
./actua ../p -r
```

**Si el retrato ya enseña los dientes**, inspecciona el aviso y la foto. Para conservar la sonrisa del actor y obtener una postura de reposo adicional usa `matiz`. Sin carpeta de salida sólo comprueba que la boca tenga una abertura clara y devuelve el presupuesto. Si la inspección no detecta esa franja no aplica este tratamiento.

```sh
./matiz ../p
./matiz ../p ../m --metal 16
```

Revisa `../m/rest.png`. Es un diagnóstico de la postura interna. La toma usa únicamente la región articulada del estado neuronal. Si persiste la franja de dientes el proceso avisa, conserva los archivos y termina con error. No se reintenta a escondidas. La heurística puede fallar. Se admite `--seed` con un nuevo destino y presupuesto.

**Previsualización y película.** Reutiliza la postura tantas veces como quieras sobre ese rodaje. Estas órdenes no vuelven a evaluar U-Net.

```sh
./actua ../p ../v -a -m ../m -f 28,98,130,225,228,238
./actua ../p ../g -a -m ../m
```

Abre `../g/ancho/film.mp4` y `../g/toma/film.mp4`. La cámara conserva la mezcla del rodaje. Para una dirección distinta en el mismo escenario también se puede usar `./dirige ../p/rodaje/noche 'der17 alerta izq15 dudax2 frente sonrie cuerdas largo gesto' --cine -m ../m -o ../otro`.

El modo añade una postura de boca. Las indicaciones de sonrisa activan la expresión original. Si la última indicación es sonreír, se mantiene hasta el final. La cámara conserva en la toma una copia de la postura para revisar su procedencia. No compartas tus pesos de modelo. [Ver la comparación, las mediciones y los límites](https://github.com/juanlop159/NEX/tree/beta/lumen-matiz/tools/acting/study/contact).

## Iluminar el escenario con la misma fuente que los ojos

Con el proyecto `p` y la retoma `g` del ejercicio anterior, pide al asistente que pruebe una luz lateral sobre el piano sin cambiar la cara ni volver a ejecutar U-Net. El escenario debe contener un instrumento oscuro contra una pared neutra clara. El modo es experimental y se activa de forma explícita.

```sh
./plano ../p ../g -ftj --foto 0,28,91,98,238,279 --cache ../luz -o ../fotos
./plano ../p ../g -ftj --cache ../luz -o ../h
```

Abre `../h/film.mp4`. El comando sin caché es `./plano ../p ../g -ftj -o ../otra`. La forma larga equivalente es `./plano ../p/rodaje/noche ../g/toma --fibra --tejido --tablado -o ../otra`. Cada salida requiere una carpeta nueva. La retoma debe provenir de ese proyecto. Si conservas una noche y su toma de `dirige`, indica sus dos rutas directamente.

La opción `-j` usa la dirección e intensidad de la luz de la cara en cada instante. Cambia la pared y el suelo en el plano ancho y conserva el instrumento generado. La opción `-f` de **plano** recupera pelo y `-t` recupera tela. Para elegir instantes usa `--foto`. Las imágenes son PNG y los índices empiezan en cero. Si el fondo no pasa las comprobaciones de contraste, omite `j` y usa las rutas largas para obtener un plano normal. No combines Tablado con el reloj o la señal del andén. Una caché de otra versión, cámara o iluminación se rechaza.

[Ver el estudio de luz, el control y las medidas](https://github.com/juanlop159/NEX/tree/beta/lumen-tablado/tools/acting/study/stage).

## Viaje · Cambiar de lugar durante un parpadeo

Tras el ejemplo de Luz con Matiz, usa el mismo proyecto `../p` y su actuación completa `../g`. Cada lugar nuevo cuesta 20 evaluaciones de U-Net, una sola vez. El primer comando muestra el presupuesto sin escribir. El segundo prepara el primer escenario. El tercero retoma el encargo guardado. El cuarto comprueba las dos carpetas y el saldo. Puedes sustituir los dos pasos con presupuesto por una sola ejecución con `--metal 40` y ambos textos.

```sh
tren='night train station, long platform, wet tracks and golden lamps'
mar='moonlit harbour, lighthouse on a rocky coast, dark choppy sea'
./viaje ../p ../lugares "$tren" "$mar"
./viaje ../p ../lugares "$tren" "$mar" --metal 20 --weights "$NEX_WEIGHTS"
./viaje ../p ../lugares --metal 20 --weights "$NEX_WEIGHTS"
./viaje ../p ../lugares
./plano ../p ../g -ftj -d ../lugares/1 ../lugares/2 -m -c ../ensayo -o ../cortes
./plano ../p ../g -ftj -d ../lugares/1 ../lugares/2 -c ../ensayo -o ../viaje
```

Usa el motor del rodaje, por ejemplo `--cpu 20` para CPU. También se admite la ruta de noche y su toma directamente. El lote admite entre uno y seis textos breves en inglés de hasta 64 caracteres ASCII. Puedes montar sólo una parte de los fondos. El número de cortes debe ser menor que el de gestos. Cada fondo adicional ocupa un tramo desde el inicio. El último tramo siempre vuelve al escenario original. El editor busca el mayor cierre de párpados de cada intervalo final entre gestos. Se detiene si falta un parpadeo suficiente. El presupuesto se reanuda por escenarios completos. Si una carpeta quedó incompleta, consérvala para inspección y prepara el lugar correspondiente en otro destino.

`-m` muestra el primer cuadro, los dos lados de cada corte y el final. Usa salidas nuevas y una caché distinta al cambiar de escenarios, orden, luz o versión. Se conservan las muestras del actor, la lluvia y el audio del rodaje. Comprueba las placas en `../lugares/2/assets/scene/scene.png` y los bordes del retrato. La procedencia de la foto, la pose y la noche tiene que coincidir.

**Luz sobre agua.** Si la foto de la costa tiene esta composición, prueba lo siguiente. Para una composición diferente mide las coordenadas sobre la placa original de 512 × 512 antes de activar el efecto.

```sh
./plano ../p ../g -ftj -d ../lugares/1 ../lugares/2 --faro 2,365,64,160,204,345 --foto 77,91,98,133,204 -c ../ondas -o ../prueba-mar
./plano ../p ../g -ftj -d ../lugares/1 ../lugares/2 --faro 2,365,64,160,204,345 -c ../ondas -o ../faro
```

Los seis enteros son el lugar de la lista a partir de 1, X e Y de la lámpara desde la esquina superior izquierda, altura del horizonte, fila donde empieza el agua bajo la isla y fila donde termina la banda de agua. Hay que ajustar la banda a una superficie despejada. Se calculan normales sobre un plano de agua y un reflejo que responde a la partitura. Las rocas, la orilla y los objetos de la foto permanecen quietos. El render no reconoce costas ni corrige la perspectiva de una placa incompatible.

[Películas y pruebas del estudio Viaje](https://github.com/juanlop159/NEX/tree/beta/lumen-viaje/tools/acting/study/journey).

## Ambiente · Luz en un rostro que gira

Añade `-a` o `--ambiente` a **plano** para usar el lado despejado del encuadre como luz de rebote. Afecta a la piel, ojos y ropa de la actuación. Usa `-v` o `--viaje` con la carpeta completa de un lote ya terminado para tomar todos los lugares en el orden registrado. Esto evita repetir cada subcarpeta con `-d`. Ambos formatos pueden continuar la misma caché cuando la solicitud es idéntica. El modo por omisión mantiene la iluminación anterior.

Para una IA con acceso al paquete y a los rodajes existentes, el encargo «lleva a Eli del canal a la calle de noche y de vuelta al andén, con la luz de cada lugar» se puede expresar así. Parte del proyecto, la repetición y las dos placas del [ejemplo de Eli](https://github.com/juanlop159/NEX/tree/beta/lumen-ambiente/tools/acting/study/journey). El presupuesto de difusión adicional es cero. La preparación previa de esas entradas sí requiere cómputo.

```sh
./plano ../e ../r -aftsv ../v
./plano ../e ../r -aftsv ../v -m -c ../memoria-eli -o ../cortes-eli
./plano ../e ../r -aftsv ../v -c ../memoria-eli -o ../luz-eli
```

Primero verifica las entradas, luego muestra los cortes y al final abre `../luz-eli/film.mp4`. El grupo de opciones activa ambiente, fibra del pelo, tejido, señal del andén y el lote de Viaje. Usa sólo `-a` cuando la actuación necesite una única luz ambiental. No mezcles cachés de versiones o iluminaciones diferentes. El proyecto, los renderizadores y el lote deben tener el mismo origen verificable.

Para Luz, con los dos lugares del ejemplo anterior y el faro en la posición medida, el equivalente es el siguiente.

```sh
./plano ../p ../g -aftjv ../lugares --faro 2,365,64,160,204,345 --foto 28,91,238 -c ../marea -o ../prueba-luz
./plano ../p ../g -aftjv ../lugares --faro 2,365,64,160,204,345 -c ../marea -o ../luz
```

Comprueba el reflejo en cada ojo abierto y durante un parpadeo. El cálculo presupone una superficie lateral que devuelve luz y un relieve facial aproximado. Una fuente fuera de cuadro o una prenda con ribete blanco real pueden requerir el tratamiento anterior. Los comandos usan NEX para integrar las direcciones de luz y Python con NumPy y OpenCV para proyectar y componer. La ejecución en un chat depende de su acceso a un entorno de cómputo compatible.

[Ver controles, películas y mediciones](https://github.com/juanlop159/NEX/tree/beta/lumen-ambiente/tools/acting/study/ambient).

## Acabado · Conservar el gesto entre planos

Pide al asistente «conserva la cara y la música de esta toma, cambia de lugar al parpadear y enséñame los dos lados de los cortes antes de exportar». En una terminal que disponga de la beta, usa una noche `n`, una toma completa de esa noche `t` y un lote de lugares `v` ya comprobado con Viaje. Las tres entradas deben pertenecer a la misma producción. Repite la dirección con esta revisión si la toma proviene de un ejecutor antiguo. Se conservan las placas y la clave de boca verificadas.

```sh
./plano n t -qsv v
./plano n t -qsv v -m -c memoria -o muestra
./plano n t -qsv v -c memoria -o pelicula
```

En el ejemplo del andén, `-q` activa acabado, luz de ambiente, fibra y tejido. La `s` pide la señal y la `v` lee el lote. Sin señal ni viajes basta `./plano n t -q -o pelicula`. Inspecciona los PNG de muestra antes de encargar la película. El último comando reutiliza los fotogramas idénticos y conserva la pista AAC. Cada salida debe ser una carpeta nueva.

En una toma con Matiz, NEX sigue las dos comisuras y el área que se abre entre los labios. El acabado atenúa parte del color reflejado en el esmalte visible. Sin esa clave la boca queda intacta. La corrección del pelo se limita al borde de hebras donde hay evidencia de luz residual. Si quieres ver el resultado sin esos dos ajustes usa `-aft` en lugar de `-q`, con otra caché. Para comparar actuaciones, vuelve a dirigir desde la misma noche cambiando sólo `-m clave`.

[Ver las películas, el control y la prueba de recuperación](https://github.com/juanlop159/NEX/tree/beta/lumen-acabado/tools/acting/study/finish).

## Recuperar el guion de un rodaje y mover el cabello

Usa un rodaje completo y confiable del mismo binario, con Cine y contorno, creado con la dirección original de la sección de arriba. En los comandos, `r` representa la carpeta de rodaje que contiene `noche`, `foto`, `toma` y sus comprobantes. Sustituye `r` por `../p/rodaje` si seguiste la receta inicial. Cada salida necesita su propia carpeta nueva.

```sh
./dirige -r r
./dirige -r --audio r -o mezcla
./dirige -gr r --foto 76,0,28 --cache memoria --weights "$NEX_WEIGHTS" -o fotos
./dirige -gr r --cache memoria --weights "$NEX_WEIGHTS" -o nueva
./plano r/noche nueva -q -o ancho
```

`-r` o `--rodaje` lee la dirección del rodaje y crea la variante de gesto que usaría `actua`. Conserva tiempos, voz instrumental y partitura. Sustituye una terminación `vivo` por `gesto` y rechaza rodajes ya gestuales o la dirección especial `original`. Valida los archivos, el programa y las cuatro pistas. El primer comando imprime el plan. El segundo genera la mezcla sin pesos. Para los demás necesitas las entradas del actor y el decodificador verificado del mismo backend.

`-g` o `--mechon` activa Cine y aplica dos guías con amortiguamiento a las zonas laterales conectadas con las sienes. El ritmo y la inercia se calculan en `cascade.nex`. La geometría de relieve, las máscaras de cobertura, la decodificación neuronal y el montaje siguen usando el ejecutor anfitrión. En una cara sin soporte lateral, se mantienen los tres controles de Cine. Busca `cascade.cells` en la salida de `dirige`. Dos ceros significan que el modelo conservó el movimiento anterior. Para escribir la dirección de otra interpretación usa directamente la noche y una línea.

```sh
./dirige r/noche 'izq15 duda der12 alerta frente calma pad gesto' -g --weights "$NEX_WEIGHTS" -o alternativa
```

El sistema parte de una imagen y estima el relieve. Una prenda en contacto con el pelo, el cabello muy fino o un peinado que no alcance los laterales pueden engañar a la máscara. Examina las puntas, la piel y la ropa durante todo el giro. Cada cambio de programa requiere una caché nueva. Conserva los resultados de la revisión anterior por separado.
