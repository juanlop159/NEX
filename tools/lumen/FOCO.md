# Del retrato al giro nocturno · beta

[Dirige tu propia secuencia y reutiliza las fotos](../acting/README.md) con `./dirige`.

Una cara ficticia, dos escenarios y una prueba de ojos que puedes volver a renderizar sin repetir la difusión. El fotograma de la izquierda conserva la dirección original. A la derecha, el centro oscuro sigue el iris medido en el retrato.

| Puerto · control | Puerto · `--alinear` | Cambio de luz · lluvia |
|---|---|---|
| ![Control](measurements/foco/antes.png) | ![Alineación](measurements/foco/giro.png) | ![Lluvia](measurements/foco/lluvia.png) |

## Pruébalo con un asistente que pueda ejecutar comandos

Usa la rama que contiene estos archivos. Desde la raíz, prepara [Toma](TOMA.md) y [los pesos locales verificados](../neural/README.md). Se necesita espacio para los modelos, Python, el motor de inferencia y FFmpeg. Cada salida debe ser nueva. Las herramientas usan `~/nex-sd15-pesos` o la carpeta que indiques con `--weights`. Ningún comando de creación descarga pesos ni envía el encargo a un servicio.

```sh
sh build.sh --scene
persona='adult woman, wavy copper hair, a few freckles, grey green eyes, forest green raincoat'
./retrato "$persona" --seed 5957
./retrato "$persona" --seed 5957 --metal 20 -o foto
```

El primer comando de retrato imprime el plan. El segundo genera `foto/subject.png` de 512 × 512 y conserva el estado neuronal. Prueba también `./retrato Eli`. Puedes usar un nombre de [reparto](../beacon/cast.json) o una descripción breve en inglés de hasta 98 caracteres ASCII imprimibles sin `<`, `>` ni `&`. Este perfil favorece encuadres frontales con luz difusa. Una semilla y un nombre por sí solos no fijan la identidad.

Mira la foto y lee `foto/result.json`. Si `geometry.accepted` es falso, conserva el rechazo y prueba otra composición antes de animar. El ajuste geométrico solo comprueba que el motor puede colocar los rasgos. Los centros de ojos, el vestuario y la calidad artística necesitan revisión.

```sh
./nocturno foto --metal 38 -o puerto
./nocturno puerto --metal 20 --side -1 --rain \
  --place 'subway station at night, cool blue signs, warm tungsten bulbs' -o metro
./nocturno puerto --metal 0 --alinear -o puerto2
./nocturno metro --metal 0 --alinear -o metro2
```

En Linux CPU usa `--cpu` en toda la secuencia y el binario correspondiente. Trabaja en el mismo entorno para reutilizar los estados. Los números son pasos U-Net autorizados. El primer rodaje suma 18 para párpados y 20 para el lugar. El siguiente conserva el retrato y el cierre ocular, y solo genera el nuevo escenario. En conjunto son **78 pasos en vez de 116** para dos producciones independientes de 58. Con cero pasos aún se decodifican los rasgos y se calculan geometría, iluminación, pistas y video. Se puede variar el lado de luz con `--side -1` o `--side 1`.

Cada carpeta tiene `film.mp4`, los PNG originales, cuatro WAV estéreo a 48 kHz, los activos necesarios para repetir y un recibo `result.json`. Los ocho segundos tienen una actuación predefinida a 20 fps. Se usa difusión para el retrato, la pose cerrada y el entorno. NEX dirige los movimientos, la respuesta pupilar y la partitura. La animación entre esos estados utiliza las características neuronales y la superficie de la cabeza. El giro medido va de 0 a 11.25°. Falta validar perfiles amplios y movimiento libre.

## Qué cambió en la mirada

[El programa de registro](registration.nex) mide cinco líneas por ojo en coordenadas de la cara antes del giro. Si en ambos iris encuentra soporte de color frío en al menos cuatro líneas, ajusta los centros y acota el radio. Con señal insuficiente conserva los dos centros originales. `result.json` expone `alignment.applied` y las mediciones. Es un ajuste experimental para este tipo de iris. Vuelve a renderizar desde el control para comparar. La opción se solicita en cada toma.

- En el puerto y el metro se desplazaron los centros horizontales 10.70 y 6.36 píxeles sobre el retrato. Se modificaron 154 de 160 cuadros por corto y quedaron intactos los seis cierres. Las cuatro pistas PCM y el AAC fueron idénticos a sus controles.
- El jurado ciego eligió el ajuste en 14 de 14 pares abiertos y empató en los dos cierres revisados. Nota de la muestra, **7/10**. Persisten reflejos parecidos y un borde gris en el ojo a la derecha de pantalla. La comparación de capturas no evalúa fluidez.
- Con Eli en el puente, ningún ojo reunió la señal. El ajuste se abstuvo y el MP4 coincidió byte por byte. El puente queda poco reconocible y el contorno de pelo y cuello aún acusa la composición.

| Eli · librería | Eli · puente |
|---|---|
| ![Librería](measurements/foco/libros.png) | ![Puente](measurements/foco/puente.png) |

## Retratos y límites

| Reparto anterior | Nuevo retrato independiente |
|---|---|
| ![Original](measurements/foco/origen.png) | ![Nueva toma](measurements/foco/retrato.png) |

A 20 pasos con la semilla 5957 se probaron cuatro variantes. Un jurado ciego puntuó el original y el cambio de intensidad con 2.8/10, el texto de luz difusa con 5.6 y esa luz con exclusiones de color con 6.8. La receta ganadora se repitió con el mismo SHA-256 de imagen. Cambió el rostro y quedó impreciso el impermeable. La identidad de los dos cortos se conserva partiendo de **esa misma foto generada**. No se sustituyó al personaje del rodaje anterior. Otra prueba que daba más peso a la prenda produjo un rechazo del detector por varias caras pese a verse una sola.

## Enfoque en los diálogos de 14 segundos

```sh
./estreno 'Luz Ines muelle cuerdas+asiente+pulso+rapido'
./estreno 'Luz Ines muelle cuerdas+asiente+pulso+rapido' --metal 179 --foco --master -o cine
```

Consulta el presupuesto que imprime la primera orden antes de elegir el límite. Los 179 corresponden a la caché de esta prueba. Con un reparto vacío puede cambiar. Sobre un set ya preparado, usa `./estreno cine/set --foco --master -o otra`. Para aprovechar las pasadas acabadas usa `./estreno cine --iris cine/arco --foco --master -o mezcla`. Conserva la misma caché y los pesos. [Estreno](ESTRENO.md) explica las pistas, el máster y el reparto.

| Andén · control | Andén · `--foco` | Inés · limitación |
|---|---|---|
| ![Franja nítida](measurements/foco/control.png) | ![Enfoque](measurements/foco/anden.png) | ![Textura aún defectuosa](measurements/foco/limite.png) |

El borde a la izquierda de la mejilla arrastraba una franja nítida del fondo. [Foco](focus_cap.nex) limita la cobertura antes de la lente en el contraplano por debajo de 20° y protege el pelo cuando hay soporte real. Incluye [Arco](ARCO.md) si no se especifica una pasada de Iris. Conserva las ediciones dirigidas de ojos, mandíbula y párpados. El problema de combinar planos con distintas zonas de enfoque se describe en [GPU Gems 3, capítulo 28](https://developer.nvidia.com/gpugems/gpugems3/part-iv-image-effects/chapter-28-practical-post-process-depth-field), consultado el 20 de diciembre de 2026.

En tres másteres se revisaron 840 fotogramas y 2 016 000 muestras estéreo. Las 60 comparaciones seleccionadas contra el cálculo independiente coincidieron en todos los canales libres. El jurado eligió Foco en los dos tramos del andén (8/10) y en los dos del muelle (7.4/10). Hubo empate en los de Inés (5.9 y 5.8). El ajuste de enfoque deja intactos los defectos de textura de esa cara.

## Reproducir las comprobaciones

```sh
exe=bin/nex-darwin-arm64
python3 tests/lumen_daylight.py "$exe" --result foto --person "$persona" --seed 5957
python3 tests/lumen_registration.py "$exe" --chain puerto metro --compare puerto puerto2 --compare metro metro2
python3 tests/lumen_focus_cap.py "$exe"
python3 tests/lumen_focus_guard.py
python3 tests/lumen_focus_film.py "$exe" cine/set cine/actuacion cine/apertura cine/arco cine/kit
python3 tests/lumen_estreno_tokens.py "$exe"
```

[Mediciones de Metal en M4](measurements/foco/metal.json) y [órdenes completas para el conteo](measurements/foco/tokens.json). El último ensayo usa tiktoken con o200k_base. La misma petición de retrato pasa de 173 a 37 tokens al encapsular el JSON y la invocación. El diálogo dirigido pasa de 83 a 34 desde la frase y de 53 a 12 desde el set. Solo se cuenta el texto de las órdenes. Quedan fuera la conversación, el resultado, el razonamiento del asistente, el coste de inferencia y los precios de cada proveedor.

Las dos primeras noches del puerto y metro se rodaron antes de añadir la opción de alineación. El control repetido del puerto con el ejecutable final produjo el mismo MP4. Los recibos distinguen las versiones. La generación completa en Ubuntu de [#221](https://github.com/juanlop159/NEX/actions/runs/50619074939) y [#223](https://github.com/juanlop159/NEX/actions/runs/50622279940) corresponde a sus respectivos commits. La rama actual solicita su propia prueba.
