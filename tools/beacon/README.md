# Faro · Ensayo de luz nocturna

Abre [visor.html](visor.html) desde una copia de la rama. En **Luz** cambia entre el andén de Axis y el de Faro. En los fotogramas arrastra la división hacia la izquierda para ver Faro completo. Prueba el muelle con Inés en 61 y 158 y mira qué ocurre en el ojo más lejano al invertir la lámpara.

[Andén](study/station/film.mp4) · [Asiente con sonido](study/variants/1/film.mp4) · [Inés en el muelle](study/quay/film.mp4) · [Control anterior](../axis/study/station/film.mp4) · [Luz fija](../axis/study/hold/film.mp4)

![El andén en el cuadro 158](study/station/frame_158.png)

## Primer encargo para una IA con terminal

> Usa NEX en esta rama. Planea «Nai y Eli se miran en el andén» con un asentimiento y música al paso de la luz. Estima el límite de muestreo antes de renderizar. Si tienes pesos verificados y cómputo autorizado, enséñame una foto por plano. Conserva la semilla, el ejecutable y la caché para el video. Entrega los archivos y explica cualquier rechazo.

Desde la raíz del repositorio, con Go 1.23, Python 3.11 compatible, NumPy y Pillow, ejecuta el plan. El plan no genera imágenes ni descarga pesos.

```sh
export NEX_NO_UPDATE=1
GOFLAGS=-tags=nexscene sh build.sh
NEX=bin/nex-darwin-arm64
# Para Ubuntu x86-64 usa NEX=bin/nex-linux-amd64
python3 tools/beacon/take.py 'Nai y Eli se miran en el andén+asiente+pulso' --nex "$NEX"
```

El intérprete de instrucciones reconoce dos nombres ficticios del [reparto](cast.json), un lugar (tren o muelle) y las indicaciones de [Orbit](../orbit/read.nex). Acepta español e inglés dentro de esa gramática. Para cambiar la toma agrega `+asiente`, `+pulso`, `+bruma`, `+claro`, `+lento`, `+rápido`, `+pad` o `+sostiene`. La barra separa versiones acumulativas. Los cinco trabajos máximos incluyen el primero. El plan muestra los cuadros por calcular, cuatro selecciones por trabajo y el presupuesto superior de pasos U-Net. Rechaza nombres ajenos al reparto o instrucciones desconocidas. Un chat sin terminal capaz de ejecutar el proyecto puede escribir la instrucción.

La música estéreo funciona sin modelos. La carpeta de salida debe ser nueva.

```sh
python3 tools/beacon/take.py 'Nai Eli tren+asiente+pulso/pad/sostiene' --nex "$NEX" --audio --out sonido
```

Para fotos y películas prepara el [entorno neuronal](../neural/README.md), OpenCV con Haar, los cinco archivos verificados de SD 1.5 y TAESD, y FFmpeg con libx264 y AAC para MP4. Los pesos tienen términos separados. SD 1.5 usa CreativeML Open RAIL-M y TAESD usa MIT. No incluimos pesos en esta carpeta. El coste de cómputo depende del ejecutor. Selecciona CPU en Linux o Metal en la Mac y ajusta las rutas. El primer ejemplo autoriza hasta 292 pasos. La caché puede reducirlos. Un rechazo de calibración puede terminar el trabajo sin película.

```sh
PESOS="$HOME/nex-sd15-pesos"
BACKEND=metal
toma() {
  python3 tools/beacon/take.py --nex "$NEX" --backend "$BACKEND" \
    --cache reparto --weights "$PESOS" "$@"
}
toma 'Nai Eli tren' --photos --theme reflejo --out fotos --steps 292
toma 'Nai Eli tren' --render --out estacion --pause-after 43
toma 'Nai Eli tren' --render --out estacion --resume
toma 'asiente+pulso/pad/sostiene' --base estacion/1 --out versiones --render
```

Las fotos también admiten `--theme giro` y `--theme gesto`. Son elecciones deterministas por pose, apertura de párpados y posición en el plano. No evalúan calidad artística. En cada carpeta numerada del video hay 280 PNG, cuatro WAV estéreo de 48 kHz, un AVI de trabajo, un MP4 de 14 segundos a 20 fps y un recibo. `catalog.json` apunta a las selecciones y huellas. Usa carpetas locales de confianza. La sesión liga las tomas a las huellas del motor y del ejecutable. Cambiar de versión o arquitectura requiere una caché distinta. La pausa se prueba entre cuadros y después del muestreo de los actores.

## Qué se consiguió

NEX calcula el movimiento del foco, la respuesta retardada de la pupila, el arrastre del pelo, la posición de la bruma y la panorámica. El cliente Python usa la profundidad del raster de [Axis](../axis/README.md) para buscar oclusión en diez puntos hacia la lámpara, suaviza la unión del pelo y atenúa el brillo del párpado según su apertura. La vista lateral y el parpadeo proceden de estados neuronales. El resto de la actuación usa geometría aproximada, proyección, un decodificador neuronal y controles programados. El encuadre es 704 × 396. Un plano muestra a una persona. La música sigue la luz si se pide pulso. No hay diálogo.

Se fijó el [protocolo](protocol.md) antes de la evaluación. Los dos lados conservan reparto, cámara, gesto, ejecutable e insumos. Cambia el conjunto de iluminación y pelo. Los números no aíslan un componente individual.

| Plano 146–210, 65 cuadros | Axis PNG | Faro PNG | Axis MP4 | Faro MP4 |
| --- | ---: | ---: | ---: | ---: |
| Nai en el andén, tres referencias | 27 | 50 | 34 | 50 |
| Inés en el muelle, cuatro referencias | 46 | 39 | Sin película | 44 |

El [control de luz fija](../axis/study/hold/film.mp4) de Nai sigue por delante con 59 PNG y 56 cuadros de MP4. La medición toma la textura de la mejilla que más se parece a una referencia frontal. No es una certificación biométrica ni una evaluación humana de identidad. En los ocho giros históricos seguimos en 7/8. En el andén el resultado sube a 4/4 y queda un fallo en el muelle. La actriz reservada, Inés, acierta en 2/4 giros con ambas versiones. Su retrato de partida ya tiene iris muy brillantes y textura áspera. Se conserva el retroceso completo en [las mediciones](study/measure.json).

En los dos videos nuevos de referencia se localizaron rostros en los 560 cuadros PNG y los 560 del MP4. [Seis cierres por toma](study/blinks.json) se comparan con cuadros vecinos. La máxima distancia entre posiciones sucesivas del ojo izquierdo en el tercer plano de Nai aumenta de 8.73 a 10.46 px durante un parpadeo. La medida mezcla movimiento, cierre y ruido del detector. En 22/24 [recortes](study/lamps/peaks.json) el mayor contraste local viaja hacia la lámpara. En Inés falla el segundo ojo del recorte en 61 y 158. El pelo, el perfil y la unión de la mandíbula con el cuello conservan artefactos.

En el M4 la toma principal se detuvo tras 43 cuadros y reanudó los 237 restantes. Cambiar el sonido entre ambos tramos produjo un rechazo. Fueron 14.44 y 83.51 segundos con estados previos. El muelle tardó 105.16 s con los actores listos. La preparación de Inés y 77 vistas del control consumió 120 pasos y 189.08 s, incluidos dos candidatos rechazados. Otro ensayo con Daro agotó los cuatro intentos, dos sin cara frontal y dos sin par de ojos. La ausencia de toma es un fallo de generación.

La tanda de tres versiones reutilizó 255, 280 y 232 cuadros, 767 de 840 en total. Generó 73 cuadros nuevos y ejecutó cero pasos adicionales U-Net. Los tres videos todavía requieren copia y codificación. Las 12 pistas separadas coinciden con las de las películas. En el [ejemplo o200k_base](study/tokens.json), las instrucciones de entrada cuestan 129 tokens por separado, 79 con una función de shell o 48 en lote. Las respuestas compactas suman 57 frente a 19 tokens. Los recuentos separados se reconstruyen con los recibos. Excluimos diagnósticos, conversación, tokens del modelo visual y coste del cómputo.

## Reproducción y límites

```sh
go test -tags=nexscene ./...
python3 tests/beacon_check.py "$NEX" --study
python3 tests/beacon_check.py "$NEX" --probe
python3 tests/axis_check.py "$NEX" --probe
python3 tests/creator_rgb_check.py tools/axis/study --native
python3 tests/creator_pcm_check.py tools/axis/study --verify tools/beacon/study/pcm.json
python3 tests/beacon_tokens.py
```

`--study` requiere OpenCV. `--probe` añade FFmpeg y ffprobe. Los tokens requieren tiktoken con o200k_base disponible. Los JSON de puntos faciales provienen de Vision en la Mac. La evaluación posterior funciona con esos puntos en Linux. El repositorio conserva PNG seleccionados, recibos y videos de muestra. Para repetir el recuento sobre todos los PNG originales se necesitan los archivos completos y sus observaciones.

- El ejecutable ordinario sigue usando las funciones de Go. En x86-64 su cálculo de 129 controles del andén difería en hasta 1.78 × 10⁻¹⁵ respecto a ARM64. La compilación opcional `nexscene` fija las operaciones fusionadas de seno, coseno y exponencial escalares del motor alojado. El intervalo cubre |x| < 2²⁰ para trigonometría y [−700, 700] para exponencial. El resto usa la biblioteca del sistema. Se comprueban 196,608 valores binarios contra Go 1.23.12 de ARM64. Los [avisos de licencia](../../cmd/nex/SCENE_MATH_LICENSE) acompañan a esta opción. La igualdad de controles no garantiza imágenes idénticas entre GPU y CPU.
- La prueba histórica de Axis extrae planos YUV420p nativos y reproduce la conversión entera del archivo de referencia. [Mac](study/rgb-mac.json) y [Linux](study/rgb-linux.json) guardan por cuadro las huellas YUV, RGB y del recorte, seguidas de RGB y recorte de la conversión automática. Con FFmpeg 8.1 y 7.0.2 las 130 conversiones automáticas difieren. Las 130 conversiones explícitas y sus recortes coinciden con los originales. Se preservaron los valores de referencia.
- El AAC nativo de Axis dio 670,874 pares estéreo modificados en la Mac y 670,873 en Linux. Se conserva el fallo de `axis_check --probe` en ese Linux. La prueba adicional con `aac_fixed` exige identidad de los 672,768 pares de cada uno de los tres archivos. No sustituye la comprobación histórica.
- La [prueba en Ubuntu](../../.github/workflows/neural-beacon.yml) construye en el ejecutor, obtiene pesos públicos verificados en un directorio temporal y comprueba una pausa real tras el cuadro 43. El flujo conserva el chequeo de audio histórico. La presencia del flujo no acredita una ejecución en GitHub.

## La sien de Eli

En [Niebla](study/night/film.mp4) el fondo cruza la sien izquierda de la imagen. Congela el cuadro 78 y compara con la [intervención](study/repair/film.mp4). La primera prueba estiraba piel sin recuperar textura. Un segundo intento con el prompt de retrato produjo una cara diminuta en la sien. Ambos quedaron descartados. La opción experimental toma una franja del actor, restringe las coordenadas a su silueta y vuelve a muestrear la vista lateral con una indicación de textura. La máscara actúa sobre el estado latente. El decodificador puede cambiar píxeles cercanos.

```sh
toma 'Eli Nai muelle cuerdas+bruma+lento+pulso' --photos --out seleccion --steps 292
toma 'Eli Nai muelle cuerdas+bruma+lento+pulso' --render --out niebla
python3 tools/beacon/temple.py --nex "$NEX" --backend "$BACKEND" --cache reparto \
  --weights "$PESOS" --base niebla/1 --role 0 --steps 8 --out lateral
```

Esta pareja se generó en Metal desde caché vacía con el ejecutable `nexscene`. Las cuatro fotos tardaron 250.57 s con 147 pasos y el video tardó 109.30 s adicionales sin difusión. Se reanudó tras 43 cuadros. La corrección consume otros ocho pasos, una vez por toma. Tardó 87.05 s, con un pico registrado por MLX de 4.71 GB. De 6,144 posiciones latentes, 5,458 quedaron fuera de la máscara e idénticas al estado previo al remuestreo. Se cambiaron 98 de 147 cuadros de Eli y se copiaron los 133 de Nai. Las cuatro pistas WAV se conservaron. El [comparador](study/repair/compare.json) contabiliza 383,894 muestras de coordenadas fuera del sujeto antes y 13,109 después, entre 549,153 consultas en la franja elegida. Son puntos sobre la máscara, no píxeles de calidad certificada. La mayor diferencia entre centros de ojos detectados alcanzó 3.76 px. Falta recuperar la oreja y evitar el estiramiento. Esta indicación de patillas oscuras se probó solo con Eli. No se aplica por omisión.

## Linux sin red

[Película desde texto](study/linux/film.mp4) · [Recibo](study/linux/evidence.json) · [Resultados](study/linux/measure.json)

El contenedor ARM64 de Docker en un M4 arrancó con los modelos verificados, sin imágenes de entrada ni caché de actores. Se usó el ejecutable de Axis 397641e, previo a la opción de aritmética. El cliente fue el de Faro. Python 3.12, PyTorch 2.8, tres CPU, pesos en modo de lectura por capas y red desconectada. La comprobación inicial de los cinco archivos tuvo su propio límite de 1,400 MiB. El trabajo en frío usó un límite de 2,800 MiB y alcanzó ese máximo contando la caché del sistema. La película usó un contenedor con 1,700 MiB y registró 1,245,782,016 bytes de máximo. FFmpeg 7.0.2 fue montado por separado.

Se pidieron cuatro fotos de «Nai Eli tren». Hubo una pausa deliberada después de la primera. El estado se recuperó sin volver a muestrear. Los [tiempos de generación](study/linux/cold.log) incluyen ambos actores, párpados, fondos y vistas laterales con 147 pasos. Los dos tramos internos suman 1,511.20 s. El [video](study/linux/cinema.log) se calculó desde esas mismas entradas sin difusión adicional en 196.52 s. Las cuatro fotos coinciden byte por byte con los PNG de la película. Las pruebas de reproducción con la nueva opción se ejecutaron aparte con las dos arquitecturas del CLI, en un contenedor ARM64. La segunda se ejecutó por emulación.

Los puntos de Vision se midieron después en el M4. Los 280 cuadros de la CPU tienen una cara detectable. En los 65 PNG del giro se obtienen 44 aciertos, frente a 50 en Metal. Las cuatro poses principales aciertan. El promedio de la diferencia absoluta entre las dos secuencias es 1.31 niveles por canal de 8 bits. Es una ejecución local de Linux. La generación remota de Ubuntu x86-64 se evalúa por separado.
