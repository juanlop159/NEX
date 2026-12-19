# NEX · Cinco tomas de noche

Beta para dirigir un retrato de un adulto ficticio desde texto y ruido sembrado. Abre [visor.html](visor.html) **después de descargar la carpeta completa**. Funciona sin conexión. Prueba el cuadro 32, luego el 54. También puedes abrir directamente los MP4.

| Toma | Qué mirar |
| --- | --- |
| [Eli en el vestíbulo](study/eli/film.mp4) | Barba, luz cálida y cierre de los párpados |
| [Primer puerto](study/port/film.mp4) | Quedó la ventana del vestíbulo alrededor de la cabeza |
| [Puerto con contorno ajustado](study/harbour/film.mp4) | El fondo se acerca al pelo. La sien queda blanda |
| [Nai en la calle](study/nai/film.mp4) | Reencuadre neuronal, luces y lluvia |
| [Luz en la librería](study/luz/film.mp4) | Mantiene el rostro. La chaqueta quedó naranja en vez de índigo |

## Para un asistente con acceso a una terminal

Usa un checkout verificado de esta rama, en una máquina autorizada para ejecutar programas. El servicio que aloja al asistente debe ofrecer ese acceso. Desde la raíz ejecuta `sh build.sh` con el entorno de compilación de NEX. Ajusta la ruta del binario a tu plataforma. Para planificar basta Python 3 con NumPy y Pillow.

```sh
NEX=bin/nex-darwin-arm64
python3 tools/casting/agent/shot.py 'Eli puerto' --nex "$NEX"
python3 tools/casting/agent/shot.py 'Nai calle piano' --show --nex "$NEX"
python3 tests/casting_check.py "$NEX"
python3 tests/casting_agent.py "$NEX"
```

`--show` expande la dirección. Sin `--render` se imprime un plan con el máximo de pasos. El idioma abreviado admite `calle/street`, `librería/bookshop`, `hotel`, `puerto/port` y `set | descripción corta en inglés`. Puedes cambiar instrumento (piano, pad o cuerdas), lluvia o seco, lado de la luz (izquierda o derecha) y giro (quieto, suave o giro). Quieto detiene solo el giro de la cabeza. El intérprete rechaza instrucciones contradictorias dentro de un mismo grupo.

Para un personaje propio usa `--cast elenco.json`. Cada fila lleva alias en minúsculas, semilla, descripción de hasta 98 caracteres ASCII en inglés, variante de cierre (1 a 4) y límite de retratos (1 a 4). El archivo sustituye al elenco de ejemplo.

```json
[["noa",19,"adult baker in a green apron",2,3]]
```

```sh
python3 tools/casting/agent/shot.py 'Noa set lluvia | old bakery, window at night' --cast elenco.json --nex "$NEX"
```

## Generar en un ejecutor autorizado

Hace falta OpenCV con sus clasificadores Haar (probado con opencv-python-headless 4.13.0.92), el entorno MLX en Apple silicon o PyTorch en CPU y los [pesos verificados por el ejecutor](../neural/render.py) con su tokenizador. Respeta las licencias de SD 1.5, CLIP y TAESD. El repositorio excluye los pesos. El MP4 necesita FFmpeg con libx264 y AAC. Usa carpetas privadas para estados. Cada salida necesita un directorio nuevo.

```sh
NEX=bin/nex-darwin-arm64
WEIGHTS="$HOME/nex-sd15-pesos"
python3 tools/casting/agent/shot.py 'Eli hotel' --nex "$NEX" --backend metal --weights "$WEIGHTS" --assets cache/eli --render --preview 0 32 54 --out prueba
python3 tools/casting/agent/shot.py 'Eli hotel' --nex "$NEX" --backend metal --weights "$WEIGHTS" --assets cache/eli --render --replay --mp4 --out hotel
python3 tools/casting/agent/shot.py 'Eli puerto' --nex "$NEX" --backend metal --weights "$WEIGHTS" --assets cache/eli --render --mp4 --out puerto
python3 tools/casting/edges/trim.py --nex "$NEX" --assets cache/eli --weights "$WEIGHTS" --input puerto --out puerto2 --distant --cap --variant 2 --mp4
```

Para generar directamente desde datos propios usa `python3 tools/casting/take.py 'adult musician with dark hair, grey wool coat' --seed 317 --place 'jazz club at night' --nex "$NEX"` y añade las mismas opciones de ejecución. Usa una carpeta de estados por personaje, versión de ejecutor y plataforma. `--replay` exige todas las etapas y evita nuevas llamadas a la U-Net. Si falta una etapa o se interrumpe a medias, conserva la carpeta para diagnóstico y usa una carpeta nueva o retira únicamente la etapa incompleta. No uses estados de terceros sin verificar su procedencia. El sistema no firma los estados.

En una toma completa se escriben 160 PNG a 512 × 512, AVI, mezcla e instrumentos WAV estéreo a 48 kHz, controles y recibos. El sonido es instrumental. El MP4 opcional contiene la mezcla. La primera generación puede necesitar varios intentos. Revisa primero los tres PNG. Si el parpadeo falla, cambia `--blink` en `take.py` o la variante del elenco. La selección de la mejor toma sigue siendo humana. `--wardrobe` es experimental. Compara un rango de tonos en el torso, puede confundir piel y fondo y puede estropear la anatomía al cambiar la prenda.

## Cómo se construye

OpenCV propone rectángulos. [fit.nex](fit.nex) escoge una pareja, busca discos oscuros con flancos iluminados y localiza una línea de labios. [focus.nex](focus.nex) reencuadra retratos pequeños dentro del estado latente y el muestreador ejecuta otros 13 pasos. El reencuadre puede alterar el rostro inicial. La continuidad se mide a partir del retrato elegido. Para generar otra localización, se protege el interior del personaje durante la difusión. El pase opcional de contorno calcula una silueta con GrabCut y vuelve a generar una pose de cierre y un fondo. Exige conservar íntegros los puntos de control y el soporte de los párpados.

NEX dirige el tiempo, los ojos, la luz, la lluvia y la música. Python coordina los modelos, la proyección de relieve y la óptica. TAESD vuelve a decodificar características por cuadro. La toma usa dos estados de ojos y una escena. El giro programado alcanza 11,25° o 7,2° en el puerto. No se ha probado un perfil completo, un cuerpo articulado ni síntesis libre de video. Los modelos de difusión se ejecutaron en la Mac. El ensayo Docker usó CPU para decodificar estados transferidos desde la Mac.

## Evidencia y límites

- [Criterios previos](study/Criterios.md), [pilotos y fallos](study/pilots), [rechazo de Daro](study/daro/rejected.json) y [sumas de verificación](study/SHA256SUMS). De los tres encargos iniciales, dos dieron animaciones. Daro agotó cuatro intentos. Eli se añadió después y funcionó al primero. Los tres personajes publicados se usaron para desarrollar la técnica.
- Vision se ejecutó después del ajuste. Encontró una cara con rasgos en los 800 cuadros de las cinco tomas. La distancia máxima al centro observado de cada ojo fue 0,0971 de la distancia entre ojos. El límite previsto era 0,10. La boca llegó a 0,0441 frente a un límite de 0,15. El cierre redujo la apertura observada de los dos ojos. Estos indicadores no califican el realismo.
- La correlación de textura de cuatro parches de mejilla entre el vestíbulo y el puerto corregido fue 0,899, 0,861 y 0,851 en los cuadros 0, 32 y 54. Con las dos personas distintas, los controles quedaron entre 0,358 y 0,608. Es una comparación de textura en estas tomas.
- [Cuatro comandos](study/linux/tokens.json) medidos con o200k_base pasaron de 362 a 181 tokens en conjunto frente a invocar directamente `take.py`. Elenco y escenarios predefinidos. Se excluyen configuración inicial, respuestas e inferencia. El archivo contiene las cadenas exactas.
- [Linux ARM64 en Docker](study/linux) decodificó Nai en 101,24 s, con 860 135 424 bytes RSS. Coincidieron los cuatro WAV. En los PNG cambiaron 1 663 de 125 829 120 valores de canal, en un nivel como máximo. El resultado de Ubuntu externo es independiente.

Para repetir la auditoría ejecuta `python3 tests/casting_check.py "$NEX" --detector --probe` con OpenCV y ffprobe. Sin las dos opciones se usan propuestas y observaciones guardadas. El control de dos caras simula las propuestas. El de imagen vacía y el del andén usan píxeles reales. Con tiktoken y el vocabulario ya en caché, `python3 tests/casting_agent.py "$NEX" --tokens` repite el recuento. [casting_decoder.py](../../tests/casting_decoder.py) exporta dos estados privados y comprueba su huella al decodificar en otro host. Para reproducir los PNG completos se necesitan los estados originales y el decodificador. Los recibos publicados permiten comprobar los controles, las muestras y los MP4.
