# Mirada 3D y entrega de NEX

Esta [beta](https://github.com/juanlop159/NEX/pull/198) es una continuación de Lumen. Desde una copia de la rama `beta/lumen-continuity` abre [el visor](../visor.html#giro) y pulsa **Mirada 3D**. Revisa la pupila del ojo en sombra en el cuadro 158 y el cierre del párpado en el 170. Se pueden guardar las dos fotos sin compresión de video.

[Inés](ines/film.mp4) · [Ciro](ciro/film.mp4) · [Nai](nai/film.mp4) · [Luz](luz/film.mp4)

## Para asistentes con acceso a una terminal

> Usa la rama beta/lumen-continuity de NEX. Prueba la escena nocturna incluida sin descargar modelos. Entrégame el MP4, cuatro fotos, la música y el máster. Separa lo que se generó antes de lo que acabas de calcular.

El visor funciona sin instalación. Para ejecutar el ejemplo en un host autorizado, usa Go 1.23, Python 3.11, NumPy, Pillow, OpenCV y FFmpeg con ffprobe, libx264 y FFV1. El [flujo de Ubuntu](../../../.github/workflows/lumen-continuity.yml) fija las versiones de las bibliotecas de Python. Desde la raíz del repositorio, en Apple silicon o Linux x86-64, usa una carpeta de salida nueva.

```sh
export NEX_NO_UPDATE=1
sh build.sh --scene
exe="$PWD/bin/nex-$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m | sed 's/x86_64/amd64/')"
python3 tests/lumen_replay.py "$exe" muestra
```

En Linux ARM64 sustituye las dos líneas de compilación y selección por las siguientes, como en el trabajo remoto.

```sh
exe="$PWD/host"
CGO_ENABLED=0 go build -tags=nexscene -trimpath -o "$exe" ./cmd/nex
```

El ejemplo procesa una película archivada de Nai y Eli. Usa las posiciones del rodaje, la textura generada anteriormente y la pista de luz. NEX vuelve a sintetizar las cuatro pistas a 48 kHz y selecciona cuatro instantes de giro. Busca `film.mp4`, `master.mkv`, `resonance.wav` y `replay.json`. Hay cinco cuadros de inspección además de las cuatro fotos de la escena. No se ejecuta difusión. La carpeta de ejemplo es independiente de un proyecto de Lumen.

Para crear una escena nueva sigue la [guía de Lumen](../README.md). Los modelos SD 1.5 y TAESD y sus [licencias](../../neural/README.md) van por separado. Con el rodaje completo en `rodaje` y sus materiales en `reparto`, el acabado y la exportación se hacen sin más pasos de difusión.

```sh
./giro rodaje -o mirada --pause 43
./giro rodaje -o mirada --resume
./entrega mirada -o kit --master
```

Para conservar el acabado anterior basta `./entrega rodaje -o kit`. Usa `-f 0,61,158,170,194` si prefieres escoger cinco fotos. Si tienes los archivos separados usa `./giro lumen-final --control faro-original --portrait retrato -o mirada`. El segundo acabado de párpados es opcional. El exportador requiere la secuencia intacta, sus recibos, AVI, MP4 y cuatro WAV, además de un sistema con publicación exclusiva de carpetas en macOS o Linux. Rechaza sobrescrituras.

## Qué cambió

[El programa NEX](../socket.nex) coloca cada iris sobre el rayo de su propio globo, transforma la normal del reflejo al espacio de la cabeza y calcula la visibilidad del brillo. La cámara, la luz y los rayos tienen un reloj común. El [acabado](../continuity.py) proyecta el disco del iris en los ejes inclinados del párpado, atenúa el brillo anterior y usa una sombra móvil bajo el borde superior. Filtra en coordenadas del retrato y limita la transferencia al aparecer pliegues o estiramiento extremo. La geometría es aproximada. Los primeros retratos y las poses de parpadeo se generaron con modelos neuronales. La nueva proyección corre con NEX alojado en Go y Python.

El nuevo acabado sigue siendo opcional. En Inés se recupera parte de la textura de la cara. En Nai disminuye el error medio de la mirada, pero la coincidencia de textura empeora. En Luz y Ciro la mirada se aleja del objetivo medido. Aún hay bandas visibles en la barba, ojos demasiado abiertos en ciertos planos y fondos simplificados.

## Ensayo en M4

Se usó el segundo acabado de [#197](https://github.com/juanlop159/NEX/pull/197) como control de Inés, Luz y Nai, y el primer [Lumen](https://github.com/juanlop159/NEX/pull/195) para Ciro. Las cuatro tomas se interrumpieron tras 43 cuadros y continuaron con otros 237. En cada toma se comprobaron los 280 PNG, los 133 del segundo personaje sin cambios y los cuatro WAV exactos. Cada máster conservó los 280 RGB y 672 000 pares estéreo. Estos tiempos suman los procesos de acabado. El RSS máximo por proceso excluye el exportador y la medición.

| Personaje | Textura MP4 de 147 | Textura MP4 de 65 | Error de pupila en px | Variación en px/cuadro² | Tiempo | RSS |
|---|---:|---:|---:|---:|---:|---:|
| Inés | 81 → 102 | 23 → 37 | 3.94 → 3.88 | 0.900 → 0.921 | 41.73 s | 182 MB |
| Ciro | 142 → 147 | 62 → 65 | 3.55 → 4.23 | 0.848 → 0.820 | 33.64 s | 186 MB |
| Nai | 113 → 100 | 38 → 33 | 3.69 → 3.36 | 0.843 → 0.699 | 35.72 s | 177 MB |
| Luz | 127 → 131 | 57 → 60 | 2.41 → 2.74 | 0.595 → 0.876 | 44.40 s | 191 MB |

La textura cuenta en cuántos cuadros la zona facial coincide mejor con el retrato previsto entre los candidatos del mismo ensayo. El primer dato cubre las dos apariciones completas del personaje. El segundo mantiene la prueba histórica de los cuadros 146 a 210. Los candidatos varían según el reparto. La métrica no certifica identidad. El error es la distancia media de las pupilas detectadas con Vision a los objetivos en el retrato de 512 px, en 132 cuadros de ojos abiertos por personaje. La variación se mide con la segunda diferencia de posición respecto al contorno del ojo en 56 tríos de cuadros. Incluye movimiento voluntario y ruido del detector.

Se ensayó además una compresión H.264 de CRF 8 frente a la habitual de 14, sin cambiar el render. Las dos versiones de Nai dieron 101 → 100 coincidencias de 147 con CRF 8. Los MP4 de esa prueba rondaron 6 MB. Se conservó el perfil habitual y se añadió el máster opcional para comprobar el contenido sin pérdidas.

## Misma entrada en Ubuntu y en Mac

El [trabajo remoto](https://github.com/juanlop159/NEX/actions/runs/50557499425) ejecutó el código de `c76fbf37899e1bcf9cfdef22829181c386298599` en Ubuntu 24.04 x86-64 y ARM64. Se verificaron los [dos ZIP de GitHub](ubuntu/pull.log). Se recuperaron cinco originales PNG para una prueba corta y se procesó el mismo MP4 previo de 280 cuadros en los tres equipos. Se conservaron las observaciones desfavorables. Las mediciones de textura sobre las descargas se hicieron en la Mac.

| Equipo | Tiempo de la repetición | RSS del proceso | Textura del máster / 147 | Textura del MP4 / 147 |
|---|---:|---:|---:|---:|
| Ubuntu ARM64 | 69.00 s | 143 MB | 118 | 103 |
| Ubuntu x86-64 | 62.11 s | 171 MB | 118 | 107 |
| Mac M4 | 58.22 s | 153 MB | 118 | 109 |

Las [entradas RGB de Ubuntu](ubuntu/linux.json) fueron idénticas en los 280 cuadros. Los másteres coincidieron en los cuatro WAV y 225 cuadros completos. Cambiaron 75 valores de canal, todos por una unidad. El máster conserva los RGB de su propio proceso y el PCM exacto, sin recuperar el detalle que perdió la fuente antes del ensayo. El visor usa los originales PNG del ensayo local, por eso sus resultados son distintos de esta repetición sobre el MP4 archivado.

El flujo ARM64 pasó. En x86-64 falló el control histórico de `tests/axis_check.py:208` sobre las películas anteriores. Con FFmpeg 8.1 siguen faltando 646 y 956 pares diferentes respecto al conteo de la Mac. Al pasar los mismos flotantes por el conversor nativo y el escalar de ARM64 difieren hasta en una unidad. En x86-64 ambos conversores redondean igual. También cambian valores antes de convertir, así que la diferencia de redondeo no explica por sí sola la falta de igualdad. Se mantuvieron la prueba y las referencias.

## Tokens y comprobación

La [comparación ejecutada](tokens.json) usó el mismo rodaje y las mismas nueve salidas en las dos rutas. Con o200k_base, `./entrega take -o kit` consumió siete tokens de orden y diez de respuesta. Copiar los nueve medios con expansión de llaves en Bash, conociendo de antemano los cuatro índices, consumió 26 de orden y cero de respuesta. El ahorro fue de 34.6 % en esa entrega. El historial, el prompt inicial, el cómputo y los modelos no forman parte de la cuenta. La medición de tokens requiere tiktoken.

```sh
python3 tests/lumen_socket.py "$exe"
python3 tests/lumen_turns.py "$exe"
python3 tests/lumen_conversion.py tools/axis/study
python3 tests/axis_check.py "$exe" --probe
```

La primera prueba incluye un rayo deliberadamente inválido y compara 1,120 rayos con matrices independientes. La segunda decodifica las ocho películas, reutiliza las observaciones archivadas y recalcula las coincidencias MP4 y la variación de pupilas. Las observaciones PNG, el error del objetivo y la prueba de entrega completa requieren los originales locales. La tercera prueba aísla la conversión de sonido. La cuarta mantiene el requisito original de audio.

```sh
python3 tests/lumen_delivery.py "$exe" mirada --master
python3 tests/lumen_delivery_tokens.py mirada
python3 tests/lumen_compare.py descarga-arm/replay descarga-x86/replay
```
