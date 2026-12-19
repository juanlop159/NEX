# El andén · NEX Encounter

Dos personas oyen una señal y cruzan la mirada. En una versión se alegran de verse. En la otra se despiden. **Cambia de final a los 9.05 s** para comparar las comisuras y el motivo musical. Descarga esta carpeta completa y abre [visor.html](visor.html) sin conexión, o reproduce [Reencuentro](study/reunion/film.mp4) y [Adiós](study/goodbye/film.mp4). Hay una [variación de cuerdas](cuerdas.m4a) en estéreo.

Esta beta usa una gramática breve y un montaje de seis planos. Los intérpretes aparecen por separado. Los fondos y actores ficticios provienen de texto y ruido con semilla. Se conservan los estados de actores ya generados por [Casting](../casting/README.md). No se suministraron fotografías de referencia. La escena emplea control programado de un relieve y un decodificador neuronal por cuadro. Aún faltan un modelo de movimiento aprendido, perfiles grandes, diálogo, planos compartidos y comprensión libre de texto.

## Para quien usa un asistente

Dale acceso autorizado a una terminal con el checkout de la beta. Si su entorno solo admite texto, puede preparar la orden y el JSON. La ejecución y los pesos deben estar disponibles en algún equipo. Usa la raíz del repositorio, Python 3 con NumPy y Pillow, y un ejecutable NEX de esta rama. Para planificar y validar las muestras publicadas se puede prescindir de los modelos. La opción `--probe` también requiere ffprobe.

```sh
sh build.sh
NEX=bin/nex-darwin-arm64
python3 tools/encounter/movie.py 'Nai Eli reencuentro' --nex "$NEX" --export toma.json
python3 tools/encounter/movie.py --job toma.json --nex "$NEX"
python3 tests/encounter_check.py "$NEX" --study
```

El primer comando de Python genera un plan y guarda una dirección editable en un archivo nuevo. Sin `--render` no hay inferencia. En Linux indica el ejecutable de la plataforma, por ejemplo `bin/nex-linux-amd64`. El campo `max_unet` acota los pasos de difusión con la caché vacía. No estima precio o tiempo.

- **Elenco**. Elige dos nombres distintos de Nai, Eli, Luz y Daro. Un actor puede fallar la comprobación de encuadre. Para nuevos adultos ficticios usa el formato de cinco campos de [Casting](../casting/README.md) con `--cast elenco.json` y una caché propia.
- **Acción**. Escribe `Nai Eli reencuentro`, `Nai Eli adiós`, `Nai y Eli se reencuentran en el andén bajo la lluvia` o `Nai and Eli reunite at the station in the rain`.
- **Opciones en orden**. Lugar `andén` o `muelle`, tiempo `lluvia` o `seco`, instrumento `piano`, `cuerdas` o `pad`. El campo `voice` selecciona un instrumento. El modo seco desactiva las gotas y cambia el ambiente sonoro. Los reflejos del piso y el texto de fondo del andén se conservan.
- **Edición**. En el JSON se pueden variar el momento de la señal, los cortes, la intensidad, los parpadeos, la variante de cada semilla de fondo y el lugar. El montaje, el orden de los intérpretes y la duración están acotados. La apertura muestra un tren en el andén predeterminado y pide un ferry en el resto de lugares.

### Escuchar y comparar sin modelos

```sh
python3 tools/encounter/agent/variants.py 'Nai Eli reencuentro / adiós / seco cuerdas' \
  --nex "$NEX" --audio --render --out sonido
```

Cada barra empieza otra versión a partir de la primera, hasta cinco cambios independientes. En `sonido/0`, `sonido/1` y `sonido/2` quedan `resonance.wav` (mezcla), `air.wav`, `music.wav`, `accent.wav` y los recibos. Los tres JSON numerados permiten retomar un encargo individual. El modo de audio no necesita GPU. Los cambios consecutivos de instrumento o de intención en la misma variante se rechazan.

### Fotos, video y recuperación

Se requiere [el entorno neuronal y los pesos locales verificados](../neural/README.md), OpenCV con clasificadores Haar y un backend compatible. Se probó la difusión de este estudio con MLX en M4. La prueba Linux del estudio decodificó los estados con PyTorch CPU. SD 1.5 tiene condiciones CreativeML Open RAIL-M y TAESD usa MIT. Los pesos y las cachés privadas quedan fuera del repositorio. La opción `--mp4` usa ffmpeg con H.264 y AAC. Usa directorios nuevos y conserva los archivos durante la ejecución.

```sh
WEIGHTS="$HOME/nex-sd15-pesos"
python3 tools/encounter/movie.py 'Nai Eli reencuentro' --nex "$NEX" --backend metal \
  --cache reparto --weights "$WEIGHTS" --render --out fotos --preview 15 73 181 213
python3 tools/encounter/movie.py 'Nai Eli reencuentro' --nex "$NEX" --backend metal \
  --cache reparto --weights "$WEIGHTS" --render --replay --mp4 --out cine --pause-after 73
python3 tools/encounter/movie.py 'Nai Eli reencuentro' --nex "$NEX" --backend metal \
  --cache reparto --weights "$WEIGHTS" --render --replay --mp4 --out cine --resume
python3 tools/encounter/agent/variants.py 'Nai Eli reencuentro / adiós / seco cuerdas' \
  --nex "$NEX" --backend metal --weights "$WEIGHTS" --cache reparto --replay \
  --preview 73 181 213 279 --render --out alternativas
```

El primer encargo prepara tres fondos completos aunque selecciones una sola foto. Una ejecución completa produce 280 PNG a 704 × 396, WAV, AVI y el MP4 opcional. `--replay` exige material compatible con el ejecutor, las semillas, el binario y las fuentes. Permite cambiar la actuación sin remuestrear. La reanudación verifica el prefijo terminado y requiere los mismos parámetros y `--replay`. Funciona después de preparar los estados. Las interrupciones durante la difusión inicial quedan fuera de esta prueba. Una carpeta de toma terminada se conserva intacta.

## Qué se midió

[Objetivos previos](study/Criterios.md) · [observaciones](study/measures.json) · [tokens](study/tokens.json) · [huellas](study/SHA256SUMS).

- Tres fondos SD 1.5 de 768 × 512, 60 pasos en total y 105.47 s usando los estados anteriores. Pico de MLX de 4.71 GB. Dentro de la máscara se conservaron exactamente 1 828 celdas latentes en Nai y 1 749 en Eli. Ninguna de estas medidas garantiza identidad perceptual.
- En [block.nex](block.nex) las dos actuaciones avanzan incluso fuera de campo. La mirada se inicia en los cuadros 58 y 101, el giro en 61 y 104. La ventaja programada es 150 ms. El máximo de guiñada es 13.9°. El reflejo, la pupila, el relleno frío y el borde ámbar responden a la misma señal. Se verifican el determinante de la proyección y el error de invertirla en cada cuadro.
- El cierre de ambos ojos disminuyó la apertura en los ocho picos de cada final. Vision detectó una cara en 242/242 PNG de Reencuentro y 241/242 de Adiós. Falló en [el cuadro 135](study/goodbye/frame_135.png). En los dos MP4 decodificados detectó 242/242. Los otros 38 cuadros de cada película muestran la estación.
- Comparamos siete momentos por final con los mismos instantes en `--mode still`, que conserva luz y cámara. La proyección nasal relativa al eje de los ojos cambió a la derecha en Nai y a la izquierda en Eli. En los 14 casos, la correlación de textura de mejillas fue mayor con el actor de origen que con el otro actor. El método usa cuatro parches y la misma búsqueda de traslación para ambos. Es una comparación entre dos texturas conocidas, sin validación biométrica.
- En el cuadro 181 la elevación de las comisuras de Nai aumentó 7.54 puntos de distancia entre ojos respecto al control, frente a 0.51 en Adiós. En Eli, cuadro 213, 5.61 y 0.22. El ensayo [de difusión en la boca](study/alternative/frame_213.png) redujo el gradiente medio local de 4.35 a 2.29. Quedó en `--mode neural` por la pérdida de textura. La versión habitual anima la sonrisa con geometría. El [recorte demasiado estrecho](study/tight/plate.png) también quedó descartado.
- Cada WAV estéreo a 48 kHz tiene 672 000 muestras por canal. En la pista [de acento](study/pcm.json) la primera muestra distinta de cero llegó dos muestras después del cuadro 54, a 2.70004 s. Los hashes de las cuatro pistas coinciden entre la edición de solo audio y cada película correspondiente.
- [Reanudación](study/paused.json) de 73 + 207 cuadros en 71.26 s y [control sin pausa](study/english/result.json) en 66.65 s. Los 280 PNG, WAV, AVI y MP4 coincidieron byte a byte. También coincidieron las 31 búsquedas directas. Se rechazaron [un cuadro alterado y otro final](study/refusals.log). Adiós tomó 77.53 s. Los tiempos incluyen la exportación del video y excluyen la difusión de los fondos. Los pilotos descartados se registraron aparte.
- **Tokens de entrada** medidos con [el script](../../tests/encounter_tokens.py) y `o200k_base`. Para tres variantes, las órdenes de cuatro fotos por variante bajaron de 171 a 65 tokens, las de audio de 120 a 45. Para tres MP4 se contaron 150 frente a 58 en las órdenes equivalentes. Se probaron tres juegos de fotos, tres bandas sonoras y dos finales completos del andén. La orden breve cuesta 7 tokens frente a 16 de la frase en español y 107 del JSON compacto. Las herramientas, respuestas, cómputo y factura del proveedor se miden aparte.

## Portabilidad y auditoría

```sh
python3 tests/encounter_check.py "$NEX" --probe
python3 tests/encounter_measure.py tools/encounter/study
python3 tests/encounter_tokens.py "$NEX"
```

El último comando usa tiktoken con el vocabulario disponible. Las mediciones de pantalla leen los puntos de Vision guardados y los fotogramas publicados. La verificación del MP4 usa ffprobe. Para repetir la comparación entre ejecutores, transfiere únicamente estados propios a un entorno autorizado. El emisor verifica la procedencia de los estados y devuelve una huella que el receptor debe recibir por un canal de confianza. Este ensayo usa el elenco predeterminado, la actuación estándar y un decodificador TAESD compatible.

```sh
python3 tests/encounter_transfer.py --nex "$NEX" --receipt cine/result.json --cache reparto --out estados
python3 tests/encounter_transfer.py --nex bin/nex-linux-arm64 --states estados \
  --sha "$HUELLA" --weights "$WEIGHTS" --out linux/reunion
```

[Linux ARM64 en Docker sin red](study/linux/reunion/cpu.json) tardó 158.46 s en decodificar, proyectar y exportar los 280 cuadros, AVI y cuatro WAV. Python se ejecutó en ARM64. La prueba de contratos también ejecutó NEX AMD64 por traducción. [Comparación](study/linux/compare.json) de 234 178 560 valores RGB con Metal, 2 658 distintos, diferencia máxima de 1/255, cuatro WAV idénticos. Para repetir la comparación completa, reúne los originales en `reunion`, `linux/reunion` y `states` y ejecuta `python3 tests/encounter_measure.py RUTA --compare`. El estudio publicado solo incluye una selección de PNG. La generación autónoma en Ubuntu externo sigue pendiente.

## El muelle · prueba con otro reparto

[Original](study/pier/film.mp4) · [Ajuste del cabello](study/final/film.mp4) · [Criterios](study/Muelle.md) · [Medidas](study/pier-metrics.json).

Se reutilizaron Luz y Nai, con Nai en el lado opuesto del encuadre. El nuevo montaje desde una orden corta, incluidos 60 pasos para los fondos, tardó 170.69 s en M4. Vision encontró una sola cara en los 242 fotogramas de actuación, tanto en originales como en el video comprimido, en ambas versiones. Las dos redujeron la apertura en los ocho parpadeos. En el andén, la nariz de Nai se desplazó hacia la derecha respecto a sus ojos. En el muelle, hacia la izquierda. Se verificó el mismo recibo de actor y en cada muestra de control la correlación de las mejillas fue mayor con su propia fuente que con la otra actriz.

En la primera toma se ve un borde vertical en la chamarra de Luz. El ensayo opcional mide la diferencia azul menos rojo del fondo del retrato de origen y calcula una envolvente de 48 puntos. El programa NEX de distancia a la silueta protege el interior durante una nueva difusión con la misma semilla. El área protegida pasó de 1 660 a 2 322 celdas, incluyendo pelo y ropa. En este caso se conservan más rizos y desaparece la línea vertical. La chamarra sigue naranja en lugar de índigo y aparece un árbol junto al pelo. El barco en el plano inicial se confunde con la terminal. El ensayo es específico para fondos simples y fríos, pelo oscuro y ropa cálida. No presupone segmentación general.

```sh
python3 tools/encounter/movie.py 'Luz y Nai se despiden en el muelle seco con cuerdas' \
  --nex "$NEX" --backend metal --weights "$WEIGHTS" --cache reparto --mp4 --render --out muelle
python3 tools/encounter/agent/edge.py --nex "$NEX" --receipt muelle/result.json \
  --cache reparto --weights "$WEIGHTS" --role 1 --preview 43 47 73 84 158 181 199 259 266 279 --out rizos
python3 tools/encounter/agent/conform.py --nex "$NEX" --cache reparto --weights "$WEIGHTS" \
  --take muelle --edge rizos --out muelle2
python3 tests/encounter_measure.py tools/encounter/study --pier
```

Revisa los diez cuadros antes de aplicar el cambio. El ensayo usa 20 pasos adicionales y tardó 38.53 s. El montaje final reutilizó el ensayo, tardó 43.17 s y comprobó las diez muestras. Cambiaron los 149 cuadros de Luz. Los otros 131 PNG y las cuatro pistas WAV conservaron sus huellas. El cambio puede regenerar el fondo completo de los planos de la persona seleccionada. No se mezclan ramas ni se alteran las muestras originales con estos comandos.
