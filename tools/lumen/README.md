# Lumen · beta de NEX

Abre [visor.html](visor.html) en un navegador desde una copia de la rama `beta/neural-lumen`. Conserva también la carpeta vecina `prism`. Desliza la línea sobre los ojos en **Mirada**, revisa **Parpadeo** y pulsa **Pupilas**. Puedes escuchar la mezcla y guardar el MP4. El visor funciona sin red ni pesos.

[Ciro](study/ciro/final.mp4) · [Luz](study/luz/final.mp4) · [Nai](study/nai/final.mp4) · [Inés](study/natural/final.mp4) · [Inés con tinte](study/ines/final.mp4)

## Para ChatGPT, Claude o un asistente con terminal

> Usa NEX, rama beta/neural-lumen. Haz una escena nocturna de Nai y Eli en el andén. Antes de generar, calcula el presupuesto. Conserva la toma de control, interrumpe el acabado tras 43 cuadros y reanúdalo con cuatro fotos. Entrega el video, las fotos y la mezcla. Revisa el ojo en sombra y los cambios de cara durante el giro.

Desde la raíz de esta rama, prepara Go 1.23, Python 3.11 con NumPy, Pillow y OpenCV con Haar. La primera orden de Lumen solo calcula el plan. Con caché vacía, la escena indica un máximo de 292 pasos U-Net.

```sh
export NEX_NO_UPDATE=1
sh build.sh --scene
./lumen 'Nai Eli tren'
```

Para ejecutar necesitas un entorno con cómputo, FFmpeg con H.264 y AAC y los cinco [archivos neuronales verificados](../neural/README.md) en `~/nex-sd15-pesos`. SD 1.5 y TAESD se distribuyen por separado y conservan sus licencias. En Linux usa el motor CPU con PyTorch y safetensors. En Mac con Apple silicon y MLX puedes cambiar `--cpu` por `--metal`. Deja espacio para dos secuencias completas y la caché. El cálculo y los pesos corren en el equipo que ejecuta los comandos.

```sh
./lumen 'Nai Eli tren' --cpu 292 -o rodaje --pause 43
./retoma rodaje --photos
```

La primera orden genera el reparto, termina `rodaje/control` y pausa `rodaje/final`. Conserva el mismo ejecutable, código y caché de reparto. La segunda orden valida los 43 cuadros y el origen, termina la película y extrae cuatro fotos de los instantes definidos en el guion. Lee solo el papel seleccionado del estado de la escena y delega la verificación completa a Lumen. No habilita difusión. Para una carpeta de caché distinta pasa `--cache carpeta` a las dos órdenes. Si ya terminaste la película y solo faltan las fotos, usa `./lumen --from rodaje/control --photos -o fotos` con el mismo reparto y la misma selección de personaje.

- Compara `rodaje/control/film.mp4` y `rodaje/final/film.mp4`. Ambos duran 14 s y tienen 280 cuadros a 704 × 396.
- Las fotos quedan en `rodaje/picks/`. Los cuatro WAV de `final/` contienen música, ambiente, acento y mezcla estéreo a 48 kHz. Para componer sin generar imágenes prueba [Prisma](../prism/README.md).
- Cada carpeta conserva `result.json`. El costo de difusión de la primera etapa se registra en `control/result.json`. El límite cero exige un reparto reutilizable.
- Para trabajar sobre una toma completa de Faro o el control de Lumen usa `./lumen --from rodaje/control -o variante --actor eli`. El acabado requiere la caché que originó la toma. Si aplicas `--tint`, también debe existir un material compatible de Prisma.
- Si solo quieres ver resultados, usa las películas publicadas. Un chat sin ejecutor puede escribir el proyecto, pero necesita dónde correrlo.

## Un personaje nuevo

```sh
./lumen 'Ciro Nai muelle cuerdas+pulso' --new 'adult man with hazel eyes wide open, short black hair, neat short beard, dark linen shirt' --metal 358 -o muelle
```

El primer nombre debe ser nuevo. Puedes dar una descripción en inglés de hasta 98 caracteres ASCII y `--seed` para cambiar la semilla inicial de 6431. El segundo personaje pertenece al [reparto](../beacon/cast.json). Se usa la gramática breve de [Faro](../beacon/README.md), con dos personajes y dos entornos. La calibración puede rechazar un rostro. En el ensayo de Daro, cuatro candidatos y un refinamiento agotaron 93 pasos sin conseguir un par ocular válido. Se documentó el fallo antes de probar a Ciro.

## Qué cambia

El operador alojado [img_surface](../../docs/STUDIO.md) proyecta tres canales con signo sobre las coordenadas visibles de una malla. Estima la huella por sus dos ejes principales y toma hasta 16 muestras bilineales por punto. Lumen recupera parte de la textura del retrato neuronal original, limita desviaciones locales de color y calcula el reflejo del iris según la luz, la dirección de mirada y la oclusión de los párpados. La luz nocturna y la geometría proceden de Faro. Este acabado añade cero pasos de difusión. El tinte opcional reutiliza un material de 12 pasos creado antes.

El programa NEX controla cámara, animación, muestreo, selección y parte de la medición. El ejecutable alojado está escrito en Go y el entorno Python coordina inferencia y composición. La secuencia anima estados neuronales sobre geometría aproximada. Siguen visibles franjas en la barba de Ciro, manchas en Inés, problemas en el ojo lejano y fondos simplificados. La prueba cubre giros de unos 31 grados.

## Resultados pareados

[Protocolo](protocol.md) · [resumen](study/results.js) · [huellas](study/manifest.json). Cada celda muestra control → Lumen. Para cada personaje se compara el mismo plano de 65 cuadros, con la misma música y el mismo codificador local. En Nai se recodificó el control desde sus PNG de Linux ARM64. Los otros controles conservaron el MP4 original. Las tomas se terminaron en la Mac.

| Toma | Textura PNG | Textura MP4 | Pupilas MP4 en px/cuadro² | Mayor pérdida consecutiva en MP4 |
| --- | ---: | ---: | ---: | --- |
| Ciro | 64 → 63 | 65 → 62 | 0.929 → 0.848 | 190–191 |
| Luz | 58 → 59 | 49 → 59 | 0.542 → 0.658 | 170–171 |
| Nai | 44 → 42 | 52 → 46 | 0.846 → 0.619 | 179–182 |
| Inés | 39 → 39 | 44 → 36 | 1.056 → 1.108 | 148–150 |
| Inés con tinte | 39 → 39 | 44 → 34 | 1.056 → 1.092 | 148–150 |

La textura cuenta cuántas veces la referencia esperada obtiene la puntuación más alta. Los bancos de candidatos cambian entre escenas. Los cuadros están correlacionados. La segunda diferencia de la pupila respecto al centro del ojo se agrega mediante la raíz cuadrática sobre 56 tríos por toma sin parpadeo programado. Incluye ruido de Vision y movimiento intencional. Ninguna de estas cifras certifica identidad ni realismo. La intervención sigue siendo opcional.

En M4, Ciro y Nai consumieron 233 pasos con caché vacía. Se midieron 436.59 s de control y 40.79 s de acabado en dos procesos, con pico MLX de 4.71 GB en la creación del reparto. El control y el acabado se reprodujeron desde la caché con los mismos 560 PNG y ambas películas. En cada par se preservaron los 133 PNG del segundo personaje y los cuatro WAV. Se modificaron 147 cuadros del primero.

[Dos ejecuciones reales](study/tokens.json) desde la misma pausa, con o200k_base, pasaron de 48 a 16 tokens de entrada y de 30 a 19 de salida. El ahorro de 78 a 35 cubre la reanudación y cuatro fotos. Se excluyen el plan inicial, el historial del asistente y los costos del entorno de ejecución.

## Verificación

```sh
go test ./...
go test -tags=nexscene ./...
python3 tests/lumen_check.py bin/nex-darwin-arm64
python3 tests/lumen_study.py bin/nex-darwin-arm64
python3 tests/lumen_audio.py tools/axis/study
```

En Ubuntu x86-64 cambia el ejecutable por `bin/nex-linux-amd64`. Para repetir la comparación de tokens, guarda una copia de `final/progress.json` en la pausa de 43 y usa `python3 tests/lumen_tokens.py EJECUTABLE ESCENA COPIA CACHE` con tiktoken y el mismo codificador. El estudio vuelve a decodificar nueve películas con las observaciones archivadas de Vision y verifica las muestras PNG incluidas. Los 1,400 PNG de los cinco acabados se comprobaron al producir el estudio. El repositorio conserva sus huellas, los cuadros 158 y 170 y las observaciones.

[Ubuntu](study/ubuntu.json) contiene los recibos de [Duet](https://github.com/juanlop159/NEX/actions/runs/50483595158), [Faro](https://github.com/juanlop159/NEX/actions/runs/50482923935) y [Prisma](https://github.com/juanlop159/NEX/actions/runs/50487853637). Los tres produjeron películas. En Faro y Prisma falló la comprobación AAC histórica de Axis. [La ejecución de Lumen](../../.github/workflows/neural-lumen.yml) vuelve a generar desde texto y conserva la comprobación estricta. [El diagnóstico en M4](study/audio-m4.json) separa decodificación nativa, escalar y de punto fijo.
