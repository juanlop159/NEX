# Pivote y luz de contorno · beta

Al girar la cabeza, la barbilla de Eli debe seguir el cabeceo y conservar la relación entre boca, bigote y canas. La corrección mejora el seguimiento de la textura en dos tomas. El jurado ciego prefirió la forma anterior en el andén. **Pivote queda apagado por defecto**. Al final de esta página hay otra prueba de enfoque que se puede examinar por separado.

## Una orden para asistentes

Necesitas una terminal con [NEX compilado para escenas, pesos y reparto](ESTRENO.md). Un set reutilizado debe conservar su ejecutable, su caché y el motor del rodaje. Para un proyecto nuevo, pide el presupuesto y sustituye el número y el motor según el plan.

```sh
./estreno 'Luz Eli muelle cuerdas+asiente+pulso'
./estreno 'Luz Eli muelle cuerdas+asiente+pulso' --cpu 292 --pivote --arco --master -o cine
```

Con un set ya preparado usa sólo esta orden. Sin `--pivote` queda la versión anterior de la mandíbula. Los archivos de salida requieren una carpeta nueva. Si las rutas están fuera de los valores predeterminados, añade `--cache RUTA` y `--weights RUTA`.

```sh
./estreno set --pivote --arco --master -o cine
```

Abre **cine/kit/film.mp4**. El kit contiene cuatro fotos, cuatro pistas WAV, la película, el manifiesto y, con `--master`, video FFV1 y audio PCM. El proyecto mantiene las etapas intermedias. Para el comando desde set en el andén medimos 831 MiB en disco. Se reutilizó la difusión y se volvió a ejecutar el decodificador.

- `--arco` une la mirada dirigida, el contacto entre mejilla y párpado, la sombra de dos fuentes de luz y la reapertura de los ojos. También sirve con `./estreno set actuacion apertura --arco --master -o cine`. Necesita el pase `actuacion/ojos`. Si ya tienes la película de Iris, usa [el montaje con --iris](ARCO.md).
- `--pivote` actúa sobre el segundo personaje durante el giro. Se puede pedir al ejecutar `./actuar set --contraplano --pivote -o actuacion`. Al montar una actuación existente la decisión ya está registrada.
- El comprobador rechaza una reapertura de otra toma, cambios de cámara, mezcla de ojos y cambios en los sellos de origen. Conserva el set si una etapa falla.

[Conteo reproducible](../../tests/lumen_estreno_tokens.py) con tiktoken 0.12.0 y o200k_base. Desde set, 54 → 16 tokens. Desde texto, 80 → 34. Sólo se midieron comandos con destinos nuevos, rutas por defecto y presupuesto conocido. La prueba en Metal verificó que 1,453 archivos de medios de la orden corta desde set coinciden byte por byte con la ejecución por etapas, incluido el máster. La cuenta desde texto no prueba la ejecución en Ubuntu.

## Qué cambió en el giro

La malla proyecta la cabeza en tres ejes. El material bajo la boca se unía a una tabla que sólo conocía el giro horizontal. [pivot.nex](pivot.nex) deshace la inclinación y el cabeceo alrededor del oído con la profundidad visible de cada punto antes de consultar la tabla. La máscara se desvanece dentro del borde del rostro. Se repite cada cuadro de control con el decodificador original antes de aceptar ningún cambio. La salida se limita al mentón y se rechaza cualquier solapamiento con la mirada.

| Andén, cuadro 116 | Regreso, cuadro 241 |
|---|---|
| ![Control al asentir](measurements/pivote/control-116.png) | ![Control al volver](measurements/pivote/control-241.png) |
| ![Pivote al asentir](measurements/pivote/pivote-116.png) | ![Pivote al volver](measurements/pivote/pivote-241.png) |

Arriba está el control de Arco. Abajo se suma Pivote. Los giros son de −27.46° y −27.38°, con cabeceo de 5.88° y −0.21°. El mechón de canas cambia de dirección y densidad. En 24 imágenes mezcladas del andén el jurado independiente prefirió el control en dos grupos y empató en el tercero. La prueba fue visual sobre cuadros fijos.

| Medición en Apple M4, control → Pivote | Andén | Muelle |
|---|---:|---:|
| Variación relativa del detalle del mentón ↓ | 0.2912 → 0.2379 | 0.2953 → 0.2405 |
| Contraste local RMS | 5.39 → 5.43 | 4.99 → 5.03 |
| Distancia de forma al regreso en PNG ↓ | 4.5031 → 4.5051 | 4.1868 → 4.0463 |
| Distancia al regreso en MP4 ↓ | 4.5718 → 4.5546 | 4.2450 → 4.2475 |

En cada toma se proyectaron los mismos vértices de la barbilla en 71 pares consecutivos con giro mínimo de 15°. Se midió la diferencia RMS de luminancia en una banda de detalle y se dividió por su contraste RMS. La expresión y la luz también influyen. Para forma se usaron los marcadores de Vision sobre la película de Iris, la galería fija del primer plano de cada actor y los regresos con ojos abiertos. [El cálculo de NEX](rasgos.nex) normaliza la distancia entre ojos a 100. Es un indicador de geometría. Los marcadores pueden cambiar aunque el RGB de ambos ojos sea idéntico. En ambos másteres cambiaron 86 de 280 cuadros, exclusivamente a partir de la fila 267 contando desde cero. Cada uno contiene 672,000 muestras estéreo y conserva el audio original.

## Experimento independiente de enfoque

En el andén, el píxel (352, 212) del cuadro 85 tenía cobertura de foco 1.00 donde el soporte de la placa era 0.21. Se veía parte del andén nítido sobre el pómulo. El primer intento desenfocaba la oreja al girar. La prueba acotada limita el foco en un solo lado y retira la corrección al alcanzar 20° de giro. Conserva la luz calculada antes del enfoque.

| Placa de control animada | Foco limitado al pómulo |
|---|---|
| ![Andén, antes](measurements/pivote/anden-antes.png) | ![Andén, prueba de foco](measurements/pivote/anden-foco.png) |
| ![Muelle, antes](measurements/pivote/muelle-antes.png) | ![Muelle, prueba de foco](measurements/pivote/muelle-foco.png) |

Estas imágenes salen de la actuación original del set antes de dirigir los ojos. La prueba se ejecutó en siete cuadros de cada escena. Los cuadros 116 y 241 se conservaron píxel por píxel. En una segunda revisión ciega de 28 imágenes el jurado prefirió el contorno limitado en los cinco cuadros afectados de cada escena y empató en el resto. Persisten un arco azul junto a la sien y estrías rojas en la bufanda del muelle. Este experimento queda fuera de las películas de Estreno.

## Reproducir

Usa el ejecutable del rodaje y la misma configuración en ambos proyectos. Para el muelle de la muestra se agregó `--solapa` en ambos. El control no cambia los parámetros del guion. Las observaciones de Vision requieren macOS.

Asigna a `EXE` la ruta del ejecutable, por ejemplo `EXE=bin/nex-darwin-arm64` en Apple silicon.

```sh
python3 tests/lumen_pivot.py "$EXE"
./estreno set --arco --master -o control
./estreno set --arco --pivote --master -o prueba
python3 tests/lumen_pivot_film.py "$EXE" set control/actuacion prueba/actuacion reparto
python3 tests/lumen_bundle.py "$EXE" --film set prueba/actuacion prueba/arco --arco
python3 tests/lumen_join.py "$EXE" --film set prueba/actuacion prueba/apertura prueba/arco prueba/kit --controls
python3 tests/lumen_focus_probe.py "$EXE" set reparto foco --frames 85 86 87 98 103 116 241
```

[Mediciones y huellas](measurements/pivote/medicion.json) · [Pruebas en Ubuntu ARM](../../.github/workflows/lumen-estreno.yml). El experimento usa los dos escenarios de NEX y un segundo actor. No se ha establecido estabilidad de identidad para personas ni escenas arbitrarias.
