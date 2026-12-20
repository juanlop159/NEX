# Relieve y montaje por planos

Los registros de esta página son históricos. La [variante con filtros de material en NEX](EMISOR.md) conserva la interfaz `--skin` y tiene huellas propias. Termina cada trabajo con los programas con los que empezó.

Beta [#201](https://github.com/juanlop159/NEX/pull/201). Para revisar el giro de un personaje en la [toma nocturna](TOMA.md) de dos personas. La salida habitual de [Ojos](OJOS.md) sigue siendo la recomendada. Los ejemplos usan la raíz del repositorio, Python 3.11 y la ruta del ejecutable para Apple silicon. En Linux x86-64 usa `bin/nex-linux-amd64`. Conserva el entorno de Toma, con FFmpeg y ffprobe.

## Para un asistente que sólo tiene terminal

Compila una vez. Para revisar las mediciones incluidas bastan NEX, Python, NumPy, Pillow y OpenCV. No se descargan retratos ni pesos.

```sh
sh build.sh --scene
exe=bin/nex-darwin-arm64
python3 tests/lumen_relief_review.py "$exe" --gate
```

El proceso devuelve 3 cuando una métrica retrocede. El conjunto publicado contiene 29 retrocesos en 72 comparaciones. Una entrada ausente, una película equivocada, un cómputo inconsistente o un fallo del intérprete es un error de ejecución. Para investigar sólo un caso usa `python3 tests/lumen_relief_review.py "$exe" --details --take ines`.

- FL y FR son los errores medios de pupila del ojo izquierdo y derecho por debajo de 15° de giro. TL y TR usan giros de al menos 15°. Las distancias se expresan en unidades de píxel del material facial. Es una estimación a partir de puntos detectados por Vision sobre imágenes con ojos abiertos.
- `correlation` mide la correspondencia del patrón de las mejillas. Baja cuando cambia la forma de la textura. `error` es la diferencia absoluta media en la banda filtrada. En las alertas aparecen los cambios firmados, después menos antes. [alerts.nex](alerts.nex) elige los retrocesos antes del redondeo. [pupils.nex](pupils.nex) agrupa las observaciones. Se verifican ambos programas en los dos motores de NEX.
- [Medición de tokens](measurements/relief-tokens.json) con `python3 tests/lumen_eyes_tokens.py "$exe" --skin`, tiktoken 0.12.0, `o200k_base`. El comando y el JSON de respuesta ocupan 2,809 tokens con detalle o 280 con alertas. Ambos identifican las mismas 29 pérdidas y devuelven 3. Este ahorro del 90.0 % corresponde a esa pregunta de diagnóstico. El costo de generar una película, el contexto completo del asistente y otros tokenizadores quedan fuera de esta medida.

## Sobre una toma propia

Usa un directorio `set` y la caché `reparto` de la misma ejecución de Toma. Estos pasos no vuelven a ejecutar la red. El primer comando de render crea el control de ojos y el segundo activa `--skin`. Ambas revisiones parten de la misma toma. Cada salida requiere un destino nuevo.

```sh
./ojos set -o control-ojos
./ojos set --skin -o relieve --pause 67
cp relieve/turn/progress.json pausa.json
./ojos set --skin -o relieve --resume
python3 tests/lumen_skin.py "$exe" --job set/scene/control reparto control-ojos relieve pausa.json
python3 tests/lumen_transport.py "$exe" set/scene/control reparto control-ojos relieve
python3 tests/lumen_transport.py "$exe" set/scene/control reparto control-ojos relieve --delivery
```

El modificador `--video` en ambas llamadas y en la reanudación permite usar el archivo portátil de Toma. Requiere su MP4, controles, recibos, pistas y geometría. La pausa escribe 67 cuadros de salida. Para estimar la superficie se necesita la primera intervención completa de la toma previa, incluso el cuadro 80. La operación carece de modo en vivo.

Para aislar el efecto del códec sobre el contraplano, crea un par nuevo. La orden conserva ambos rodajes originales.

```sh
python3 tools/lumen/shots.py "$exe" control-ojos/turn relieve/turn -o planos
python3 tests/lumen_shots.py "$exe" --job control-ojos/turn relieve/turn planos
```

[shots.nex](shots.nex) encuentra los cortes por cambio de personaje y cuenta los cuadros distintos en cada plano. El exportador admite el diálogo de cuatro planos de 82, 64, 65 y 69 cuadros. Codifica por separado los planos distintos y reutiliza una sola codificación para los planos iguales. Mantiene x264, CRF 14, 20 fps, YUV 4:2:0 y el audio AAC de origen. Verifica los tiempos y los cuadros decodificados antes de entregar `planos/before.mp4`, `planos/after.mp4` y `planos/receipt.json`. La comparación exacta de los contraplanos se aplica **entre las dos películas por planos**. Ambas son nuevas codificaciones.

## Qué hace el material

[baseline.nex](baseline.nex) elige siete poses con ojos abiertos en la primera intervención. [deposit.nex](deposit.nex) usa [img_splat](../../docs/STUDIO.md) para depositar observaciones en la malla neutra de 512 × 512. Sus pesos usan la misma huella que la lectura con `img_surface`. El anfitrión Go implementa ambas operaciones. [surface_detail.py](surface_detail.py) filtra por visibilidad, deformación en ambos ejes y acuerdo entre vistas. Excluye ojos, labios y el borde del cuello. La segunda versión resta el detalle que ya existe antes de aplicar la corrección. Usa una banda de luminancia logarítmica para conservar la luz amplia de la escena nocturna. No calcula profundidad real, no inventa otra identidad ni entrena una red de video.

El testigo es el cuadro frontal 210 de la segunda intervención. Ninguna de las siete observaciones procede de ese plano. La prueba [lumen_transport.py](../../tests/lumen_transport.py) resuelve la correspondencia inversa de dos rejillas de 39 × 31 puntos, sin llamar al depósito. Mide los 46 cuadros de mayor giro del plano de regreso contra el mismo testigo PNG, también al decodificar la entrega. Las seis tomas corresponden a cinco personajes. Nai y Luz se usaron para elegir parámetros. Ubuntu es otra toma de Nai que partió de un MP4. Los resultados incluyen casos de ajuste y casos de comprobación.

## Resultados locales en M4

La primera variante de esta beta aumentó el contraste y perdió correlación en las seis tomas PNG. En la segunda, la correlación media de las mejillas pasó de 0.97125 a 0.97306 en PNG y de 0.95777 a 0.95933 en las películas continuas. La variación media entre cuadros consecutivos en coordenadas de piel pasó de 0.25217 a 0.25035 en MP4. El movimiento, la iluminación y el ruido pueden influir en esa medida.

| Toma | Correlación MP4 anterior → nueva | Aciertos en giro de 74, con detección nueva | Errores de ojo que suben en MP4, de 4 | Cuadros de contraplano que cambian con codificación continua |
|---|---|---|---|---|
| Nai | 0.93980 → 0.94281 | 10 → 11 | 3 | 21 |
| Luz | 0.98142 → 0.98061 | 24 → 30 | 2 | 19 |
| Nai de Ubuntu | 0.91716 → 0.92401 | 11 → 10 | 3 | 22 |
| Vera | 0.97489 → 0.97617 | 52 → 45 | 1 | 30 |
| Ciro | 0.96678 → 0.96522 | 74 → 73 | 2 | 7 |
| Inés | 0.96658 → 0.96718 | 17 → 21 | 3 | 88 |

Los aciertos comparan textura entre seis candidatos. Con coordenadas nuevas, los MP4 continuos pasaron de 188 a 190 de 444. Al mantener las coordenadas originales bajaron de 188 a 183. La señal depende de la localización. No demuestra que la identidad facial esté resuelta. Los ojos quedan protegidos en el PNG, aunque al volver a detectar el rostro se mueve la estimación. Luz y Ciro pierden correspondencia en la entrega. Persisten deformaciones del cabello, la barba y la mandíbula.

En las seis parejas, la codificación continua alteró al menos un píxel RGB de 187 de 798 cuadros del contraplano. Con el montaje independiente cambiaron 0 de 798. Los 3,948 paquetes de audio de las seis tomas conservaron contenido y tiempos. La prueba [lumen_shots.py](../../tests/lumen_shots.py) también exige cambios reales en ambos planos intervenidos. Las [mediciones de superficie y ojos](measurements/relief) y el recuento de 72 comprobaciones corresponden a la codificación continua. Para medir otra codificación se requieren registros independientes de Vision por cuadro. Con los PNG observados y `planos/before.jsonl` y `planos/after.jsonl` ya medidos, usa una carpeta de registros nueva.

```sh
python3 tests/lumen_eyes_review.py "$exe" --sibling --shots planos \
  --measure nai relieve set/scene/control control-ojos/turn reparto --records medidas --details
```

Volvimos a ejecutar Vision sobre los doce MP4 por planos. En esos archivos empeoraron 15 de 24 mediciones de pupila, frente a 14 de 24 en las películas continuas. En los PNG son 9 de 24. Puedes repetir el cálculo de las 48 comparaciones de PNG y montaje por planos desde sus registros.

```sh
python3 tests/lumen_eyes_review.py "$exe" --gate --records tools/lumen/measurements/relief/shots
```

El banco se conserva como beta. Los resultados de Ubuntu que generaron la entrada proceden de [7c6fa2c](https://github.com/juanlop159/NEX/actions/runs/50559910687). Para esta rama consulta la [generación ARM64 de la primera variante](https://github.com/juanlop159/NEX/actions/runs/50569371559) y la [revisión x86-64 de la segunda](https://github.com/juanlop159/NEX/actions/runs/50570389381). Son ejecuciones distintas.
