# Ojos en una escena nocturna

[Estudio experimental de NEX](ESTRENO.md) sobre los ojos de una actuación dirigida. Usa el mismo reparto y el ejecutable con que creaste la toma. La ruta corta acepta una carpeta de `./estreno` que contenga `set` y `actuacion`. Si el reparto está fuera de `reparto`, añade `--cache RUTA`. Usa una carpeta de salida nueva para cada versión.

```sh
./iris cine --film -o ojos
./iris cine --anillo -f 57,78,120,156 -o fotos
./iris cine --anillo --film -o anillo
```

La primera orden produce la variante Iris. La segunda genera cuatro PNG para revisar la dirección de mirada y el borde del iris. La tercera entrega 280 PNG, cuatro WAV, MP4, AVI, un máster FFV1 con PCM y el recibo `result.json`. Si la actuación se guardó aparte, usa `./iris cine/set otra/actuacion --film -o otra-luz`. El estudio parte de la actuación anterior al pase de reapertura de párpados. Conserva los parpadeos y el sonido de esa actuación. Cada estudio reutiliza las vistas ya sintetizadas y consume cero pasos U-Net adicionales.

La orden de película pasa de 14 a 8 tokens con el atajo en Iris y de 17 a 11 en Anillo. Se midió el texto de las órdenes con `o200k_base`. El cómputo y la conversación se cobran de acuerdo con el entorno que los ejecute.

## Qué se puede ver

Compara los originales en el mismo instante. En 057 fíjate en la pupila del ojo en sombra. En 156 revisa el límite inferior de la pupila y la posición del reflejo. Amplía cada enlace por separado para evitar el reescalado de GitHub.

| Cuadro | Actuación | Iris | Anillo |
|---|---|---|---|
| 057 | [Control](measurements/iris/control-057.png) | [Iris](measurements/iris/iris-057.png) | [Anillo](measurements/anillo/anillo-057.png) |
| 078 | [Control](measurements/iris/control-078.png) | [Iris](measurements/iris/iris-078.png) | [Anillo](measurements/anillo/anillo-078.png) |
| 120 | [Control](measurements/iris/control-120.png) | [Iris](measurements/iris/iris-120.png) | [Anillo](measurements/anillo/anillo-120.png) |
| 156 | [Control](measurements/iris/control-156.png) | [Iris](measurements/iris/iris-156.png) | [Anillo](measurements/anillo/anillo-156.png) |

En una evaluación ciega de 27 imágenes fijas agrupadas por cuadro, un modelo independiente prefirió Iris en 9 de 9 ternas. Cinco decisiones tuvieron confianza media y cuatro, baja. El ojo entrecerrado todavía tiene un borde inferior demasiado recto. El juicio se limita a esos nueve instantes. Conservamos Iris como opción predeterminada.

## Cómo funciona

En Iris se corrige el haz completo antes de calcular los impactos. En Anillo, [stroma.nex](stroma.nex) conserva la superficie húmeda de la actuación y aplica la corrección sólo al pigmento que hay detrás de ella. Se usa la distancia mayor al centro de los dos impactos en radios de iris. La corrección es completa hasta 0.55, cae suavemente hasta 0.78 y desaparece a partir de ahí. Una intersección inválida en cualquiera de los dos rayos conserva el original. La luz principal y el relleno usan las normales y sombras de la superficie original. El borde externo del iris y los reflejos se prueban en luz lineal antes de la codificación.

La separación de superficies se inspira en [Bérard y colaboradores, 2014](https://studios.disneyresearch.com/2014/11/19/high-quality-capture-of-eyes/) y en el tratamiento de luz y refracción de [WACV 2026](https://wkhademi.github.io/realistic_and_relightable_eyes/). El modelo de NEX es una aproximación local.

La cámara, la esclerótica, la sombra y la película lagrimal se calculan una vez para el control y la variante. El control se reconstruye y se exige coincidencia exacta con los ojos de la toma. Cada píxel que va a cambiar debe seguir igual en la actuación dirigida.

## Mediciones en Apple Silicon

[Datos, huellas y medidas por personaje](measurements/anillo/results.json). Son ejecuciones individuales en la misma máquina. Tiempos de un pase de ojos de 14 s a 704 × 396 y 20 fps sobre material ya generado.

| Estudio | Antes | Compartiendo cálculos | Máximo RSS del proceso optimizado | Archivos multimedia idénticos |
|---|---:|---:|---:|---:|
| Iris, andén | 137.71 s | 92.05 s | 186.5 MiB | 287/287 |
| Anillo, andén | 138.28 s | 94.41 s | 186.0 MiB | 287/287 |
| Anillo, muelle | 142.37 s | 102.00 s | 191.2 MiB | 287/287 |

Cada estudio se compara con su propia implementación previa. Los recibos de los programas sí cambian. La prueba de máster decodifica los 280 cuadros y 672 000 muestras estéreo por película. Los 75 cuadros frontales abiertos y 30 protegidos por párpados por toma permanecen intactos.

### Regreso al mismo rostro

Se usó Vision sobre los PNG y sobre los MP4 decodificados. La columna de forma es el error de los puntos del rostro respecto de una galería fija del primer plano, con 100 unidades entre ojos. Sólo se incluyen retornos con ojos abiertos y giro absoluto de al menos 15 grados. Un valor menor implica puntos más cercanos al control. Los desplazamientos miden el movimiento del marcador de pupila respecto de la actuación a igual pose.

| Andén | Forma original / Iris / Anillo | Desplazamiento Iris / Anillo en px |
|---|---|---|
| Mara PNG | 2.1880 / 2.2486 / 2.1953 | 0.6986 / 0.5818 |
| Eli PNG | 4.0582 / 4.1449 / 4.0951 | 0.8789 / 0.7205 |
| Mara MP4 | 2.1858 / 2.1906 / 2.0930 | 0.9354 / 0.8767 |
| Eli MP4 | 4.5686 / 4.6425 / 4.5958 | 1.0501 / 0.8761 |

En las dos escenas, el error de forma de Anillo superó al de la actuación original en seis de ocho combinaciones de personaje y formato. Para valorar el ruido del MP4 se aislaron 101 cuadros con ojos abiertos que eran idénticos en PNG en cada escena. Tras codificar cambiaron 36 de esos cuadros en el andén y 35 en el muelle. El marcador se desplazó en promedio 0.255 y 0.264 px respectivamente. La compresión forma parte de la señal observada. La condición de la matriz describe la proyección antes de los recortes. La continuidad de identidad percibida y el contorno visible de la pupila siguen abiertos a evaluación.

## Reproducir

```sh
exe=bin/nex-darwin-arm64
python3 tests/lumen_stroma.py "$exe"
python3 tests/lumen_bundle.py "$exe" --film cine/set cine/actuacion ojos
python3 tests/lumen_bundle.py "$exe" --film cine/set cine/actuacion anillo --anillo --stills fotos
python3 tests/lumen_iris_motion.py "$exe" cine/set cine/actuacion anillo observaciones --capture
python3 tests/lumen_estreno_tokens.py
```

En Ubuntu ARM usa `bin/nex-linux-arm64`. La captura con Vision requiere macOS, Swift y FFmpeg. Para volver a auditar una captura existente omite `--capture`. Los registros locales deben ser de confianza. Los tiempos entre muestras de pupila se comparan sólo dentro del mismo plano y con ojos abiertos en ambos extremos. La medición del texto requiere tiktoken. El [flujo de Ubuntu](../../.github/workflows/lumen-estreno.yml) empieza con el reparto vacío y conserva ambas películas junto con la actuación de control.
