# Continuidad de rasgos al volver de un corte

La [siguiente prueba](PELICULA.md) cruza las pérdidas de forma con los mayores retrocesos de mirada y calcula cuántos clips necesita revisar un asistente.

¿Se parece el personaje del tercer plano al del primero cuando mira en la misma dirección? [rasgos.nex](rasgos.nex) mide la forma observada de los párpados, la nariz y los labios. La prueba complementa la [dirección de la mirada](EMISOR.md). Sólo se usan personajes sintéticos de NEX.

## Desde una terminal

Con Go 1.23, Python 3.11 y NumPy. En Linux x86-64 sustituye `darwin-arm64` por `linux-amd64`. Los registros viajan con la rama. Para repetir esta medición puedes trabajar sin Apple Vision, pesos, GPU ni películas.

```sh
sh build.sh
python3 tests/lumen_shape.py bin/nex-darwin-arm64
python3 tests/lumen_shape.py bin/nex-darwin-arm64 --gate
```

La primera orden de Python comprueba la aritmética y las observaciones congeladas. Incluye rechazos intencionados del intérprete y de la máquina virtual. La segunda devuelve **3** cuando el candidato pierde un cuadro que acertaba el control. Los nuevos fallos se listan incluso si recupera más cuadros de los que pierde. Añade `--details` para ver distancias y huellas.

- `within` compara con el primer plano de cada toma, 360 decisiones por formato. `cross` intercambia las referencias de las dos versiones de Nai, 120 decisiones. Cada terna sigue el orden ojos #200, córnea #202 y emisores #203.
- `new_miss` señala los cuadros que se perdieron respecto a #200. Por ejemplo, `ines` en el MP4 pierde 191. Para inspeccionarlo en la toma correspondiente usa `./muestra set 191 --cornea -o revision`. El clip corto tiene un grupo de imágenes propio. Revisa también el MP4 largo para evaluar la compresión original.
- En la [medición de terminal](measurements/shape/tokens.json) la orden y su respuesta detallada suman 10,306 tokens con o200k_base. Incluyen huellas de los archivos. La salida breve usa 125 y conserva las 15 pérdidas nuevas por formato, caso y cuadro. Sólo la lista JSON de fallos anteriores y nuevos de las dos versiones, sin huellas ni órdenes, ocuparía 297. Ninguna cifra mide tokens de inferencia visual.

## Qué se compara

La galería se fija en #200. Cada decisión compara el cuadro con cinco personajes. Las dos versiones de Nai nunca compiten entre sí. Se conserva la máscara de ojos abiertos de #200. En cada toma se selecciona entre los 72 cuadros abiertos de 0–81 el más cercano en giro horizontal programado a cada uno de los 60 abiertos de 146–210. En empate se toma el primero. El desfase máximo fue de 0.262 grados por redondeo hacia arriba.

NEX lleva los 34 puntos de Vision a una escala de 100 entre los centros de ambos párpados, quitando traslación y giro en pantalla. Calcula la distancia cuadrática media por región. La raíz del promedio de las tres medias da el error de forma. El personaje sólo acierta si su error es estrictamente inferior al de cada alternativa. NumPy verifica en paralelo cada índice y cada distancia mediante coordenadas complejas y el mismo redondeo final a float32.

| Observación | #200 | #202 | #203 |
|---|---:|---:|---:|
| PNG en la misma toma | 344/360 | 336/360 | 346/360 |
| MP4 en la misma toma | 351/360 | 344/360 | 352/360 |
| MP4 por referencia única | 95.21 % | 91.04 % | 96.11 % |
| MP4 del 176 al 210 | 202/210 | 195/210 | 202/210 |
| MP4 sin puntuar párpados | 350/360 | 343/360 | 352/360 |
| PNG cambiando la referencia de Nai | 113/120 | 109/120 | 113/120 |
| MP4 cambiando la referencia de Nai | 116/120 | 111/120 | 113/120 |

En MP4 con la referencia propia, Inés y Luz pierden un acierto neto cada una, Ciro y las dos tomas de Nai ganan uno cada una y Vera conserva los 60. Hay 28 referencias diferentes por toma. El cuadro 80 se usa 21 veces. La fila por referencia única promedia primero dentro de cada referencia y después entre referencias y tomas. La expresión cambia al inicio del regreso, por eso se publica también el tramo 176–210 sin quitar cuadros del total.

## Alcance y reproducción

Vision mueve las coordenadas observadas de nariz y labios en los 360 retornos PNG, aunque el cambio de píxeles esté restringido al ojo. Ambas regiones se alinean con los párpados incluso en el control que los excluye de la puntuación. Las dos versiones de Nai tienen materiales y codificaciones diferentes. La forma medida depende del detector, la expresión y el punto de vista. Estos resultados no certifican identidad, profundidad, realismo ni generalización a rostros nuevos.

Los archivos [PNG](measurements/shape/png.json) y [MP4](measurements/shape/mp4.json) identifican los videos, observaciones y datos F32. Cada bloque binario usa orden little endian, seis tomas en el orden de `CAST`, tres versiones, 132 cuadros y 69 valores por fila. Primero el giro en grados, después 6 + 6 puntos de párpados, 8 de nariz y 14 de labios en píxeles de 704 × 396. Para extraer de nuevo los datos con los directorios completos, Vision ya medido y el entorno de Lumen, usa `--takes OJOS CORNEA EMISOR --details`. Cada argumento es la carpeta que contiene las seis tomas. `--keep CARPETA_NUEVA` conserva las entradas y las distancias por cuadro.
