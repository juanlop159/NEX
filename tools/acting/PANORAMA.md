# Reencuadrar un retrato nocturno en 16:9

Beta para tomas terminadas de una sola persona. Pide a tu agente que lea [Rueda](RUEDA.md) y este ejemplo. El encuadre ancho usa el fondo y el retrato que ya generaste. Puedes decidir si se entiende dónde está el personaje antes de pagar otra generación.

> En NEX, abre el plano de Luz para que se vea el piano durante el giro sin cambiar sus ojos ni la música. Enséñame fotos de los extremos y del parpadeo. Si el piano queda a la vista, exporta con la misma cámara.

![Luz en el piano, cuadro 23](measurements/panorama/jazz-wide.png)

[Original cuadrado](measurements/panorama/jazz-source.png) · [Variante de pelo](measurements/panorama/jazz-top.png) · [Medidas completas](measurements/panorama/results.json)

Para elegir los giros y el parpadeo automáticamente y corregir residuos entre los rizos, prueba [Fibra](FIBER.md).

## Ejecutar desde la raíz

Usa el binario compilado con `sh build.sh --scene`, las dependencias de [Rueda](RUEDA.md), FFmpeg y ffprobe. Para generar la actuación inicial necesitas los [pesos compatibles](../neural/README.md) y aceptar sus licencias. Con una actuación existente empieza en `./plano`. En Linux ARM cambia `--metal` por `--cpu`. La receta requiere la misma versión del motor y el mismo entorno que produjo la toma.

```sh
linea='der17 alerta izq15 duda frente sonrie cuerdas'
lugar='small jazz club stage, grand piano, amber lamps, midnight'
./rueda Luz "$linea" --seed 5957 --place "$lugar" --cine --contorno --metal 58 -o rodaje
./plano rodaje
./plano rodaje --foto 0,23,54,55,76,81,130,159 --cache lista -o fotos
./plano rodaje --cache lista -o ancho
```

La primera orden de cámara imprime un plan JSON. Con `--foto` eliges hasta 16 cuadros distintos desde cero. Con la misma caché, el render completo comprueba y reutiliza los cuadros. Si interrumpes el proceso, repite la orden con la misma caché y un destino libre. Cada destino y cada caché deben quedar fuera de los originales y separados entre sí. Abre `ancho/film.mp4` y revisa `ancho/result.json`. Conserva la toma original, sus capas, audio, mapas y metadatos. Un MP4 suelto es insuficiente.

- `./plano rodaje` equivale a `./plano rodaje/noche rodaje/toma`. También acepta una noche y su toma preparada por separado, como en [Contorno](CONTORNO.md).
- `./plano rodaje --foco 256,256,90 -o detalle` da prioridad a un círculo sobre el fondo original de 512 × 512. Las coordenadas parten de la esquina superior izquierda. El radio admite de 24 a 360 píxeles. Comprueba la posición del objeto en `rodaje/noche/assets/scene/scene.png`.
- `./plano rodaje --pelo -o borde` atenúa zonas claras y lisas conectadas al borde superior en las primeras 56 filas. Es opcional. Puede afectar cabello claro o accesorios. Compara los PNG y usa otra caché cuando cambies cualquier ajuste.

## Qué hace la cámara

[panorama.nex](panorama.nex) elige una cámara fija para los extremos del giro y la inercia. Combina ocupación, posición de los ojos, detalle del fondo, una luz localizada y la región solicitada. El coste inicial de generar a Luz es de 58 pasos U-Net. Las fotos, el reencuadre y la exportación posterior usan cero pasos adicionales. El [compositor](panorama.py) trabaja en luz lineal, mantiene la escala de la persona y extiende el borde de la placa cuando falta fondo. Puede repetir texturas. La lluvia adicional sigue el reloj de NEX. Los PNG tienen 896 × 504 píxeles. Los videos duran 8 o 14 segundos a 20 fps.

`camera.contrast` sirve para buscar. Para evaluar, consulta `frames[].visibility`. Mide la fracción de contraste de la placa que sigue visible a través de la máscara sobre una rejilla de 64 × 64. Si el primer encuadre automático pierde contraste en la envolvente del giro, la cámara prueba una segunda opción y guarda el resultado en `request.correction`. La señal no distingue un instrumento de una lámpara. Una indicación manual de foco tiene prioridad.

| Toma | Mínimo visible original | Mínimo visible ancho | Fotos del mismo instante |
|---|---:|---:|---|
| Jazz | 7.86 % | 98.00 % | [Origen](measurements/panorama/jazz-source.png) · [Ancho](measurements/panorama/jazz-wide.png) |
| Costa | 51.20 % | 92.09 % | [Origen](measurements/panorama/costa-source.png) · [Ancho](measurements/panorama/costa-wide.png) · [Pelo](measurements/panorama/costa-top.png) |
| Cine | 38.03 % | 93.28 % | [Origen](measurements/panorama/nai-source.png) · [Ancho](measurements/panorama/nai-wide.png) · [Pelo](measurements/panorama/nai-top.png) |
| Metro | 18.75 % | 93.10 % | 280 cuadros |
| Faro | 29.03 % | 83.92 % | 160 cuadros |
| Librería | 53.30 % | 98.85 % | Segunda opción automática |

Mediciones de los PNG estándar en Apple silicon con entradas generadas en [la revisión de Contorno](https://github.com/juanlop159/NEX/commit/851d1f58117fca10bd681e9048b1c21db5a03309). Ocho exportaciones estándar, incluidas dos de control, conservaron 212 535 742 píxeles del núcleo opaco comprobados en 1 520 cuadros. En cinco variantes de borde se comprobaron otros 1 040 cuadros y el cambio máximo fue de 1 405 píxeles en un cuadro. Cada exportación conserva paquetes y tiempos AAC. H.264 sí introduce pérdida de color. Se midió un error absoluto medio máximo por cuadro inferior a 1.26 niveles RGB sobre 255. Con ocho fotos en caché, las exportaciones estándar tardaron de 15.96 a 35.27 segundos. Los tiempos dependen del equipo y la carga.

La prueba ciega del primer intento permitió reconocer el piano. Quedaron dudas sobre el club, la forma de las orejas, el pelo y la naturalidad de los reflejos. En una segunda revisión de cinco pares de planos anchos, la nueva versión con `--pelo` ganó cuatro y empató en jazz. Un evaluador por ronda, cuatro cuadros por toma. El ensayo mide la combinación de cambios. Faltan evaluación continua del movimiento, perfiles amplios e identidades nuevas. Se preserva una actuación previa con giros limitados entre −20° y +18°. El sistema no recupera partes de la cara que nunca se generaron.

## Verificar

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_panorama.py "$exe"
python3 tests/acting_panorama.py "$exe" --match rodaje/noche rodaje/toma fotos ancho
python3 tests/acting_wide_identity.py "$exe" rodaje/noche rodaje/toma ancho
python3 tests/acting_wide_export.py --source rodaje/toma/film.mp4 --film ancho
python3 tests/acting_wide_border.py "$exe" rodaje/noche rodaje/toma ancho borde
```

El último control requiere la variante opcional y falla si no hay ningún cambio. Los controles de identidad comparan los PNG en coordenadas del actor antes de comprimir. El [flujo de Ubuntu ARM](../../.github/workflows/lumen-panorama.yml) genera sus propios materiales y comprueba el modo estándar. Revisa su resultado para cada commit.

En la prueba de comandos con `o200k_base`, pedir el plan en una ruta redujo la entrada de 11 a 5 tokens. Pedir cuatro fotos pasó de 24 a 18, con PNG idénticos. En la librería, dejar que la cámara corrigiera sola el encuadre pasó de 16 a 7 tokens y dio el mismo MP4 que indicar el círculo completo. El recuento abarca sólo las órdenes de esos ejemplos. Quedan fuera la conversación, las salidas de herramientas y el coste del modelo.
