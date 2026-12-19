# Una sonrisa, cuadro a cuadro

[Guía de ejecución](../PERFORM.md) · [Criterios fijados](Criterios.md) · [Recibos H.264](encoded.json) · [Datos de las comisuras](corners.json)

| Iris · semilla 211 · cuadro 106 | Sienna · semilla 381 · cuadro 16 |
| --- | --- |
| ![Iris base](iris-base.png) | ![Sienna base](sienna-base.png) |
| ![Iris con gesto](iris-geo.png) | ![Sienna con gesto](sienna-geo.png) |
| [Base](iris-base.mp4) · [Gesto](iris-geo.mp4) · [Con difusión](iris-neural.mp4) | [Base](sienna-base.mp4) · [Gesto](sienna-geo.mp4) · [Con difusión](sienna-neural.mp4) |

Las tomas de 129 y 97 cuadros a 16 fps parten de los mismos retratos
[desde texto y ruido](../parallax-study/README.md), con la misma cámara,
ramas y semillas. Usamos la [estabilización](../STEADY.md) y, en Iris,
los parpadeos ya generados. La comparación conserva el mismo encargo
de sonrisa en las dos rutas. Solo la ruta refinada lleva el texto del
gesto al modelo de difusión. El método rápido mueve los rasgos en el
espacio latente según la trayectoria de NEX. Ambos vuelven a ejecutar
el decodificador neuronal en los cuadros activos.

| M4 · gesto sobre la base existente | Pasos U-Net adicionales | Tiempo | Aumento del ancho de boca | Correlación del movimiento |
| --- | ---: | ---: | ---: | ---: |
| [Iris al final](iris-geo-review.json) | 0 | 22.14 s | 14.13 % | 0.988 |
| [Iris refinada](iris-neural-review.json) | 66 | 112.18 s | 14.28 % | 0.982 |
| [Sienna al inicio](sienna-geo-review.json) | 0 | 17.94 s | 12.17 % | 0.937 |
| [Sienna refinada](sienna-neural-review.json) | 48 | 74.57 s | 12.89 % | 0.935 |
| [Iris leve al inicio](leve.mp4) | 0 | 18.36 s | 9.99 % | 0.967 |

Son ejecuciones individuales. El tiempo suma claves adicionales cuando
corresponden, decodificación, composición y escritura del AVI. Excluye
crear la base, pausas entre procesos, medición y MP4. El pico de MLX para
las claves fue 3 632 929 514 bytes. Se interrumpió Iris tras cinco claves.
Los [cinco archivos](prefix.sha256) reaparecen intactos en el [recibo de la
reanudación](iris-keys.json). No se cambió la semilla para elegir el resultado.

El detector Vision midió la posición de ambas comisuras en la capa limpia
de cada toma. Comparamos el ancho medio durante la meseta con el ancho
del control en esos mismos cuadros. La correlación compara la elevación
relativa con la activación prevista durante todo el gesto. En el MP4
rápido el aumento fue 13.77 % y 11.83 % respectivamente. Iris conserva
127 de 129 detecciones en los PNG compuestos. En H.264 pasa de 125 a
126 de 129. Las flores cubren el rostro en los cuadros 59 a 61. Sienna
conserva 97 de 97. Las mediciones excluyen los cuadros sin observaciones
emparejadas. Los tiempos de control y los fallos permanecen registrados.

En los PNG quedaron idénticos 84 cuadros de Iris y 64 de Sienna fuera del
gesto. En cuadros activos la auditoría verificó 11 209 982 píxeles
protegidos entre ambas tomas rápidas. La diferencia media por canal entre
rutas en la unión de píxeles modificados fue 0.18 y 0.30 sobre 255.
El percentil 95 fue un nivel en ambas. Mantenemos el refinado opcional.
Estas cifras miden movimiento y costo. No acreditan anatomía correcta,
identidad entre escenas o una preferencia humana.

## Prueba en Linux

Con el [código b2b4c54](full-commit.txt), el encargo en inglés
`Iris smiles slightly at the end` con `--short` generó [la base](full-base.mp4)
y [el resultado](full.mp4) en Docker ARM64 sin red en el M4. El
[registro](full.log) abarca 288 segundos del comando de generación,
con 44 pasos U-Net y un pico del contenedor de 2 955 100 160 bytes
sobre 3000 MiB. Las seis claves, los 17 PNG compuestos y el AVI base
coincidieron byte por byte con el control anterior de Linux. El gesto
aumentó el ancho en [7.32 % en la capa limpia](full-review.json).
Cada MP4 perdió una observación en el cuadro 8. La
[otra prueba de CPU](linux.mp4) reutilizó claves anteriores y añadió nueve
pasos de difusión al inicio. Se ejecutaron controles del lenguaje en
ARM64 y en amd64 por emulación. PyTorch corrió en ARM64. Ubuntu en una
máquina independiente necesita su propio recibo.

## Límites y reproducción

- [Primer resultado con pliegue](rejected/iris-v1.png) y [sus métricas](rejected/iris-v1.json). Pasó el criterio numérico. La inspección visual motivó suavizar el centro.
- [Iris con color alterado](rejected/iris-7.png) y [Sienna con poco cambio](rejected/sienna-4.png) salieron de ensayos previos con difusión en máscara. El [registro](rejected/cast.log) conserva las seis pruebas.
- Los ojos conservan la expresión de la base. Puede notarse rigidez, sobre todo en el ceño de Iris. Hay solo dos sujetos calibrados y una clase de gesto.
- [Conteos o200k_base](tokens.json) de cuatro instrucciones de 6 a 9 tokens frente a 401 a 406 en el JSON compacto de la toma y el gesto. Excluyen los argumentos compartidos y el contexto previo. No miden costos de API ni cómputo de difusión.
- El [verificador](../../../tests/neural_expression_evidence.py) valida los hashes, recompone las trayectorias y vuelve a calcular las métricas con las observaciones guardadas. Los PNG completos y los latentes crudos quedan en el entorno del ensayo. El repositorio conserva fotogramas seleccionados, videos, coordenadas y recibos sin modelos.
