# Ambiente · De dónde viene la luz

| Luz en el club | Eli bajo la lluvia | Inés en el metro |
|---|---|---|
| ![Luz](luz.png) | ![Eli](eli.png) | ![Inés](ines.png) |
| [Película, 14 s](luz.mp4) · [Control](../journey/viaje.mp4) | [Película, 8 s](eli.mp4) · [Control](../journey/lluvia.mp4) | [Película, 8 s](ines.mp4) · [Control](../gesture/ines.mp4) |

El mismo retrato se veía iluminado de una forma casi idéntica en tres lugares distintos. Este ensayo conserva la actuación completa en cada par y utiliza la luz lateral del escenario en cada instante. La cámara entrega 896 × 504 a 20 fps, y la mezcla AAC a 48 kHz.

## Qué calcula el programa

1. La cámara divide la parte libre del encuadre en 16 regiones. La señal del tren, las lámparas, los reflejos del faro y las luces del escenario se muestrean antes de añadir la lluvia. Se calcula una sola vez cada distribución distinta.
2. [ambient.nex](../../ambient.nex) integra los tres primeros órdenes de la serie del coseno recortado. El resultado es un polinomio cuadrático por canal evaluable sobre la normal que gira con la cabeza. La aproximación es deliberadamente de baja frecuencia. La prueba separa el error aritmético del error por truncamiento. [Fundamento de iluminación difusa](https://graphics.stanford.edu/papers/envmap/).
3. [ambient.py](../../ambient.py) proyecta el campo con las coordenadas de la actuación. Refleja una parte del escenario en la superficie curva del ojo y recorta ese reflejo con el párpado. La lluvia y la luz que se ve a través del contorno quedan fuera de la corrección. El abrigo recibe una corrección de borde sólo si su fuente muestra un fondo de estudio claro junto a tela oscura.
4. Los reflejos de estudio en el lado opuesto a la luz responden a la energía del lugar. Esta parte evita que el hombro de Luz parezca una lámpara al entrar al club. El cálculo preserva el detalle local de la trama y excluye los dos ojos.

Se presupone una pared lateral de rebote. La cámara ve un fragmento del entorno y el retrato lleva luz incorporada. El resultado es una composición aproximada a partir de actores sintéticos ya generados. Sigue siendo difícil aislar rizos sobre fondos contrastados o reconstruir el material de una costura blanca auténtica. La iluminación adicional no requiere inferencia neuronal.

## Repetir y medir

Sigue el [manual](../../CINE.md#ambiente--luz-en-un-rostro-que-gira) con un proyecto preparado. Para comparar guarda una primera película sin `-a` y usa un destino y una caché independientes para la segunda. Con un checkout de esta revisión y sus dependencias, prueba ambas desde la raíz del repositorio.

```sh
python3 tests/acting_ambient.py bin/nex-darwin-arm64
python3 tests/acting_ambient_movie.py bin/nex-darwin-arm64 ../e/rodaje/noche ../r/toma ../control ../luz-eli
```

- [Dos motores NEX, integral y controles](sistema.json) · [Prueba de reanudación y seis rechazos](correcta.json) · [Conteo de comandos](tokens.json).
- [Luz](test-luz.json) · [Eli](test-eli.json) · [Inés](test-ines.json). Se comparan los gradientes en las dos regiones oculares y la boca de cada cuadro con desplazamientos de ±2 píxeles. La búsqueda se repite tras decodificar H.264. El test verifica que un ejemplo con un ojo desplazado un píxel rompe la coincidencia. Cada par conserva el audio, el mapa de movimiento y las marcas de tiempo.
- [Luz sobre la oreja y el hombro](prueba-brillo.json) · [Reflejo en las aperturas de 27 muestras](test-iris.json). Los dos primeros montajes se revisaron antes de corregir la luz residual del estudio. En Luz se mide el hombro en dos entornos y se comprueba la trama. En Eli se sigue el máximo del brillo junto a la oreja. Los cambios de color se miden respecto de cada control. El ajuste RGB global cuantizado es un control negativo, no una evaluación artística.
- [Huellas de la evidencia](SHA256SUMS). Los resultados se obtuvieron en Apple silicon. Una imagen diferente en otro equipo puede invalidar la geometría de un ensayo concreto. El renderizador no presupone que las regiones de prueba sean universales.
