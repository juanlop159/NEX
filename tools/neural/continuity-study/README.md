# Entre escenas · NEX

[Película de Sol, 24 s](Sol.mp4) · [Ojos](Ojos.mp4) · [Cabello](Cabello.mp4) · [Cedar, 8 s](Cedar.mp4) · [Guía de ejecución](../CONTINUITY.md)

![Sol en el jardín, el puerto y la calle](serie.png)

Elige primero el video de ojos. A la izquierda aparece la decodificación original y a la derecha la intervención óptica. Observa el ojo izquierdo de Sol, los reflejos en Iris y el ceño de Cedar. En el video de pelo compara el lado izquierdo en reposo con el derecho bajo una brisa. Para ver las cuatro pruebas y los pares de cada escenario, abre [Visor.html](Visor.html) desde la carpeta descargada. GitHub muestra el código del visor.

## Qué cambia entre escenarios

| Personaje | Generación libre | Con continuidad | Error libre | Error con continuidad |
|---|---|---|---:|---:|
| [Sol](close1721/subject.png) | [Puerto](port-free/scene.png) | [Puerto](port/scene.png) | 18.33 % | 1.16 % |
| [Sol](close1721/subject.png) | [Faroles](night-free/scene.png) | [Faroles](night/scene.png) | 22.01 % | 1.03 % |
| [Cedar](cedar/subject.png) | [Biblioteca](stacks-free/scene.png) | [Biblioteca](books/scene.png) | 8.94 % | 2.20 % |

Cada par comparte prompt, semilla, ruido inicial, pesos y 20 pasos. La variante libre deja al modelo decidir el encuadre y el personaje. En la otra se mantiene el interior del retrato generado durante cada paso de difusión. El entorno se vuelve a generar. En el puerto se traslada a Sol 32 px a la izquierda. En la biblioteca Cedar se desplaza 16 px a la derecha.

El error corresponde a la distancia media entre los puntos de nariz y boca tras alinear los centros de los ojos, normalizada por la separación ocular. Son medidas en las imágenes de escena, antes de la corrección óptica. Expresan diferencias de forma, pose y escala del detector. La correlación de una región de piel en la biblioteca libre alcanzó 0.946 aun con una persona distinta. Es un ejemplo de por qué una correlación alta por sí sola no demuestra identidad.

En cada toma se guardaron 161 cuadros a 20 fps, incluido el retorno neutro. El montaje usa los primeros 160 de cada una. Vision detectó los rasgos en los 644 cuadros de Sol y Cedar. Las 27 muestras calculadas fuera de orden de reproducción coincidieron en sus hashes con los cuadros correspondientes de Sol. La mediana de correlación local de la zona nasal con el inicio de cada toma fue 0.926 en el jardín, 0.933 en el puerto, 0.920 en la calle y 0.996 en la biblioteca. El mínimo fue 0.672 en la calle. El seguimiento automático depende del gesto, de los puntos observados y de la pose.

## Ojos y cabello

![Tres pares de acercamientos](ojos.png)

El iris se mueve con la mirada. La capa óptica ajusta la pupila y el borde del iris, y calcula un reflejo con la dirección de la fuente y un modelo simplificado de la córnea. Se midió la parte brillante que añade esa capa frente al mismo cuadro sin ella. Al cambiar la luz de lado, el centro de ese brillo cambió de lado en las 18 observaciones. Al cerrar los ojos, los seis pares que se ensayaron fueron idénticos con la capa encendida o apagada.

| Desplazamiento de izquierda a derecha | Textura ocular por lado | Reflejo añadido por lado | Variación del párpado inferior |
|---|---:|---:|---:|
| Sol | 8.43 / 11.60 px | 3.28 / 4.57 px | 0.28 / 0.27 px |
| Iris | 19.66 / 20.69 px | 7.61 / 8.08 px | 0.50 / 0.58 px |
| Cedar | 8.79 / 10.20 px | 3.09 / 3.46 px | 0.20 / 0.22 px |

Los lados siguen la pantalla. El control usa cámara fija y los cuadros 0, 16 y 42. La textura se rastrea antes de la capa óptica. El borde inferior se mide respecto a la línea entre las comisuras del ojo. Los cambios menores a un píxel son sensibles al detector.

La brisa mueve los rasgos neuronales antes del bloque final del decodificador. Se compararon 65 pares del mismo gesto. El desplazamiento horizontal máximo fue 0.04 px en la raíz, 4.07 en el tramo medio y 8.26 en la punta. La mejor correlación entre tramo medio y punta ocurrió con un cuadro de retraso, 62.5 ms, apenas por encima de la correlación sin retraso. En el parche de la mejilla la diferencia máxima de luminancia fue de 1 sobre 255 y en el fondo lejano fue de 0. El resultado describe un mechón de este encuadre.

## Cómputo y límites

En Apple M4 con Metal, generar a Sol tardó 23.09 s, preparar la pose cerrada 23.28 s y generar los dos entornos nuevos 24.83 y 26.35 s. Las tres actuaciones con los recursos ya preparados tardaron 20.40, 23.99 y 23.90 s. El máximo registrado por MLX en la difusión fue 3 632 929 514 bytes. El máximo de memoria residente del proceso al animar a Sol fue 464 764 928 bytes. Se midieron por etapas. Se excluyen selección de semillas, intentos fallidos, observación y montaje.

En Docker local, Linux ARM64 con tres hilos y sin red, se reutilizaron el actor de Metal y su pose cerrada. La [escena del puerto en CPU](linux/port/scene.png) tardó 553.14 s y las nueve muestras de animación 34.57 s. El contenedor alcanzó 2 621 440 000 bytes, su límite de memoria, sin terminación por falta de memoria. El [registro](linux/run.log) y la [comparación](linux/comparison.json) muestran una diferencia absoluta media de 0.117 sobre 255 en las nueve muestras, con diferencias puntuales de hasta 20 niveles. La ejecución externa en Ubuntu x86-64 sigue pendiente de verificación.

Se necesitan una silueta y una calibración propias por personaje. La difusión conserva parte del mismo retrato y limita los cambios de iluminación y ángulo. La toma de los faroles aún parece diurna. El pelo puede arrastrar parte del fondo, los brillos tienen una forma demasiado uniforme, persiste el ceño de Cedar y se nota el límite del hombro. Faltan perfiles completos, cambios amplios de cámara y evaluación visual independiente. Es una combinación de difusión de imágenes, actuación dirigida, movimiento de rasgos neuronales y óptica calculada. La prueba no acredita un modelo general de video ni paridad comercial.

### Fallos conservados

- Los primeros encuadres [806](rejected/sol806/subject.png), [1721](rejected/sol1721/subject.png), [371](rejected/sol371/subject.png) y [990](rejected/sol990/subject.png) fallaron el mínimo ocular. Tras pedir un primer plano, [806](rejected/close806/subject.png) volvió a fallar y se aceptó 1721. La semilla por sí sola no identifica la toma.
- El [primer cierre](rejected/sol-sleep/closed.png) perdió las pestañas. [La segunda pose](sol-lids/closed.png) conserva más detalle, con asimetría residual.
- La [primera biblioteca](rejected/stacks/scene.png) deformó el cuello. En la [segunda](rejected/library/scene.png) dos puntos de la pose cerrada quedaron fuera de la zona protegida. Se ajustaron el contorno y el desplazamiento manteniendo la misma indicación y semilla.
- Una ráfaga inicial comprimió los mechones en exceso. Se distribuyó el movimiento entre guías próximas y se redujo el recorrido sin alterar el umbral que rechazó la primera prueba.

[Criterios](Criterios.md) · [Mediciones](assessment.json) · [Plan](movie/plan.json) · [Integridad](SHA256SUMS)
