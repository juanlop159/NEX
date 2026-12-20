# El escenario de Luz

[Película con sonido](jazz.mp4) · [Control con pared de estudio](../contact/jazz.mp4) · [Repetir desde texto](../../CINE.md#reservar-la-sonrisa-para-la-última-nota)

La dirección pedía un club de jazz a medianoche. La intérprete y el piano estaban en cuadro, pero en la primera toma la madera mantenía el mismo brillo cuando cambiaban los reflejos en los ojos. Ahora se iluminan con la misma señal.

| Original a 4.90 s | Tablado a 4.90 s |
|---|---|
| ![Antes](control.png) | ![Con la luz en la sala](lit.png) |

![La sonrisa vuelve al final bajo luz de relleno](return.png)

## Una toma y dos luces

El [programa NEX](../../stage_light.nex) calcula la normal y atenuación de cada pliegue y la dirección de la fuente principal a partir del reloj del actor. El [ejecutor](../../stage_light.py) separa por luminancia y color un instrumento oscuro sobre fondo de estudio, resuelve el baño lateral de luz fija y el haz móvil en espacio lineal y conserva las sombras del suelo. La entrada proviene de la escena neuronal de la propia toma. Se conserva el mismo recorte de cámara, oclusión, peinado, giro de la cabeza, parpadeo, máscara de labios y música. No hay inferencias U-Net adicionales al cambiar la luz.

El modelo toma como antecedentes la [distribución de luz de un foco](https://pbr-book.org/4ed/Light_Sources/Point_Lights) y la [atenuación de luz en un medio](https://pbr-book.org/4ed/Volume_Scattering/Transmittance) de PBRT, cuarta edición, 2023. Son aproximaciones en pantalla. La profundidad del telón se sintetiza en NEX. La geometría completa del piano es desconocida.

## Resultados en Apple M4

- [Medición emparejada](audit.json) en 280 instantes a 20 fps. El recorte central de la cara y los dos recortes de ojos coinciden exactamente en todos los PNG durante el giro +17°, −15° y la vuelta al frente. En H.264 la compresión introduce pequeñas diferencias. Las tres tiras de madera siguen la señal con correlaciones de 0.957 a 0.990 en el video. En los 127 instantes con la luz principal apagada, cero cambios en las tres tiras PNG frente a su primer cuadro.
- [Verificación de audio](export.json) con 658 paquetes AAC conservados con sus tiempos. Se usaron 672 000 muestras por canal. [Prueba de recuperación](resume.json) con 16 fotos reutilizadas y tres intentos de mezclar configuraciones rechazados.
- [Coste de entrada](tokens.json) con o200k_base para la cámara. Pasar las rutas de proyecto y retoma y las opciones juntas cuesta 11 tokens frente a los 24 de la forma explícita. Se mide el texto de la orden, por separado de las demás interacciones y del cómputo.
- [Auditor](../../../../tests/acting_stage_movie.py) con coordenadas y límites previos para este encuadre. No es reconocimiento biométrico. El resultado es específico de esta placa de estudio y este sujeto ficticio. Siguen visibles un filo en los rizos, un borde en el hombro y contacto débil de la pata izquierda con el suelo.

[Huellas de las muestras](SHA256SUMS) · [Cómo usar Tablado](../../CINE.md#iluminar-el-escenario-con-la-misma-fuente-que-los-ojos)
