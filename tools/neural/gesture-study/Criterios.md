# Criterios fijados antes de puntuar la segunda trayectoria

Misma base de #182, cámara y semilla. Comparar el control estabilizado, el gesto geométrico y el gesto con pasos adicionales de difusión. Usar Vision sobre la capa limpia. Exigir detección completa de rasgos en todos los cuadros limpios. En la meseta, media del aumento del ancho de boca de al menos 4 % y elevación media de ambas comisuras de al menos 4 % del ancho inicial. Correlación entre el movimiento vertical medio de las comisuras y la activación de NEX en el intervalo completo del gesto superior a 0.75. Comparar los conteos de detecciones en las imágenes compuestas por separado.

Verificar en los PNG que el primer y último cuadro, los instantes inactivos, los píxeles fuera del área calibrada y las zonas totalmente opacas de la rama no cambiaron. Mantener los gestos involuntarios y pérdidas de detección en el registro. Esta prueba local confirma control de movimiento, sin establecer naturalidad ni reconocimiento de identidad.

Usar la ruta geométrica por defecto si ambas variantes pasan y la difusión no ofrece una mejora visual clara. El cálculo del coste de cada variante incluye claves y decodificación específicas del gesto, así como la escritura de su AVI. Excluye construir la escena base.
