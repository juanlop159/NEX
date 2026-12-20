# El gesto durante el giro · Acabado

| Luz vuelve del faro | Eli mira hacia el tren | Inés en el metro |
|---|---|---|
| ![Luz al girar](giro.png) | ![Eli](eli.png) | ![Inés](ines.png) |
| [14 s](luz.mp4) · [Control](control.mp4) | [8 s](eli.mp4) · [Control](../ambient/eli.mp4) | [8 s](ines.mp4) · [Control](../ambient/ines.mp4) |

Las tres películas se rodaron con NEX a 896 × 504, 20 fps y AAC a 48 kHz. Las placas proceden de SD 1.5. La representación es un retrato con relieve aproximado, animado por señales de NEX, con decodificación neuronal y composición en el ejecutor de Python. Los datos proceden de Apple silicon. Las [instrucciones de uso](../../CINE.md) explican cómo planificar y repetir una toma.

## Dos luces sobre una sonrisa

| Ambiente, misma actuación | Con acabado |
|---|---|
| ![Antes](antes.png) | ![Después](despues.png) |

En el club, el azul de un lado de la cara dividía la sonrisa de Luz. [El programa NEX](../../finish.nex) interpola los dos bordes de la apertura y las comisuras en cada instante. [El ejecutor](../../finish.py) calcula la proyección inversa, filtra la zona clara y atenúa su cromaticidad en luz lineal. El contacto de los labios desactiva el ajuste. Las hebras con contaminación del estudio se comparan con el pelo interior y el escenario antes de atenuar los últimos dos píxeles del borde efectivo.

La diferencia media de azul menos rojo entre dos ventanas de 10 × 10 píxeles pasó de 65.48 a 45.84 en el PNG 279. El máximo en los últimos 20 fotogramas de la película corregida fue de 46.35. La meta previa era 52. El gradiente de luminancia del esmalte conservó de 1.0028 a 1.0116 veces la norma del control. La prueba rechaza un control sin tratar, una desaturación completa, un desenfoque y un píxel alterado en el labio. El matiz dividido sigue siendo visible. El color y la ventana se evalúan para este encuadre concreto.

La comparación de ojos busca el desplazamiento del máximo de correlación del gradiente en ±2 píxeles. La coincidencia se mantuvo a 0 px en los 1,200 recortes de PNG y otros tantos de H.264, incluyendo parpadeos. Comprueba el registro de párpados y del área ocular. No certifica la identidad biométrica ni la naturalidad del movimiento. La silueta de algunas mechas de Inés sigue demasiado quieta.

## Recuperar la prueba de Ubuntu

La [ejecución anterior](https://github.com/juanlop159/NEX/actions/runs/50669673045) produjo las dos actuaciones cuadradas de Luz y el encuadre ancho. La comparación falló en el PNG 153 por un cambio fuera de la boca. El archivo de evidencia conservó las películas, pero faltó ese PNG específico.

Una edición localizada antes del decodificador todavía puede afectar a píxeles adyacentes durante el cálculo de la iluminación. Ahora se calcula el estado original y el modificado hasta el último filtro espacial. Se mezcla la luz en la zona móvil de los labios antes de aplicar reflejos y lluvia. Los instantes con sonrisa completa conservan el recorrido original. El coste adicional es una segunda evaluación de la cola del decodificador y la luz cuando la clave está activa y la sonrisa incompleta. El montaje posterior no requiere difusión.

- En la repetición con Metal, [la comparación original](../../../../tests/acting_contact_movie.py) obtuvo cero píxeles fuera de la región en 280 PNG. Los cuadros 238 a 252 quedaron idénticos. La toma original sin Matiz coincidió byte a byte con el control anterior.
- [La prueba adicional](../../../../tests/acting_contact_bound.py) comprueba una perturbación de toda la imagen con diez combinaciones de ángulo, escala y rotación. El flujo conserva los dos PNG 153 y anota coordenadas si hay otra fuga.
- Las mediciones de [Luz](luz.json), [Eli](eli.json) e [Inés](ines.json) se obtienen con [la prueba de películas](../../../../tests/acting_finish_movie.py). Incluyen las huellas de los MP4, la pista AAC, los cuadros con cambios y el resultado tras comprimir. En `changed` y `active` el orden es pelo, esmalte. En `teeth` el orden es control PNG, acabado PNG, control H.264, acabado H.264.
- El [flujo de Ubuntu ARM](../../../../.github/workflows/lumen-panorama.yml) debe pasar en esta revisión para aceptar la recuperación remota. Los resultados de Mac se presentan por separado.

## Orden breve para una IA

Con una noche de Eli en `n`, su toma en `t` y el lote terminado en `v`, los dos comandos siguientes describen la misma operación. Usa uno solo si la carpeta de salida ya va a existir.

```sh
./plano n t --acabado --senal --desde v/1 v/2 -o h
./plano n t -qsv v -o h
```

Son 21 y 12 tokens de entrada con `o200k_base` y tiktoken 0.12.0. El conteo excluye respuesta, historial, llamadas y cómputo. [Medición](tokens.json) · [Integridad de los archivos](SHA256SUMS).

## Ensayo geométrico separado · La mecha fija

En los fotogramas 28 y 76 de Inés el contorno externo del cabello se queda atrás al cambiar de perfil. [El experimento en NEX](mechon.nex) mueve una punta mediante un resorte amortiguado que recibe el ángulo de la cabeza a 20 Hz y se integra a 120 Hz. [La verificación](geometry.py) lo ensaya sobre las proyecciones reales de las tres tomas. Se puede repetir desde la raíz del repositorio pasando las carpetas de noche y toma de cada actuación, en este orden.

```sh
python3 tools/acting/study/finish/geometry.py bin/nex-darwin-arm64 noche-ines toma-ines noche-luz toma-luz noche-eli toma-eli
```

El desplazamiento mediano entre ambos instantes en la zona anotada de Inés pasa de 0 a 5.50 px hacia la izquierda. Sobre 600 proyecciones, el ajuste conserva un margen mínimo de 0.4516 frente al límite de 0.12 y la mejor correlación retrasa la punta un cuadro. [Valores del ensayo](geometry.json). Esta simulación aún no interviene en las películas. Falta separar pelo y fondo en cada caso y verificar la imagen compuesta antes de permitir ese movimiento en la cámara.
