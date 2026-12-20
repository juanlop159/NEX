# Rebote en la mirada · estudio nocturno

[Video de control](antes.mp4) · [Video con rebote](rebote.mp4) · [Sólo geometría, cuadro 23](geometria.png) · [Mediciones](mediciones.json)

Observa el ojo del lado derecho de pantalla cuando Inés gira, a los 1.15 s. El efecto es pequeño. El tren debe seguir siendo la fuente más visible y el ojo en sombra debe quedar más oscuro. Ambos videos conservan el mismo sonido.

### Control

![Inés en el andén antes de ajustar el reflejo](antes.png)

### Geometría y luz de la pared

![La misma toma con el reflejo alineado y luz de rebote](rebote.png)

En el cuadro 23, el gesto movió la dirección horizontal de 6.9° a 13.5°. La pared aún usaba el primer valor y el radio del iris como escala. El cálculo en [NEX](../../bounce.nex) sigue la mirada interpretada y usa el semiancho de la apertura para desplazar el centro. Conserva el radio del iris para la forma. El desajuste del modelo anterior frente al eje principal era de 4.50 y 4.18 px en las coordenadas de la cabeza neutra. Estas distancias son del modelo geométrico.

Con la misma máscara proyectada de medición, P95 menos P5 en gris del segundo ojo fue 53.75 con la cámara previa, 54.75 al ajustar sólo geometría y 57.00 al añadir luz. La iluminación de apoyo depende de la orientación del rostro, de las fuentes y del color de la escena. El cambio se hace en la cámara sin volver a sintetizar al actor.

| Promedio de los cuadros 23 a 30 | PNG previo | PNG rebote | H.264 previo | H.264 rebote |
|---|---:|---:|---:|---:|
| P95 menos P5 | 54.22 | 58.66 | 53.25 | 57.94 |
| P80 de la magnitud del gradiente | 9.89 | 11.86 | 9.84 | 11.35 |
| Mediana del gradiente en la banda del iris | 5.46 | 7.98 | 5.66 | 7.38 |

La agrupación fija el intervalo de antemano. El tercer indicador usa sólo tonos entre 5 y 135 en la banda proyectada, excluyendo reflejos fuertes. La magnitud responde también al contraste. La variación máxima entre cuadros de la diferencia media de gris añadida al ojo fue 0.086 en PNG y 0.296 en H.264 en ese intervalo.

| Toma | Cuadros | Con cambios PNG | Cierres protegidos | Correlación mínima en H.264 |
|---|---:|---:|---:|---:|
| Inés, tren | 160 | 137 | 6 | 0.945 |
| Eli, lluvia | 160 | 135 | 6 | 0.936 |
| Luz, faro | 280 | 260 | 10 | 0.979 |
| Inés, piano | 160 | 135 | 6 | 0.962 |

En los 760 pares, cada píxel modificado antes de comprimir cayó dentro de una sola apertura ocular y se conservaron los cierres con control ≥ 0.86. Los paquetes AAC y sus tiempos coincidieron. En 1,520 ventanas oculares por formato el pico de correlación de gradientes siguió en desplazamiento cero. Los giros cubrieron −15° a +17°. Es una prueba local de estabilidad al cambiar de iluminación dentro de la misma actuación. Falta validar identidad entre generaciones independientes, perfiles amplios y reproducción continua en otros equipos. En la sonrisa de Luz la revisión por fotogramas no encontró una mejora visual clara.

## Repetir con datos propios

Usa [Cine](../../CINE.md) y la misma actuación terminada. Guarda las dos cámaras en carpetas distintas. Para la prueba con tren el argumento `--station` requiere la toma anotada de Inés. Omítelo en otras escenas. Añade `--sets` y `--beacon` al comparador si se usaron decorados adicionales y un faro.

```sh
python3 tests/acting_bounce.py "$EXE"
./plano noche toma -q -o base
./plano noche toma -l -o rebote
python3 tests/acting_bounce_movie.py "$EXE" noche toma base rebote --trace ojos.json
./accion noche final -lt toma
python3 tests/acting_action.py "$PWD/accion" final --match toma rebote
```

La comparación completa exige que la actuación incluya un cierre y un tramo con luz de apoyo en sombra. Las películas incluidas permiten inspección directa. Para regenerar los datos intermedios se necesita el rodaje. La comparación mide cada formato contra su control y comprueba los relojes, la integridad de los cuadros y el audio. Una escena nueva puede variar. Las cifras proceden de Apple silicon. La rama incluye otra prueba en Ubuntu ARM con Luz.
