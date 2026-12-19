# Nocturno · prueba de continuidad

[Sol, 14 s](Nocturno.mp4) · [La misma calle antes y después, 8 s](Misma-calle.mp4) · [Iris, 14 s](Iris.mp4) · [Puerto en CPU, 8 s](Puerto-Linux.mp4) · [Cómo ejecutarlo](../NOCTURNE.md)

Para recorrer los videos sin conexión, abre [Visor.html](Visor.html) desde una copia local de esta carpeta. Hay cuatro películas a 20 fps, sin sonido. Cada una excluye el último cuadro repetido de comprobación. Los PNG incluyen las muestras de control en resolución original. La comparación tiene dos paneles de 512 × 512.

| Misma calle del #185 | Nuevo relieve e iluminación |
| --- | --- |
| ![Anterior](legacy/frame_000.png) | ![Actual](matched/frame_000.png) |

## Qué cambia

La [revisión del #185](https://github.com/juanlop159/NEX/pull/185#issuecomment-7862427823) señaló luz de día en la piel, brillos demasiado similares y arrastre del fondo. Se conservaron el actor generado de Sol 1721, los párpados 1431 y la calle 5581. El par de ocho segundos comparte texto, estado neuronal, reloj, gestos, viento y encuadre. Cambian tanto el relieve como la luz. El [control de día](before/frame_000.png) a pose neutra permite aislar la iluminación y la óptica.

- **Noche.** Luminancia relativa en RGB lineal aproximado con exponente 2,2. En el rectángulo de fondo el promedio bajó de 0,2272 a 0,0324. El farol conservó 0,8627. Al oscurecer todo por igual hasta la misma media, el farol queda en 0,3101. En la calle nueva, invertir la luz llevó las mejillas izquierda y derecha de 0,110 y 0,163 a 0,227 y 0,066.
- **Ojos.** En Sol el centro del reflejo cálido respecto al ojo se movió 9,66 y 14,42 px entre los cuadros 0 y 179. Se aisló por diferencia frente al control sin óptica. Diez pares de cierres completos de Sol e Iris coinciden byte por byte. La luz alcanza el máximo en 91 y el mando de radio pupilar el mínimo en 99, unos 400 ms más tarde. Ese desfase pertenece al programa. Falta medir el diámetro visible de la pupila de forma independiente.
- **Giro.** Entre los cuadros 40 y 120 la nariz pasó de −14,95 a −22,22 px respecto al eje de los ojos. El recorrido con giro fue 7,27 px frente a 1,17 px con el giro desactivado. La relación de anchos de ojo cambió de 0,83 a 0,73. El mando va de −14 a +19 grados relativos. Ningún valor angular se ha medido en la imagen. La proyección horizontal se mantuvo monótona.
- **Continuidad de la textura.** Vision local encontró un rostro en los 281 cuadros de Sol y los 281 de Iris, incluido el retorno. Para Sol se alinearon los ojos detectados y se compararon cuatro parches de mejilla con el primer cuadro. Mediana de correlaciones locales tras retirar iluminación suave y buscar desplazamientos de hasta 8 px. En cinco instantes distintos del inicial dio 0,61–0,83. El mismo procedimiento con Cedar dio 0,22–0,27. Una persona de contraste y un anclaje conocido son insuficientes para probar identidad en general.
- **Otro prompt.** [Con anclaje](midnight/scene.png) y [sin él](midnight-free/scene.png) usan la misma indicación de medianoche, semilla y ruido. Solo cambia la restricción de 1980 celdas interiores y su transición. Sin ella se pierde el primer plano. Se emplearon 20 pasos por toma en Metal, 50,84 y 48,19 s. Esta comparación está separada de la anterior.

## Costes medidos

| Toma | Ejecutor | Muestras con retorno | Segundos de proceso | Pico RSS en MiB |
| --- | --- | ---: | ---: | ---: |
| Sol, calle nueva | M4 Metal | 281 | 130,81 | 462,1 |
| Iris | M4 Metal | 281 | 119,83 | 326,0 |
| Sol, calle del #185 | M4 Metal | 161 | 74,42 | 313,0 |
| Sol, puerto | Docker local Linux ARM64, CPU | 161 | 447,22 | 863,0 |

Los tiempos incluyen decodificación y AVI a partir de estados guardados. Hubo otros procesos en paralelo. RSS mide el proceso y excluye parte de la memoria gráfica. En las dos difusiones de calle MLX indicó un pico de unos 3,38 GiB. El plan en frío pide 58 pasos de difusión. El plan con caché pide cero y reprodujo cinco muestras exactas, además de otras nueve por acceso directo. Se generaron las escenas desde texto y ruido y se reusaron los estados del actor. El puerto de CPU reutiliza la escena de Linux y el actor de Metal. En nueve pares del video del puerto, el error RGB medio CPU frente a Metal fue 0,0952 sobre 255, máximo 12. Los otros nueve pares, con un reloj de 14 s, dieron 0,0945 y máximo 10. Es una comparación de las dos cadenas de ejecución locales. Ubuntu externo y la ejecución en frío del nuevo comando siguen sin validar.

## Fallos visibles y alcance

El pelo pierde detalle en sombra. En la misma calle una región de cabello pasa de 0,0456 a 0,0036. La fracción del plano por debajo de 0,002 sube de 2,9 % a 12,2 %. En el control de día, entre 0 y 120 se observan cambios RGB medios de 0,009 sobre 255 a la izquierda lejana y 29,51 entre las columnas 77 y 99 junto al borde, filas 142 a 262. Esta medida mezcla desplazamiento y oclusión. Queda pendiente separar fondo de cabello. Persisten una línea clara bajo el iris, brillos pequeños bastante redondos y estiramiento en los primeros planos extremos. El relieve usa una sola vista y no reconstruye un perfil completo.

Se conservan [el centro gris del primer farol](rejected/pilot/frame_000.png), [la revisión intermedia](rejected/pilot2/frame_000.png) y [el ojo estirado](rejected/lens2/frame_042.png) con sus recibos. También falló una primera lectura de Iris porque guardaba keys.json. Se corrigió la lectura y se mantuvo la comprobación de procedencia. Una extracción anticipada de observaciones se descartó al detectar un registro incompleto. El paquete final exige todas las filas y la verificación de los cuatro videos.

[Mediciones](measurements.json) · [CPU frente a Metal](cpu.json) · [Criterios iniciales](Criterios.md) · [Huellas](SHA256SUMS). Los pesos se mantienen fuera del repositorio. La evaluación visual independiente de esta versión sigue abierta.
