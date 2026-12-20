# Un giro entre dos lugares · Enlace

[Inés, 12.4 s](ines/film.mp4) · [Eli, 12.4 s](eli.mp4) · [Luz, 13.1 s](luz.mp4) · [Mezcla de Inés](ines/mix.wav) · [Recibo](ines/result.json)

Una persona gira y el movimiento continúa en otro espacio. Cada pareja usa el mismo retrato sintético, dos lugares con placas neuronales distintas y dos actuaciones completas que tienen diferentes duraciones, gestos y partituras. La imagen cambia de una toma a otra sin interpolar caras.

| Último cuadro de la estación | Primero en el carrusel |
|---|---|
| ![Inés, cuadro 97](ines/97.png) | ![Inés, cuadro 98](ines/98.png) |

## Probar desde el repositorio

Con NEX compilado con `sh build.sh --scene` y las dependencias de [Cine](../../CINE.md), verifica la entrega sin modelos. La huella externa corresponde a la copia incluida. Sirve para detectar diferencias respecto al ejemplo.

```sh
./enlace --check tools/acting/study/splice/ines --sha da4ca6b076b3b2eb77fac374321344ae16c23307a64fe6298ca71b98619b363c
```

Debe devolver `{"cut":98,"enter":130,"frames":248,"unet":0}`. El cuadro 98 de salida corresponde al 130 de la segunda actuación. Los índices empiezan en cero. El receptor repite la selección del corte, coteja los ocho PNG con sus tiempos, comprueba la mezcla frente al AAC y revisa el inventario y los relojes. La comparación completa de H.264 con los PNG ocurre durante la exportación. El recibo no certifica por sí mismo identidad ni procedencia.

## Crear una secuencia nueva

Por ejemplo, pide «Conserva a Inés mientras gira y pasa de la estación al carrusel. Quiero que el sonido cambie un poco antes que el lugar. Enséñame los cuadros alrededor del corte antes de exportar». Usa un rodaje terminado con contorno y dos noches compatibles. El comando de montaje no genera el retrato ni los escenarios.

```sh
./enlace noche-a toma-a noche-b toma-b
./enlace noche-a toma-a noche-b toma-b -fo prueba
./enlace noche-a toma-a noche-b toma-b -o final
./enlace --check final
```

La primera orden planifica. La segunda guarda las ocho fotos. La tercera escribe una entrega nueva. El modo breve, si ya revisaste las entradas, es la tercera orden sola. No uses directorios de salida existentes. Conserva la huella del recibo por separado. La variante con `--check` sin huella verifica consistencia interna.

Se pueden preparar los dos lugares a partir de una misma noche con `viaje`. Para reproducir la dirección de Inés, desde una estación con su actor y pose ya registrados, prepara y revisa el escenario antes de dirigir las actuaciones.

```sh
./viaje estacion lugares 'empty Paris carousel at night, lit bulbs, painted horses'
# Tras autorizar el coste, repetir con --metal 20 --weights "$NEX_WEIGHTS"
# en un proyecto de Metal. Para un proyecto de CPU usar --cpu 20.
./dirige estacion 'der15 duda izq12 alerta frente calma pad gesto' -g --weights "$NEX_WEIGHTS" -o toma-a
./dirige lugares/1 'der12 calma izq16 alerta der8 duda frente calma cuerdas largo gesto' -g --weights "$NEX_WEIGHTS" -o toma-b
./enlace estacion toma-a lugares/1 toma-b -o salida
```

En ambas tomas deben coincidir retrato, pose, lado de luz, lluvia, lado de pantalla y clave de boca si se usa. Conserva el mismo ejecutable durante la producción. Para iluminar la piel se mide una región proyectada sobre la frente y las mejillas, se distribuye la compensación entre los dos lados del corte y se vuelve al tratamiento propio de cada toma en diez cuadros. La transición estéreo ocupa 19,200 muestras por canal. Las imágenes preservan los tiempos de los sonidos de origen en sus respectivos lados.

## Prueba de alcance

| Persona | Corte de salida | Entrada B | Salto del giro al cortar al centro | Salto elegido | Textura PNG | Textura H.264 |
|---|---:|---:|---:|---:|---:|---:|
| Inés | 98 | 130 | 12° | 0.62° | 0.968 | 0.938 |
| Eli | 98 | 130 | 12° | 0.76° | 0.888 | 0.806 |
| Luz | 201 | 99 | 2° | 0.72° | 0.994 | 0.990 |

El salto es la magnitud del cambio de ángulo programado entre el último cuadro de A y el primero de B. El control fija el punto medio de cada toma. En los tres cortes el sentido del movimiento se conserva. El montaje de Eli necesitó igualar dos posiciones de cámara que diferían en 32 px. Luz necesitó la misma clave de boca a ambos lados. Se rechazó la versión que saltaba de boca cerrada a sonrisa.

La textura es la mediana de las correlaciones de cuatro regiones proyectadas al espacio neutro, con normalización local. Las tres parejas de la misma fuente superaron 0.55 con todas las regiones positivas. Las doce combinaciones de fuentes distintas quedaron por debajo del umbral, con máximos de 0.375 en PNG y 0.372 en H.264. El comparador detectó la inversión local de una mejilla. Las pruebas de textura son diagnósticos sobre personajes generados, con el mismo retrato de partida en las tomas positivas. Falta comprobar la identidad al generar retratos independientes y al girar hasta un perfil completo.

La revisión visual aún encontró un cambio de tono en la mejilla de Eli y una posible desaceleración de su mirada. La placa del carrusel contiene un letrero ilegible. Los rostros y las placas provienen de procesos neuronales previos o de generación de escenario. El movimiento, el montaje y la partitura se calcularon con NEX y código anfitrión. La entrega de ejemplo se midió en Apple silicon. La comprobación de esta revisión en Ubuntu sigue pendiente.
