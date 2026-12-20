# Una sola pupila al mover la luz

La [toma del faro en Ubuntu ARM](https://github.com/juanlop159/NEX/actions/runs/50644763217) pasó sus pruebas de contorno. En el cuadro 23 aún se veían dos centros oscuros en el ojo de la derecha. La medición de iris había devuelto `inconclusive`. Guardamos el [retrato generado por esa ejecución](measurements/iris_edges/subject.png) y [los datos originales](measurements/iris_edges/origin.json) para reproducir el problema sin pesos ni una foto externa.

## Control y segunda medición

Estos recortes muestran el efecto de aplicar sólo la óptica a los mismos píxeles neutros con la mirada y la luz del instante 23. Están ampliados cuatro veces sin suavizar. No son cuadros extraídos de una nueva película de Ubuntu.

![Antes. El negro aparece junto a la nariz y deja el iris visible](measurements/iris_edges/base_023_eyes.png)

![Después. La pupila se centra en el iris](measurements/iris_edges/variant_023_eyes.png)

Con la luz del instante 76, el brillo cambia de lado y la pupila se contrae.

![Control con la segunda luz](measurements/iris_edges/base_076_eyes.png)

![Resultado con la segunda luz](measurements/iris_edges/variant_076_eyes.png)

## Cómo probarlo

Con el ejecutable con escenas, Python 3.11 y las dependencias de [actuación](README.md), ejecuta desde la raíz en Apple silicon. Cambia el binario a `bin/nex-linux-arm64` en Ubuntu ARM. Usa una carpeta de salida nueva.

```sh
exe=bin/nex-darwin-arm64
python3 tests/acting_iris_edges.py "$exe"
python3 tests/acting_iris_plate.py "$exe" tools/acting/measurements/iris_edges fotos
python3 tests/acting_iris.py "$exe"
```

En un rodaje existente y compatible se activa con la misma instrucción de siempre, sin incluir puntos ni nombres de archivos de prueba en el prompt. Conserva el ejecutable y la revisión anterior para reproducir cachés antiguas. Esta revisión cambia la huella de los programas.

```sh
./dirige rodaje/noche 'izq15 duda der12 alerta frente calma pad' --cine --cache cache-nueva -o giro
```

## Cómo decide

1. Se conserva la detección inicial. Si sólo un ojo tiene un margen positivo inferior a 4 y ambos tienen contraste y apoyo suficientes, se comprueba de nuevo el par. Se excluyen empates, ojos sin evidencia, posiciones fuera de margen y geometrías incompatibles.
2. En el canal rojo, una búsqueda mide el centro oscuro contra la esclerótica y otra mide la subida de intensidad a ambos lados sin usar el centro. Ambas recorren toda la región, cinco cuerdas y tres radios. El uso de bordes se inspira en [Timm y Barth, 2011](https://www.scitepress.org/Link.aspx?doi=10.5220%2F0003326101250130). Las dos mediciones utilizan la misma imagen y están correlacionadas.
3. Cada búsqueda debe ganar en ambos ojos con al menos 20 de contraste, tres cuerdas y margen 4. Las tres ubicaciones de cada ojo deben coincidir dentro de 0.45 radios. Se conserva el ojo ya fiable. Se vuelve a comprobar el par antes de aceptar. El programa NEX conserva la salida de dos vectores y un indicador.

El ojo derecho de la imagen partía de x = 318.5. El primer candidato, x = 330.5, tenía un margen de 3.928, insuficiente. La lectura roja dio x = 331.5 con margen 22.759, y la de bordes dio x = 329.5. El margen expresa la diferencia de puntuación frente a un candidato separado. No mide precisión en píxeles ni probabilidad.

## Alcances de la prueba

- En el diagnóstico de fotos, una revisión independiente a ciegas prefirió la corrección en cuatro de cuatro pares con la óptica activa. Las notas de ojos pasaron de 2.5–3 a 8–8.5 sobre 10. El quinto par fue idéntico al desactivarse los reflejos por la señal de cierre. El retrato de diagnóstico permanece fijo, con ojos abiertos. Queda una zona oscura algo plana cuando se dilata la pupila.
- Metal utilizó otro retrato del mismo personaje generado previamente en Apple silicon. La lectura ordinaria ya funcionaba en este caso. Se comparó el registro activado con el desactivado, no dos algoritmos de recuperación. En 160 cuadros no se modificó nada fuera de los ojos. Se reutilizaron exactamente los seis cierres y se conservó el audio. En una tercera ejecución desde el código anterior, con el registro activo, los 160 PNG, el WAV y el MP4 coincidieron byte por byte con esta beta. [Mediciones locales](measurements/iris_edges/local.json).
- Hace falta completar el rodaje nuevo en Ubuntu y probar otros retratos ambiguos. No hay evidencia suficiente sobre perfiles extremos, gafas, oclusiones o consistencia de identidad al generar personas de nuevo.
