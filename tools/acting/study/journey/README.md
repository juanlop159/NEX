# Viaje · Tres lugares en una sola actuación

**Estudio experimental con NEX en Apple silicon.** Pulsa los enlaces para descargar o reproducir las películas. Cada imagen proviene del PNG completo del render. Todas las tomas son de 896 × 504 a 20 fotogramas por segundo con mezcla AAC de 48 kHz.

| [Estación](luz028.png) | [Costa](luz091.png) | [Club](luz238.png) |
|---|---|---|
| ![Luz en el andén](luz028.png) | ![Acento del faro](luz091.png) | ![Luz ante el piano](luz238.png) |

[Ver Luz con faro, 14 s](viaje.mp4) · [Mismo montaje con agua inmóvil](control.mp4) · [Escenario único anterior](../stage/jazz.mp4)

Luz gira de 17° a su derecha a 15° al otro lado y vuelve al frente según la partitura. En los cuadros 77 y 225 (3.85 y 11.25 s) se cambia el lugar durante el parpadeo. El acento de la lámpara llega en el 91. La primera versión dejaba estático el mar durante 7.4 segundos. La segunda calcula ocho componentes de oleaje y el brillo de la lámpara sobre el agua. Tras codificar, los reflejos del área de ensayo cambian en las 147 transiciones internas de la costa. Los otros 132 cuadros son idénticos en PNG. Quedan quietas la orilla y la estructura del rompeolas. La sonrisa asoma dos cuadros antes del segundo corte.

| [Canal](eli023.png) | [Calle](eli076.png) | [Andén](eli130.png) |
|---|---|---|
| ![Eli junto al canal](eli023.png) | ![Calle de noche](eli076.png) | ![Vuelta al andén](eli130.png) |

[Ver Eli bajo la lluvia, 8 s](lluvia.mp4)

Con esta partitura los cortes caen en 54 y 91 (2.70 y 4.55 s). La lluvia conserva la trayectoria al cruzar las dos transiciones. La señal permanece en una posición fija. Aún se distingue una franja clara en el abrigo y una gota delante de un ojo en el 72. La foto sugiere un tipo de lugar. No hay garantía de que la ciudad sea reconocible.

## Cómo repetirlo

Sigue el [manual del paquete](../../CINE.md) para preparar los pesos, ejecutar el ejemplo de Luz con Matiz y continuar con Viaje. Para el segundo caso prepara el proyecto de Eli del inicio del manual, con lluvia, en una carpeta distinta `../e`. En la misma arquitectura del proyecto usa estas órdenes con un destino libre.

```sh
./actua ../e ../r
./viaje ../e ../v 'canals of Venice at night, arches, rain and shimmering water' 'night in Tokyo, glowing storefronts, wet street, yellow taxi' --metal 40 --weights "$NEX_WEIGHTS"
./plano ../e ../r -fts -d ../v/1 ../v/2 -m -c ../prueba -o ../fotos
./plano ../e ../r -fts -d ../v/1 ../v/2 -c ../prueba -o ../lluvia
./plano ../e/rodaje/noche ../r/toma -fts -o ../anden
python3 tests/acting_journey_rain.py bin/nex-darwin-arm64 ../e/rodaje/noche ../r/toma ../anden ../lluvia
```

Ejecuta las pruebas desde el repositorio completo. El kit incluye los comandos de producción. Los presupuestos de esta página requieren los retratos y las actuaciones ya disponibles. Son 40 evaluaciones de U-Net por dos fondos distintos. Reencuadrar, iluminar el agua y cortar no requieren evaluaciones de difusión adicionales. Las ubicaciones y la persona son sintéticas. La actuación se reutiliza con proyección del rostro y composición. La escena no reconstruye un cuerpo completo en 3D ni vuelve a iluminar la cara según el nuevo entorno.

## Qué se verificó

- [Luz antes del reflejo](copia.json) y [después](costa.json). Los dos saltos de imagen coinciden con los cortes previstos, en PNG y al decodificar H.264. Se conservan los 658 paquetes de audio de la actuación.
- [Proyección en tres versiones de Luz](angulo.json) y [dos de Eli](giro3.json). Cada ojo y la boca se proyectan en cada cuadro, incluidos los párpados cerrados. Se comprueban todos los píxeles opacos salvo las fibras transmisivas del pelo, que se verifican fuera del rostro. La igualdad exacta se mide en PNG. Los recortes fijos de Eli incluían fondo en el propio control y se conservan como diagnóstico. Esta prueba evalúa continuidad respecto de un original, sin medir semejanza biométrica ni calidad artística.
- [Reloj de montaje](edicion.json), [ondas](ondas.json), [presupuesto](contratos2.json) y [caché](guardia.json). El artefacto de una cámara, un orden o una fuente distinta debe rechazarse.
- [Coste de las instrucciones](tokens.json). Con otros dos textos idénticos en ambas rutas, `o200k_base` cuenta 115 tokens en tres órdenes explícitas, 55 en dos compactas y 64 si se reanuda. Se excluyen las respuestas, el contexto de conversación y el coste de los modelos.

[Huellas de los archivos](SHA256SUMS). Comprobar en esta carpeta con `shasum -a 256 -c SHA256SUMS`. Los resultados son locales. La validación en otro sistema depende de su propio registro de ejecución.
