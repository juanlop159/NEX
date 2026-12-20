# Reflejos durante el giro

Experimento sobre los ojos en una [estación nocturna](DIAL.md). Con la misma instrucción de dirección, NEX calcula el giro de la cabeza y la luz que recibe cada ojo. En esta rama el anfitrión interpola la posición de cada emisor antes de muestrear el reflejo. Se evita superponer dos imágenes del ojo a media luz. La lámpara cálida y la ventana fría siguen siendo dos emisores distintos.

Control de [Esfera](https://github.com/juanlop159/NEX/tree/c74c6f6eded2c7409fc147b28bc2d3d2a17d634e) y variante, en ese orden. Amplía los PNG si necesitas inspeccionar el reflejo. Ambos son recortes de 240 × 96 a escala entera 3× sin interpolación. Se eligió el cuadro de mayor diferencia absoluta en el giro a la derecha.

![Control en el andén](measurements/cornea/control.png)

![Variante en el andén](measurements/cornea/variant.png)

[Cuadro completo](measurements/cornea/frame.png) · [Mediciones en los cuatro rodajes](measurements/cornea/results.json)

El jurado ciego declaró empate en los tres rostros y reconoció el control idéntico. A la mirada de ambas versiones le dio 7.5/10 en las fotos. Los máximos de brillo algo mayores no demostraron más naturalidad. La rama permanece experimental.

## Prueba para un asistente con terminal

Prepara el rodaje de [Medianoche](DIAL.md) en esta rama. Conserva las dos carpetas completas. Con `estacion` y `sala` preparadas, puedes cambiar el tiempo del reloj o volver a dirigir la actuación sin repetir la difusión del retrato ni del escenario.

```sh
linea='izq16 duda der17 alerta frente calma piano'
./dirige estacion/noche "$linea" --cine -o mirada
./dirige sala/noche "$linea" --cine -o regreso
./plano estacion/noche mirada -fr 235956 -o andén
./plano sala/noche regreso -fr 101032 -o salón
exe=bin/nex-darwin-arm64
python3 tests/acting_cornea.py "$exe"
python3 tests/acting_turn_eyes.py --self-test
python3 tests/acting_across_sets.py "$exe" estacion/noche mirada andén sala/noche regreso salón
```

En Linux ARM usa `bin/nex-linux-arm64`. Los programas de actuación tienen una huella nueva. Para probar un rodaje anterior usa su carpeta `noche` como entrada de `dirige` y conserva la película original como control. Usa carpetas de salida y cachés nuevas. La última prueba exige la misma actuación, el mismo retrato, dos fondos diferentes y un rostro completamente visible en ambos reencuadres.

Para repetir la comparación con la versión anterior, prepara otro árbol de Git en el commit de Esfera. Ejecuta desde la raíz actual. El binario debe ser idéntico para las dos versiones. El flujo de Ubuntu usa la misma comparación en la estación.

```sh
git worktree add --detach ../control-nex c74c6f6eded2c7409fc147b28bc2d3d2a17d634e
../control-nex/dirige estacion/noche "$linea" --cine --nex "$exe" -o anterior
python3 tests/acting_turn_eyes.py "$exe" estacion/noche anterior mirada
```

## Qué se midió

- Las 260 configuraciones coinciden entre los dos motores de NEX. La posición de 1,040 centros se verificó contra un cálculo geométrico independiente. Los 222 ojos sintéticos mostraron un máximo cálido por ojo en la región medida.
- En los PNG de cuatro películas generadas en Apple silicon cambiaron 18,471 posiciones de píxel a lo largo de 179 de 760 cuadros. Todos los cambios quedaron entre los párpados. La boca y el resto de la imagen coincidieron. Quedaron intactos los 28 cuadros con cierre de al menos 0.86, los 460 de luz hasta 0.18 y los 110 de luz desde 0.82. Estos grupos pueden coincidir. El WAV y los paquetes AAC de cada pareja se compararon byte por byte. La compresión H.264 puede propagar diferencias fuera de los ojos.
- En dos fondos de estación, una zona central elíptica de la cara coincidió en 4,662,490 posiciones a lo largo de 160 cuadros. El test sigue los ojos, la boca y el centro de la cara mediante el mapa de proyección registrado. Sólo se verifica la conservación de una misma actuación al cambiar el decorado y el encuadre. Quedan pendientes perfiles extremos, actores regenerados, oclusiones difíciles y realismo a resolución de cine.
