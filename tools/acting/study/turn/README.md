# Inés en el metro · Ensayo de movimiento

[Ver los ocho segundos](ines.mp4) · [Película de control](../finish/ines.mp4) · [Medición](results.json)

| Fotograma 28, ensayo | Fotograma 76, control | Fotograma 76, ensayo |
|---|---|---|
| ![Giro a la derecha](frame_028.png) | ![Antes](control.png) | ![Después](frame_076.png) |

Sigue la punta de pelo que se separa del resto justo delante de las líneas azules. En el control, al comparar 28 con 76, la boca se mueve 59 píxeles hacia la izquierda y ese mechón queda fijo. En la versión experimental se desplaza 6 px a la izquierda. La boca recorre los mismos 59 px. La comparación sobre el H.264 decodificado coincide con la de los PNG.

## Cómo se hizo

Una cuarta señal en NEX conecta la punta a la rotación de la cabeza mediante un resorte amortiguado. El movimiento se aplica al relieve de la figura antes del cálculo de la luz, la lluvia y la decodificación neuronal. La región se calcula con la distancia ocular y la cobertura del retrato. Este [parche](motion.patch) es de laboratorio y se aplica por separado. El ejecutor que se descarga de esta rama sigue igual al del [PR #245](https://github.com/juanlop159/NEX/pull/245).

El cálculo previo de la geometría proyectaba 5.50 px entre esas dos posturas y un retraso de un cuadro en la trayectoria. El video redondea el desplazamiento aparente a píxeles completos por correlación de gradientes. Son dos mediciones distintas. Se conserva el registro de 480 ventanas de ojos y boca, las cuatro pistas PCM y los 376 paquetes AAC. La duración del cálculo de sonido y el contraste que mide la cámara varían. Los tiempos del archivo JSON son tiempos de ejecución.

Se probó en Apple silicon con una actuación, una dirección y una luz. La región del pelo todavía depende de una aproximación de la silueta. Falta comprobar qué sucede con orejas, pendientes, gorros, pelo corto y otros giros. El movimiento no está activado en la beta.

## Repetir la toma

Usa un checkout limpio y compilado con `sh build.sh --scene`, los pesos locales verificados en `PESOS` y una noche de Inés con contorno en `NOCHE`. El retrato empleó la semilla 5957 y el texto `adult woman, wavy copper hair, a few freckles, grey green eyes, forest green raincoat`. El lugar fue `subway station at night, cool blue signs, warm tungsten bulbs`, con lluvia y lado −1. La comparación espacial pertenece a ese encuadre. Verifica las dependencias en [Cine](../../CINE.md). Los comandos crean dos directorios de resultados y un árbol de trabajo independiente a un lado del checkout.

```sh
set -eu
test -n "$PESOS" && test -n "$NOCHE"
estudio=tools/acting/study/turn
git worktree add --detach ../nex-giro HEAD
git -C ../nex-giro apply --check "$estudio/motion.patch"
git -C ../nex-giro apply "$estudio/motion.patch"
mkdir -p ../nex-giro/bin ../ensayo/final ../ensayo/laboratorio
cp bin/nex-darwin-arm64 ../nex-giro/bin/
linea='der15 duda izq12 alerta frente calma pad gesto'
./dirige "$NOCHE" "$linea" --cine --weights "$PESOS" -o ../ensayo/final/i
./plano "$NOCHE" ../ensayo/final/i -q -o ../ensayo/final/metro
../nex-giro/dirige "$NOCHE" "$linea" --cine --weights "$PESOS" -o ../ensayo/laboratorio/i
../nex-giro/plano "$NOCHE" ../ensayo/laboratorio/i -q -o ../ensayo/laboratorio/metro
python3 "$estudio/check.py" bin/nex-darwin-arm64 "$NOCHE" ../ensayo/final ../ensayo/laboratorio
```

[Prueba](check.py) · [Huellas](SHA256SUMS)
