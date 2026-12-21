# Vigía · del texto a una mirada y una campana

**Beta** · [Eli en el muelle](muelle.mp4) · [Luz en el andén](anden.mp4) · [Métricas y huellas](mediciones.json)

| Antes de la señal | Cierre | Giro |
|---|---|---|
| ![Eli al inicio](eli-000.png) | ![Eli en el cuadro 12](eli-012.png) | ![Eli en el cuadro 41](eli-041.png) |
| ![Luz al inicio](luz-000.png) | ![Luz en el cuadro 22](luz-022.png) | ![Luz en el cuadro 51](luz-051.png) |

Una persona ficticia oye una señal, adelanta la mirada, parpadea, gira y regresa. La escena dura cuatro segundos a 20 fps y 512 × 512 px. Cada cuadro avanza 2,400 muestras del sonido estéreo a 48 kHz. Las personas parten de texto, semillas y ruido, sin fotografías ni actuaciones de entrada. Estos ejemplos son salidas del motor.

## Para usar con una IA que tenga terminal

> Usa Vigía desde la raíz de NEX. Consulta primero el plan corto. Con un motor y pesos verificados genera a Eli en el muelle, con la campana a la derecha. Prueba la iluminación izquierda con Faro. Comprueba la entrega y pásame los dos MP4. Si reutilizas un banco, declara su procedencia.

En una copia de esta rama se necesita `sh build.sh --scene` o un [kit compatible](../../acting/CINE.md) que incluya los comandos. Usa Python 3.11, NumPy, Pillow y OpenCV. Para renderizar, prepara el [entorno neuronal](../README.md), los pesos verificados de SD 1.5 y TAESD y FFmpeg con libx264, AAC y ffprobe. En Apple silicon se usa MLX. En CPU se usa PyTorch con safetensors. El kit no contiene pesos. Las licencias de los modelos se aplican por separado. Guarda los resultados fuera del kit y elige destinos nuevos.

```sh
# Sólo planes. No se cargan pesos.
./vigia Eli muelle -q
./vigia "Eli en el muelle oye una campana a la derecha y vuelve"
./vigia "Luz at the station hears a bell on the left and turns back late" --seed 5957

# Apple silicon, con pesos en ~/nex-sd15-pesos o una ruta indicada mediante --weights
./vigia Eli muelle -m70 -o ../eli
./faro ../eli -s -1 -o ../muelle
./vigia "Luz en el andén oye una campana a la izquierda y vuelve tarde" --seed 5957 -m70 -o ../luz
./faro ../luz -s 1 -o ../anden

# Mismo personaje y escena, otro giro, sin invocar de nuevo la U-Net
./vigia -k ../eli -y-12 -t2 -f0,5,8,21,37,79 -m0 -o ../mirada
./vigia -k ../eli -y-6 -t16 -m0 -o ../otra
```

Para CPU cambia `-m70` por `-c70` y `-m0` por `-c0`. La [prueba de Ubuntu](../../../.github/workflows/neural-vigia.yml) establece un entorno aislado. Un plan por sí solo no demuestra que se produjo una película. La ejecución real necesita cómputo. Conserva el banco en el motor, modo de pesos y revisión compatibles con los que se creó.

La frase es una gramática acotada de NEX. Acepta Eli, Luz, Inés, Nai o Daro. En español usa muelle o andén, oye o escucha, izquierda o derecha, y opcionalmente pronto o tarde. En inglés usa pier o station, left o right, y opcionalmente early o late. Para cambiar los tiempos de forma explícita usa el formato corto de dos argumentos. `-t` fija la señal entre los cuadros 2 y 18. `-y` acepta de 1 a 12 grados con signo. Los valores negativos indican la izquierda de la pantalla. El plan no garantiza que una nueva semilla produzca ojos registrables.

## Qué se ejecuta

- [Dirección](../vigia_direction.nex), [reloj y música](../vigia_clock.nex), [cabeza](../head.nex), [mandíbula](../vigia_jaw.nex) y [luz](../vigia_light.nex) se ejecutan en NEX. Python coordina el motor neuronal y la codificación.
- `-m70` exige exactamente 70 evaluaciones de U-Net. Son 16 de retrato, 20 de entorno, 16 de poses y 18 del cierre de ojos. Con un prefijo de Orilla compatible se usa `-r RUTA -m54`. Para separar el muestreo de la actuación añade `--bank-only`.
- `-k` lee seis estados latentes, comprueba sus huellas y necesita el decodificador. Los 384 KiB corresponden a `poses.f32` exclusivamente. La carpeta también contiene controles, imágenes y comprobantes. El giro proyecta y mezcla activaciones antes del bloque final del decodificador. No hay difusión independiente en cada cuadro. Usa sólo bancos de confianza.
- Faro recupera la profundidad de cada proyección, comprueba su huella, evalúa normales con una luz lateral y ajusta la exposición en RGB lineal. Es una pasada de iluminación aproximada sobre los cuadros ya producidos. `-s -1` pone la fuente a la izquierda, `-s 1` a la derecha. Conserva los paquetes AAC y el WAV. No consume evaluaciones adicionales de U-Net.

## Evidencia local y límites

En un M4, Eli usó un prefijo de 16 pasos de Orilla más 54 evaluaciones y Luz se creó con 70. En cada repetición aislada sólo se ofreció el decodificador de 4,895,612 bytes. Se revisaron 80 cuadros, 46 proyecciones diferentes y 192,000 muestras estéreo por toma. La intensidad media de gris de un recorte de la lancha pasó de 131.88 a 107.10 sobre 255. En el andén, las dos mejillas pasaron de 155.15 y 161.58 a 128.93 y 168.88.

La variación de brillo de una ceja entre los cuadros 9 y 15 bajó de 39.65 a 6.86 niveles antes de Faro. El primer arreglo borró parte del pliegue. La corrección final recuperó el contraste de los dos pliegues en el cuadro 12. [La prueba](../../../tests/neural_vigia_blink.py) está calibrada para este Eli. La comparación contra `--control` encontró un desplazamiento del mentón de 6 px frente a 0 px con la nariz a 8 px en ambos. La oreja sigue siendo una medición incierta. Persisten suavizado de textura y un contorno gris en el muelle. Ni la continuidad de las huellas ni un giro corto prueban identidad facial general, perfil completo o calidad de un modelo comercial.

Con tiktoken 0.12.0 y o200k_base, los planes equivalentes requirieron 45 tokens de entrada con la orden expandida, 20 con la frase en español y 6 con la orden corta. La respuesta JSON completa ocupó 122 tokens. El resumen ocupó 26 y omite los textos y semillas. Se midieron cadenas concretas, sin contar razonamiento, herramientas, facturación ni coste de inferencia.

```sh
EXE=bin/nex-darwin-arm64
python3 tests/neural_vigia_cues.py "$EXE" --tokens
python3 tests/neural_vigia_fields.py "$EXE"
python3 tests/neural_vigia_light.py "$EXE"
python3 tests/neural_vigia_delivery.py ../eli --nex "$EXE" --bank ../eli
python3 tests/neural_vigia_light.py "$EXE" --pair ../eli ../muelle
```

Para omitir la dependencia opcional tiktoken, quita `--tokens`. Consulta los resultados de Actions del commit que piensas usar. La ejecución de Metal y la validación de archivos Linux son pruebas distintas.

### Repetición limpia del paquete en M4

Se extrajo el kit de 289 archivos de la revisión `27a2cb8` en una carpeta independiente. La orden en español de Eli generó la toma completa desde ruido en 115.37 s con 70 evaluaciones y una huella máxima de 3,935,815,912 bytes según `/usr/bin/time -l`. Faro tardó otros 12.12 s. Se compararon byte a byte el banco de poses, los 80 PNG antes de Faro, los 80 PNG después, ambos MP4 y sus WAV frente a la ejecución por etapas. Todo coincidió en ese equipo. Las duraciones son observaciones individuales con carga variable.
