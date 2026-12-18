# Sfumato · dos pruebas distintas

Para una IA con terminal, abre una copia nueva del kit. En el repositorio,
compila con Go 1.23 o posterior desde la rama beta/creator-sfumato.

```sh
sh tools/portable/build.sh "$PWD/../sfumato-kit" atelier
cd ../sfumato-kit
```

## 1. Geometría sin imagen de entrada

```sh
sh atelier.sh render 640 "Imagen de Mona Lisa"
sh atelier.sh render 1280 "Imagen de la última cena"
```

Estas dos composiciones están programadas en lib/atelier.nex. El diseño
emplea posiciones medidas a mano en las obras. El render usa triángulos,
pigmento facial y un paisaje procedural. Se pueden cambiar luz, vestido o
cámara con las frases de ATELIER.md. Aún se ven rígidos los dedos y los
rostros. Los controles verifican visibilidad, distribución, contacto en
la proyección y estabilidad de la geometría. No califican realismo.

## 2. Reconstrucción con una referencia local

```sh
sh sfumato.sh fit mi-referencia.jpg
```

Usa una imagen RGB propia o con permiso. Límite de 16 MiB, de 16 a 2048 px
por lado y hasta 2.2 millones de píxeles. El comando imprime el nombre de
una nueva carpeta. Ábrela y compara target.png con pass-3.png, pass-5.png y
pass-7.png. El archivo study.nxg conserva las correcciones de color. Para
reproducirlo usa la ruta de tu carpeta en el siguiente comando.

```sh
sh sfumato.sh replay ./study.XXXXXXXX/study.nxg
```

El modo replay funciona sin el JPEG. Los trazos codifican información de
la imagen y pueden ocupar más que el original. Trata el archivo con la
misma privacidad y los mismos derechos que la referencia. Esta ruta
reconstruye una vista 2D. No da geometría oculta, cámara libre ni
generación independiente a partir del nombre del cuadro.

## Reproducir las mediciones desde el repositorio

Reproducciones de dominio público de Leonardo da Vinci en Wikimedia Commons.
La [Mona Lisa del C2RMF, versión retocada por Dcoetzee](https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg)
y [La última cena, high resFXD](https://commons.wikimedia.org/wiki/File:Leonardo_da_Vinci_-_The_Last_Supper_high_resFXD.jpg) se usaron como entradas
de ajuste. Las vistas de assets/sfumato con sufijo reference-fit son
reconstrucciones reducidas. Las de sufijo procedural salen del motor 3D.

```sh
mkdir sfumato-trial
cd sfumato-trial
curl -fL 'https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/960px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg' -o lisa.jpg
curl -fL 'https://upload.wikimedia.org/wikipedia/commons/thumb/7/70/Leonardo_da_Vinci_-_The_Last_Supper_high_resFXD.jpg/1920px-Leonardo_da_Vinci_-_The_Last_Supper_high_resFXD.jpg' -o supper.jpg
cd ..
sh build.sh
exe="$PWD/bin/nex-darwin-arm64"
for job in lisa supper; do
  mkdir "sfumato-trial/$job"
  cp "sfumato-trial/$job.jpg" "sfumato-trial/$job/reference.jpg"
  (set -e
   cd "sfumato-trial/$job"
   for pass in 7 3 5; do
     fit=0
     if [ "$pass" = 7 ]; then fit=1; fi
     "$exe" run ../../examples/creator/sfumato.nex "$fit" "$pass"
   done)
  python3 -B tests/sfumato_benchmark.py "$job" "sfumato-trial/$job"
done
```

En Linux sustituye el ejecutable por el que imprima build.sh. El evaluador
comprueba la huella de cada JPEG. Si Commons regenera una miniatura, no se
podrá atribuir a esa entrada el resultado de esta versión.

| Error absoluto RGB, escala 0 a 255 | Pasada 3 | Pasada 5 | Pasada 7 |
|---|---:|---:|---:|
| Mona Lisa | 12.3961 | 12.1333 | 12.0637 |
| Ojos | 12.9938 | 12.2001 | 11.8504 |
| Boca | 10.5023 | 9.8268 | 9.7118 |
| Manos | 10.0514 | 9.5355 | 9.2370 |
| Última cena | 13.0066 | 12.2755 | 11.6775 |
| Caras | 13.5103 | 12.6163 | 12.0259 |
| Mantel | 12.1255 | 11.5276 | 11.0913 |

Menor es mejor. El ajuste excluye una muestra por cada bloque de 2 × 2.
El evaluador mide esos píxeles en imágenes PNG decodificadas de forma
independiente. Se usaron los resultados para iterar sobre el algoritmo.
Es una prueba de desarrollo sobre las mismas dos obras. Se necesita otra
colección para probar generalización. La primera versión empeoró la boca
y el centro de la cena en la pasada final. El refinamiento por escalas
corrigió ambas regresiones. Los umbrales anteriores de Atelier se mantienen.
