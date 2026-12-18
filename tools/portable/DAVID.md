# David · prueba pública de escultura y luz

Elige un encuadre, cambia la luz y mueve la cámara sobre el mismo modelo 3D.
La escena usa la cabeza de un vaciado en yeso del David de Miguel Ángel.
El programa calcula la imagen desde los triángulos. El modelo viene incluido.
El prompt controla la toma y admite las frases de la tabla. No genera otras esculturas.

## Para probarlo con ChatGPT o Claude

Adjunta el kit extraído o el ZIP a un agente que pueda ejecutar código de confianza.
Si tiene acceso al repositorio y a Go 1.23 o posterior, también puede construir el kit.
Puedes pegar este encargo.

> Trabaja en tu propio entorno aislado. Usa la rama beta/creator-david de juanlop159/NEX
> o el kit que adjunté. Lee DAVID.md. Ejecuta primero el plan y después el render
> de «Imagen del David, retrato, luz desde la derecha» a 480 px. Muéstrame la
> imagen y el mapa de profundidad. Cambia solo la luz a la izquierda y verifica
> que la profundidad siga idéntica. Devuelve los dos PNG y el plan. Si no puedes
> ejecutar el motor, indícalo y entrega los comandos.

### Desde el repositorio

En una terminal POSIX con Git y Go, usa una carpeta nueva. La descarga del
código necesita red. El build y la ejecución posterior funcionan sin red.

```sh
git clone --depth 1 --branch beta/creator-david https://github.com/juanlop159/NEX.git nex-david
cd nex-david
sh tools/portable/build.sh "$PWD/../kit-david"
cd ../kit-david
```

### Desde la raíz del kit

Usa Linux x86-64 o ARM64 con ejecución habilitada o Node con WASI Preview 1.
Solo ejecuta código que revisaste. Node WASI y NEX no aíslan código hostil.
El kit de desarrollo no lleva firma de lanzamiento.

```sh
sh david.sh plan 480 "Imagen del David, retrato, luz desde la derecha"
sh david.sh render 480 "Imagen del David, retrato, luz desde la derecha"
sh david.sh render 480 "Image of David, portrait, light from the left"
sh david.sh render 320 "Un video del David, primer plano, luz desde la derecha, cámara hacia la izquierda"
```

Each call prints JSON with a fresh job directory and its plan. Start with a
still. Open frame_000.png, flat.png and depth.png there. For video, play
scene.avi or inspect the 48 PNGs and resonance.wav. Use a width divisible by
16 from 160 to 1280. Stills are 4:5. Clips run for two seconds at 24 fps in
16:9. Try a different width if your environment has limited RAM or disk.
MP4 in the repository is a viewing copy encoded with FFmpeg from PNG and WAV.

| Control | Español | English |
| --- | --- | --- |
| Required | imagen del David / video del David | image of David / video of David |
| Shot | busto / retrato / primer plano | bust / portrait / close up |
| Key | luz desde la izquierda / luz desde la derecha | light from the left / light from the right |
| Video only | cámara hacia la izquierda / cámara hacia la derecha | orbit left / orbit right |

Default portrait, key from camera right, video orbit left. Unsupported phrases
and duplicate controls fail. The key stays camera-relative. The NEX source is
examples/creator/david.nex. Edit a copy to change the arc, timing or sound.

## Art benchmark 01 · KAS2232

[SMK, Statens Museum for Kunst, Copenhagen](https://open.smk.dk/en/artwork/image/KAS2232)
digitized the plaster cast. [Original STL and CC0 dedication on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Michelangelo_Buonarroti,_Hoved_fra_statuen_af_David,_,_KAS2232,_Statens_Museum_for_Kunst,_3D_model.stl).
The derived assets/david.nxm is distributed under CC0. The binary STL SHA-256 is
`ba9f6b5e67981f340bae43a5b2b284a35b5f108cc9c6d654e43309e9e08d0e66`.
The offline converter checks this hash, rotates and centers the mesh, clusters
vertices and quantizes coordinates. The reference preserves every triangle
but also quantizes coordinates. The portable mesh spends more of its triangle
budget on the face. Its bands are specific to this cast.

Run from the repository root after saving the linked original as david.stl.
Choose the matching local CLI from sh build.sh. Supply a fresh path per run.

```sh
sh build.sh
exe=bin/nex-darwin-arm64
python3 tools/portable/david_mesh.py david.stl full.nxm --full
python3 tools/portable/david_mesh.py david.stl uniform.nxm --uniform
python3 tools/portable/david_mesh.py david.stl portrait.nxm
cmp portrait.nxm assets/david.nxm
python3 -B tests/david_angles.py "$exe" full.nxm uniform.nxm angles
python3 -B tests/david_benchmark.py "$exe" full.nxm trial
python3 -B tests/david_benchmark.py "$exe" full.nxm control uniform.nxm
python3 -B tests/david_check.py ../kit-david
```

Same 960 × 1200 portrait, light and camera for all three. The full mesh has
1,083,370 triangles. The table reports mean absolute RGB error in 8-bit
levels on the union of foreground masks, measured against the full mesh.
Lower error is better. Silhouette IoU measures projected overlap. Higher is
better. This measures compression in one view. It cannot score artistic
quality, text comprehension or realism against a photograph.

| Metric | Uniform | Portrait |
| --- | ---: | ---: |
| Triangles | 421,822 | 420,626 |
| Mesh bytes | 6,300,402 | 6,284,652 |
| Foreground | 2.7034 | 1.8899 |
| Curls | 3.2274 | 2.4882 |
| Eyes | 4.5383 | 1.6631 |
| Lips | 2.5367 | 0.9302 |
| Silhouette IoU | 0.999704 | 0.999633 |

Repository samples in assets/david include the full-size portable portrait,
the lighting comparison, the film, two JSON receipts and eye crops ordered
uniform, portrait, full. View them at 1:1. Watch the eyelids, pupil and brow.
Check for shimmer on the hair and jaw during the shot. Include the commit,
prompt, platform, engine, plan and offending frame in bug reports.

### Extra views

At 480 × 600 with pitch +6° and the key moved to −55°, the foreground
error decreases at −60°, −36°, 0° and 28°. At 145° it rises from 3.0422
to 3.9129. Keep the uniform mesh for a rear view. This is a portrait
optimization. See assets/david/angles.json for the measurements.
