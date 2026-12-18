# Órbita · beta pública de código fuente

Prueba de dirección de tres esferas con materiales y movimiento. Se
ejecuta sin modelos, GPU ni servicios de generación. La rama beta es
experimental y no cambia el actualizador oficial. Es código de confianza
para entornos aislados. No hay una firma de distribución para este kit.

## Preparar el kit

En la raíz del repositorio, desde una revisión de la rama
`beta/creator-orbit`, usa Go 1.23.x y una carpeta nueva para compilar.
Si ya tienes el kit, empieza en la carpeta que contiene orbit.sh.

```sh
D=$(mktemp -d)
sh tools/portable/build.sh "$D/kit"
cd "$D/kit"
sh nex doctor
```

## Pedir un render al agente

En Linux amd64 o arm64, o en un entorno POSIX con Node y WASI Preview 1,
pasa la frase como argumento de proceso. Nunca evalúes el texto como código.
Compara el plan con el pedido y revisa los fotogramas antes de entregarlos.

```sh
pedido='Un video de tres esferas, jade a la izquierda, cobre al centro y perla a la derecha, luz natural, primer plano, órbita hacia la derecha.'
sh orbit.sh plan 256 731 "$pedido"
sh orbit.sh render 256 731 "$pedido"
sh orbit.sh render 640 731 'Photo of three spheres, pearl on the left, jade in the center, copper on the right, wide shot, bright light'
```

- Ancho de 160 a 1280, múltiplo de 16. Semilla de 1 a 1000000.
- Foto o imagen (photo, image) o video (clip). Siempre tres esferas.
  Asigna una vez jade, cobre y perla a las tres posiciones iniciales.
  Se admiten frases en cualquier orden. Consulta los dos ejemplos.
- Luz natural, tenue o intensa (natural light, dim light, bright light).
  Por omisión se usa luz natural y plano abierto (wide shot). Primer
  plano (close up) pide 1.48×, sujeto al margen de encuadre.
- En video, órbita hacia la derecha o izquierda (orbit right, orbit left).
  Se refiere a la esfera del centro al comenzar. Por omisión gira hacia
  la derecha. Dos segundos a 24 fps con audio estéreo sintetizado.

Cada ejecución conserva texto, plan y código. El render añade before.png,
meter.json, los PNG finales y en video scene.avi y resonance.wav. Cuando el
encuadre se ajusta, requested.png muestra la primera vista sin corrección.
El zoom se limita según los discos proyectados durante la toma completa,
con margen de 4 % del ancho. La exposición se mide en el primer cuadro y
se mantiene fija. Las oclusiones entre esferas son intencionales.

El programa reutiliza superficies calculadas con normales esféricas,
ordenación por profundidad y reflejos aproximados. No hay trazado de
rayos entre objetos. Se ajusta exposición, no realismo general. Los
materiales admitidos son fijos. Las frases desconocidas dan error.

## Colaborar

Desde la raíz del repositorio, en Linux con Node y Python 3, reproduce
las pruebas en el kit recién compilado.

```sh
python3 -Bu tests/orbit_check.py "$D/kit"
NEX_ENGINE=wasm python3 -Bu tests/orbit_check.py "$D/kit"
```

Incluye en el PR el commit, motor, pedido, plan, hashes y fotogramas
antes y después. Conserva los casos anteriores. No compartas claves,
archivos personales ni pesos. Consulta CONTRIBUTING.md para integrar.
