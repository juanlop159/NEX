# NEX portable • instrucciones para agentes

Para crear una escena desde cero, abre [ATELIER.md](ATELIER.md).

Para probar la cabeza del David con luz y cámara editables, abre [DAVID.md](DAVID.md).

Usa un entorno de ejecución propio autorizado, aislado y sin secretos. Trabaja
sobre una copia nueva del kit. Nunca solicites acceso a la máquina del usuario.
Si solo puedes producir texto, entrega la fuente y explica que falta renderizar.
No eludas restricciones del proveedor. Ejecuta únicamente código de confianza.
Ni el motor ni Node WASI son una barrera de seguridad.

Desde la carpeta extraída en Linux x86-64 o ARM64 con permiso de ejecución
o en un entorno POSIX con Node compatible con WASI Preview 1 (probado con
Node 25), usa una sola ruta. No requiere npm, red, GPU, Python ni modelos.

```sh
sh nex doctor
sh demo.sh still 640
sh demo.sh clip 320
```

Cada demo crea una carpeta job propia y devuelve JSON. Si la extracción no
conservó permisos, en Linux con ejecución autorizada restaura el bit ejecutable
de tu arquitectura o usa Node. Con Node sin shell puedes ejecutar directamente
`node nex.mjs run examples/creator/eclipse.nex 640 1` en una copia nueva.
Para video usa 320 48 y después `node nex.mjs movie . 24 48 eclipse.avi`.
No repitas comandos directos en la misma carpeta con archivos previos.

## Crear una pieza nueva

1. Lee el pedido. Edita examples/creator/eclipse.nex en la copia o escribe otro
   programa con fn main(). Cambia la paleta, la geometría, el recorrido de luz,
   la envolvente y los armónicos de score(). Consulta docs/STUDIO.md y lib/.
   El tiempo normalizado es i/48. Un ciclo dura dos segundos.
2. Usa `sh nex check examples/creator/eclipse.nex`. Prueba primero un PNG.
   El ancho es múltiplo de 16 entre 160 y 1280. Para video empieza en 320.
3. Inspecciona el resultado antes de entregarlo. Devuelve el PNG o AVI real,
   la fuente editable y, si aplica, el WAV. No inventes imágenes, tiempos ni URLs.
   Si ya hay FFmpeg puedes convertir dentro del job con
   `ffmpeg -i eclipse.avi -c:v libx264 -pix_fmt yuv420p -c:a aac eclipse.mp4`.
4. Para otras escenas usa en copias nuevas
   `sh nex run examples/creator/tideglass.nex 0 384 1` o
   `sh nex run examples/creator/transit.nex 0 320 1`. Son más costosas.
   El proceso trabaja en la carpeta actual. WASI solo recibe esa carpeta.

Esta compilación experimental Apache-2.0 omite el actualizador. El medio
se sintetiza mediante código. No se incluyen modelos de texto a imagen ni
se garantiza disponibilidad o gratuidad del entorno de ejecución.
Código del proyecto en https://github.com/juanlop159/NEX

## Iris · encargo verificable para macro y sonido

Ejemplo de encargo en lenguaje natural

> Un iris turquesa con vetas doradas junto a la pupila. El reflejo de
> una ventana se queda arriba a la izquierda. Con la luz, la pupila se
> contrae durante un segundo y vuelve a abrirse en el siguiente. El
> acorde crece con la luz. Luego cambia sólo el turquesa por ámbar.

El agente traduce el encargo a parámetros o edita NEX. Conserva literalmente
la semilla, cámara y duración al cambiar sólo el color.

```sh
sh iris.sh still 640 731 teal contract
sh iris.sh clip 320 731 teal contract
sh iris.sh clip 320 731 amber contract
```

Cada carpeta nueva incluye brief.json, fuente, PNG y, para clip, iris.avi
y resonance.wav. Orden obligatorio de argumentos después de iris.sh

- still o clip (48 cuadros, 24 fps)
- ancho 160 a 1536 múltiplo de 16, formato 16:9
- semilla 1 a 1000000 para la estructura de fibras
- teal o amber
- contract o expand para el primer segundo

Empieza con 320, inspecciona los cuadros 0, 12, 24, 36, 47 y los bordes.
Usa 1280 sólo con tiempo y memoria suficientes. La geometría y el reflejo
están en lib/iris.nex. Para cambiar el pedido modifica las funciones en una
copia. No sustituyas silenciosamente un sujeto, movimiento o estilo ajeno
a esta escena. Si el pedido excede la plantilla, escribe otra escena y
declara qué partes pudiste comprobar. La simulación es artística.

## Director · interpretar y revisar una toma

El modo Director entiende frases limitadas en español e inglés. Desde
la raíz de una copia nueva del kit, pide primero el plan y comprueba
que coincida con el encargo. El texto se guarda como datos.

```sh
pedido='Crea un vídeo macro de un iris turquesa con fibras doradas, reflejo de una ventana a la derecha, luz natural, acercamiento suave, la pupila se contrae, dos segundos y sonido sincronizado.'
sh direct.sh plan 320 731 "$pedido"
sh direct.sh render 320 731 "$pedido"
sh direct.sh render 320 731 'Foto macro de un iris ámbar con luz intensa'
```

Al automatizar, pasa el pedido como un argumento independiente mediante
una lista de argumentos de proceso. Nunca interpoles texto ajeno en shell.
El ancho debe ser múltiplo de 16 entre 160 y 1280. Semilla de 1 a 1000000.
Cada invocación crea una carpeta con el texto, el plan y la fuente NEX.
Al renderizar, compara before.png y frame_000.png. Lee meter.json para
conocer el ajuste de luz. Un video añade 48 PNG a 24 fps, resonance.wav
y scene.avi. El JSON final sólo se emite si termina correctamente.

| Decisión | Español | English |
|---|---|---|
| Salida obligatoria | imagen, foto, vídeo | image, photo, video |
| Sujeto obligatorio | iris turquesa, iris ámbar | teal iris, amber iris |
| Reflejo | ventana a la izquierda, ventana a la derecha | left window reflection, right window reflection |
| Iluminación | luz tenue, luz natural, luz intensa | dim light, natural light, bright light |
| Cámara | cámara fija, acercamiento suave, alejamiento suave | locked camera, slow push in, slow pull back |
| Primer segundo | la pupila se contrae, la pupila se dilata | pupil contracts, pupil dilates |

Se usa la primera opción por omisión de cada fila opcional salvo la luz,
que es natural. La segunda mitad invierte el movimiento de la pupila.
La cámara usa un recorte progresivo. Las fibras doradas y el sonido
estéreo de dos segundos en video son fijos. El control de exposición
ajusta el percentil 75 de luminosidad del cuadro inicial a 62, 90 o 122
sobre 255 con margen de 3. Mantiene la curva durante toda la toma.
La comprobación automática no certifica realismo ni cumplimiento del
pedido completo. Revisa el resultado antes de entregarlo.

Si una indicación no está cubierta, conserva la solicitud original,
explica el límite y escribe una nueva escena NEX cuando sea viable.
No descartes una negación para lograr que el plan se acepte.

## Órbita · beta

Consulta [ORBIT.md](ORBIT.md) para tres esferas, encuadre de toda la trayectoria y pruebas de edición.
