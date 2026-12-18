# NEX portable • instrucciones para agentes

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
