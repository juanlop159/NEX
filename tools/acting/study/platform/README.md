# Un giro en el andén

[Video con sonido, 8 s](film.mp4) · [Dirección para asistentes](../../CINE.md) · [Medición de la actuación](latitude.json) · [Control de señal y reflejos](platform.json) · [Auditoría del video](export.json)

Mira el cuadro 79 a los 3.95 segundos. La indicación de alerta coincide con el giro hacia la derecha.

| Con el tiempo original | Con la dirección terminada en `vivo` |
|---|---|
| ![El actor parpadea durante el giro](before.png) | ![La mirada permanece visible durante la alerta](after.png) |

La geometría de los 160 cuadros y los cuatro WAV se mantuvieron. El segundo parpadeo pasó del cuadro 79 al 91. Del cuadro 50 al 60, la región de frente del plano cuadrado entre x 281–305 e y 117–149 pasó de 100 % a 0 % de píxeles con rojo a 255 en PNG. En la decodificación local de esos dos MP4 cuadrados pasó de 63.3 % a 0 %. El MP4 de esta carpeta es el montaje panorámico final. El rostro conserva el mismo tamaño y está desplazado 384 píxeles a la derecha.

La señal roja es una corrección geométrica explícita para un objeto omitido por la generación del escenario. La luz ámbar se mueve con la iluminación del intérprete. Aún se distinguen poco la duda y la calma. Las cejas, la boca y los ojos se mueven casi juntos. Una revisión visual independiente de los dos planos dio 5.5 y 6.5 sobre 10, con seis dimensiones evaluadas. Son notas de oficio sobre una toma, sin estudio con espectadores.

## Procedencia

Actor adulto ficticio de pelo corto oscuro con barba y abrigo de lana, semilla 2654. El personaje, su pose y el escenario salieron de la dirección de texto en NEX con SD 1.5, TAESD y MLX sobre Apple silicon. Sin fotografía de entrada. Se reutilizaron los tres estados verificados del [ensayo de Cine](https://github.com/juanlop159/NEX/commit/955df947afe1c15faf1cd107fb6e8b5c27edbee2) y el montaje del [andén](https://github.com/juanlop159/NEX/commit/c8de4b06cc1926a5fd07f2096d2798b9967bb117). El ensayo usó 58 evaluaciones de U-Net y la nueva actuación cero. La pista es la partitura sintetizada por NEX. No se incluyen los pesos. La imagen sintética de diagnóstico del kit no participó en la generación.

En una copia del código, usa `python3 tests/acting_latitude.py bin/nex-darwin-arm64` para probar la dirección sin modelos. Con ambos rodajes locales del ejemplo, usa `python3 tests/acting_latitude_movie.py ../p/rodaje/toma ../gesto` para la prueba completa. La compresión y la ruta de inferencia afectan a los píxeles exactos. Comprueba las huellas de esta muestra con `shasum -a 256 -c SHA256SUMS` desde este directorio.
