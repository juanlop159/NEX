"""Extract the exact stereo mix for a half-open interval of Lumen frames."""
import os
from pathlib import Path
import subprocess
import tempfile
import wave


PROGRAM = Path(__file__).resolve().with_suffix('.nex')


def extract(nex: Path, src: Path, path: Path, first: int, stop: int, mode='run') -> None:
    """Publish a new PCM16 WAV after checking NEX's output against the original mix."""
    if type(first) is not int or type(stop) is not int or not 0 <= first < stop <= 280:
        raise ValueError('invalid frame interval')
    if mode not in ('run', 'interpret'):
        raise ValueError('invalid NEX mode')
    if src.is_symlink() or not src.is_file():
        raise ValueError('invalid mix')
    if os.path.lexists(path):
        raise FileExistsError(path)
    count = (stop - first) * 2400
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        stage = Path(folder)
        # NEX arg() is numeric. Pass the path as raw bytes without shell parsing.
        (stage / 'source.path').write_bytes(os.fsencode(src.resolve(strict=True)))
        subprocess.run([nex.resolve(strict=True), mode, PROGRAM, str(first), str(stop)],
                       cwd=stage, env=dict(os.environ, NEX_NO_UPDATE='1'), check=True,
                       capture_output=True, timeout=20)
        clip = stage / 'clip.wav'
        with wave.open(str(src), 'rb') as mix, wave.open(str(clip), 'rb') as part:
            if (mix.getparams()[:4] != (2, 2, 48000, 672000) or
                    part.getparams()[:4] != (2, 2, 48000, count) or
                    clip.stat().st_size != 44 + 4 * count):
                raise ValueError('wrong preview audio format')
            mix.setpos(first * 2400)
            pcm = part.readframes(count)
            if len(pcm) != 4 * count or mix.readframes(count) != pcm:
                raise ValueError('preview PCM mismatch')
        # Link on the same filesystem so concurrent writers cannot replace a clip.
        os.link(clip, path)
