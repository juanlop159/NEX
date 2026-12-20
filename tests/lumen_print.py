"""Check the H.264 + FLAC delivery using only a temporary copy of a Lumen kit."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

HERE = Path(__file__).resolve().parents[1]/'tools/lumen'
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
from print_audio import verify


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packets(path):
    # Check payloads and codec configuration packet by packet, independently
    # of the print tool's conversion to a single Annex B stream.
    doc = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_data_hash', 'sha256',
        '-show_entries', 'packet=data_hash:stream=extradata_hash', '-of', 'json', path], timeout=30))
    hashes = [p['data_hash'] for p in doc['packets']]
    assert len(hashes) == 280
    return doc['streams'][0]['extradata_hash'], hashes


def exercise(source, root):
    kit = root/'delivery with spaces'
    kit.mkdir()
    receipt = 'manifest.json' if (source/'manifest.json').exists() else 'delivery.json'
    for name in (receipt, 'film.mp4', 'resonance.wav'):
        assert (source/name).is_file() and not (source/name).is_symlink()
        shutil.copyfile(source/name, kit/name)
    src, mix, movie = kit/'film.mp4', kit/'resonance.wav', kit/'print.mkv'
    manifest = kit/receipt
    before = {p: sha(p) for p in kit.iterdir()}

    def run(*args, error=None):
        files = set(kit.iterdir())
        p = subprocess.run([sys.executable, HERE/'print_audio.py', kit, *args],
                           timeout=90, capture_output=True, text=True, cwd=root)
        assert 'Traceback' not in p.stderr, p.stderr
        if error:
            assert p.returncode and error in p.stderr and not p.stdout, p
            assert files == set(kit.iterdir())
            return
        assert p.returncode == 0 and not p.stderr, p
        return json.loads(p.stdout)

    # Even a dangling link must never cause a write elsewhere.
    movie.symlink_to(root/'outside')
    run(error='print already exists')
    assert not (root/'outside').exists() and movie.is_symlink()
    movie.unlink()
    data = mix.read_bytes()
    changed = data[:-1] + bytes([data[-1] ^ 1])
    mix.write_bytes(changed)
    run(error='changed resonance.wav')
    mix.write_bytes(data)
    saved = manifest.read_bytes()
    bad = json.loads(saved)
    bad['fps'] = 21
    manifest.write_text(json.dumps(bad))
    run(error='unexpected delivery')
    manifest.write_bytes(saved)
    info = run()
    run(error='print already exists')
    assert info == run('--verify')
    assert set(kit.iterdir()) == set(before) | {movie}
    assert info['sha256'] == sha(movie) and info['bytes'] == movie.stat().st_size
    assert info['frames'] == 280 and info['samples'] == 672000
    assert packets(movie) == packets(src)
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-xerror', '-nostdin',
                                   '-i', movie, '-map', '0:a:0', '-f', 's16le', '-'], timeout=30)
    with wave.open(str(mix), 'rb') as w:
        assert w.readframes(672000) == pcm and len(pcm) == 2688000
    assert info['pcm_sha256'] == hashlib.sha256(pcm).hexdigest()

    def reject(name, message, *args):
        wrong = root/(name+'.mkv')
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-n',
                        '-i', movie, *args, wrong], check=True, timeout=30)
        try:
            verify(kit, wrong)
        except ValueError as error:
            assert message in str(error), (name, error)
        else:
            raise AssertionError('accepted '+name)

    altered = root/'altered.wav'
    altered.write_bytes(changed)
    reject('one bit in final pair', 'PCM mismatch', '-i', altered, '-map', '0:v', '-map',
           '1:a', '-c:v', 'copy', '-c:a', 'flac', '-frame_size:a', '4608')
    reject('one extra H.264 message', 'H.264 mismatch', '-map', '0', '-c', 'copy',
           '-bsf:v', 'h264_metadata=sei_user_data=abc00123456789012345678901234567+test')
    for stream in ('audio', 'video'):
        mapping = ['0:v', '1:a'] if stream == 'audio' else ['1:v', '0:a']
        reject(stream+' delayed by 1ms', stream+' clock', '-itsoffset', '0.001', '-i', movie,
               '-map', mapping[0], '-map', mapping[1], '-c', 'copy')
    reject('truncated audio', 'wrong duration', '-af', 'atrim=end_sample=624000',
           '-map', '0', '-c:v', 'copy', '-c:a', 'flac', '-frame_size:a', '4608')
    assert all(sha(path) == original for path, original in before.items())
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kit', type=Path)
    a = parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(exercise(a.kit, Path(tmp)), separators=(',', ':')))
