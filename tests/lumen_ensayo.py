"""Check timing, exact stereo samples and raw frame agreement for an actual rehearsal."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import wave

from PIL import Image


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(out):
    summary = json.loads((out/'ensayo.json').read_bytes())
    k = summary['focus']
    assert summary['version'] == 'nex-ensayo/1' and 10 <= k <= 269
    cues = {'escena':'escena','media':f'camara@{k-2}-{k+10}','camara':f'camara@{k-10}-{k+10}'}
    assert set(summary['variants']) == set(cues)
    hashes = {}
    for name, cue in cues.items():
        job = out/name
        raw = (job/'receipt.json').read_bytes()
        assert summary['variants'][name] == dict(mirada=cue,receipt=sha(raw))
        doc = json.loads(raw)
        assert doc['source'] == summary['source'] and doc['unet'] == 0
        assert (doc['focus'],doc['first'],doc['stop']) == (k,k-10,k+11)
        assert set(doc['files']) == {'focus.png','mix.wav','clip.mp4'}
        for f,digest in doc['files'].items():
            assert sha((job/f).read_bytes()) == digest
        assert doc['files']['mix.wav'] == summary['mix']
        with wave.open(str(job/'mix.wav'),'rb') as w:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes()) == (2,2,48000,50400)
            expected = w.readframes(50400)
        pcm = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-protocol_whitelist','file',
            '-f','mov','-i',job/'clip.mp4','-map','0:a:0','-f','s16le','pipe:1'],timeout=30)
        assert pcm == expected and len(pcm)==201600
        hashes[name] = doc['rgb']
        assert set(doc['rgb']) == {str(i) for i in range(k-10,k+11)}
        with Image.open(job/'focus.png') as im:
            assert im.mode=='RGB' and im.size==(704,396) and sha(im.tobytes())==doc['rgb'][str(k)]
    # Delaying only the entry gives 9 base frames, three transition frames
    # and nine frames identical to the early look (including its release).
    a,b,c = (hashes[n] for n in cues)
    for i in range(k-10,k-1):
        assert a[str(i)]==b[str(i)]
    for i in range(k+2,k+11):
        assert b[str(i)]==c[str(i)]
    assert len({r[str(k)] for r in (a,b,c)})==3
    return dict(first=k-10,focus=k,last=k+10,shared=18,samples=50400)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    print(json.dumps(inspect(p.parse_args().folder),separators=(',',':')))
