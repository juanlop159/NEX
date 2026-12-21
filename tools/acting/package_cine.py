#!/usr/bin/env python3
"""Build a deterministic Cine beta, or verify an extracted kit with just Python.

The manifest checks local integrity. Verify the archive against a trusted
external digest BEFORE running any executable, including this verifier.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'nex-cine-kit/1'
TARGETS = ('darwin-arm64', 'linux-amd64', 'linux-arm64')
COMMANDS = set('faro vigia orilla dupla enlace accion viaje actua matiz cine rueda dirige ajusta retrato nocturno encuadre plano entrega'.split())

# Enumerate the runtime, including files read by source fingerprints. A new
# study, private local asset or checkpoint must never enter a kit by glob.
FILES = {
    '': 'LICENSE NOTICE art/sketch/font.nex tools/creator_sd15_prompt.nex tools/beacon/cast.json',
    'tools/lumen': 'portrait.nex registration.nex',
    'tools/acting': '''
        CINE.md package_cine.py splice.nex splice.py meter.nex delivery.py shutter.nex shutter.py bounce.nex bounce.py aperture.nex release_lips.nex counterpose.py contact.py checkpoints.py cloth.nex cloth.py dial.nex dial.py direct.nex
        eyelid.py fiber.nex fiber.py framing.nex gesture.nex gesture.py glints.py inertia.nex cascade.nex iris.nex light.nex
        panorama.nex panorama.py platform_light.nex platform_light.py stage_light.nex stage_light.py journey.nex journey.py coast.nex coast.py ambient.nex ambient.py finish.py finish.nex performance.py registration.py revise.nex transport.py wide_export.py
        measurements/iris_edges/subject.png measurements/iris_edges/origin.json''',
    'tools/casting': '''
        backdrop.py casting_prompt.py contour.nex contour.py fit.nex fit.py focus.nex focus.py
        optics.py production.py sample.json shoot.py stages.py take.py''',
    'tools/soundstage': 'camera.py direct.nex direction.py film.py platform.json rain.nex sound.nex train.json',
    'tools/neural': '''
        penumbra.py penumbra_camera.nex penumbra_light.nex penumbra_fold.nex penumbra_zoom.py penumbra_zoom.nex
        faceta_detail.py faceta.nex faceta_plate.nex faceta_rim.py faceta_rim.nex
        vigia_bank.py vigia_motion.py vigia_replay.py vigia_film.py vigia_clock.nex vigia_jaw.nex vigia_direction.nex vigia_light.nex
        dupla.nex dupla_light.nex dupla.py orilla.nex orilla_clock.nex orilla_film.py orilla_moon.nex
        orilla_moon.py orilla_neck.py orilla_scene.py orilla_state.py
        acuity.py articulation.py attention.nex attention.py breeze.nex chord.py continuity.nex
        continuity_take.py depth_keys.py depth_take.py detail.nex digit.nex digit.py eyepose.py
        features.py flow.py fusion.json fusion.nex head.nex head_turn.py joint.nex latent_mix.json
        latent_mix.py layers.nex layers.py lens.nex motion.py nocturne.nex nocturne.py
        nocturne_take.py parallax.py pin.py portrait_cast.py portrait_take.py pose.py probe.py
        recast.py render.py sample.nex sd15_mlx.py sd15_torch.py surface.nex surface.py temporal.nex
        train_latent.py weather.py worker.py performances/arrival.json performances/passage.json
        portraits/sol-1721.json portraits/sol-lids.json portraits/sol-rig.json portraits/sol-style.json
        scenes/sol-midnight.json''',
    'tests': '''
        neural_penumbra.py neural_penumbra_blink.py neural_penumbra_pair.py neural_penumbra_recovery.py
        neural_faceta_isolation.py neural_faceta_photometry.py neural_faceta_sampling.py neural_faceta_rim.py neural_faceta_texture.py neural_faceta_session.py
        neural_vigia_delivery.py neural_vigia_motion.py neural_vigia_replay.py
        neural_vigia_fields.py neural_vigia_cues.py neural_vigia_light.py
        acting_iris_plate.py sd15_prompt_input.py clip_sd15_tokenizer_check.py clip_sd15_check.py
        sd15_spatial_check.py taesd_check.py''',
}


def select(tracked):
    files = COMMANDS | {str(Path(d)/p) for d, names in FILES.items() for p in names.split()}
    files.update(p for p in tracked if re.fullmatch(r'lib/[A-Za-z0-9_-]+\.nex', p))
    files.update(('lib/score.nex', 'lib/music.nex', 'lib/json.nex', 'lib/score_render.nex'))
    missing = files - tracked
    if missing:
        raise ValueError('missing tracked source: ' + min(missing))
    return files


def architecture(data):
    # Only the little-endian, 64-bit executable formats produced by Go.
    if len(data) >= 64:
        if data[:4] == b'\xcf\xfa\xed\xfe' and struct.unpack_from('<I4xI', data, 4) == (0x0100000c, 2):
            return 'darwin-arm64'
        if data[:7] == b'\x7fELF\x02\x01\x01':
            kind, machine = struct.unpack_from('<HH', data, 16)
            if kind in (2, 3) and machine in (62, 183):
                return {62:'linux-amd64', 183:'linux-arm64'}[machine]
    raise ValueError('unsupported executable format')


def regular(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f'not a regular file: {path.name}')
    for folder in path.parents:
        if folder.is_symlink():
            raise ValueError(f'linked directory: {folder.name}')
        if folder == ROOT:
            break
    return path.read_bytes()


def collect(names, target, *, checking=False):
    binary = 'bin/nex-' + target
    payload, files = {}, {}
    for name in sorted(names | {binary}):
        path = ROOT/name
        data = regular(path)
        mode = 0o755 if name in COMMANDS or name == binary else 0o644
        if checking and stat.S_IMODE(path.stat().st_mode) != mode:
            raise ValueError(f'wrong permissions: {name}')
        if name == binary and (architecture(data) != target or not os.access(path, os.X_OK)):
            raise ValueError('wrong executable target or permissions')
        files[name] = dict(mode=mode, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        payload[name] = data
    return payload, files


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def verify():
    raw = regular(ROOT/'manifest.json')
    manifest = json.loads(raw)
    target = manifest['target']
    if (manifest['version'] != VERSION or target not in TARGETS or
            type(manifest['dirty']) != bool or not re.fullmatch(r'[a-f0-9]{40}', manifest['commit']) or
            stat.S_IMODE((ROOT/'manifest.json').stat().st_mode) != 0o644):
        raise ValueError('invalid kit manifest')
    # Derive paths from disk, never open a filename supplied by the manifest.
    disk = set()
    for path in ROOT.rglob('*'):
        if path.is_symlink():
            raise ValueError(f'linked path: {path.name}')
        if not path.is_dir():
            disk.add(str(path.relative_to(ROOT)))
    _, actual = collect(select(disk), target, checking=True)
    if disk != set(actual) | {'manifest.json'} or raw != encode(dict(manifest, files=actual)):
        raise ValueError('file inventory or contents changed')
    return manifest


def package(target, output):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT)

    names = select(set(os.fsdecode(git('ls-files', '-z')).split('\0')))
    # Include staged edits in development but reject unstaged runtime files.
    git('diff', '--quiet', '--', *sorted(names))
    commit = git('rev-parse', 'HEAD').decode().strip()
    dirty = bool(git('status', '--porcelain', '--untracked-files=no'))
    payload, files = collect(names, target)
    manifest = dict(version=VERSION, target=target, commit=commit, dirty=dirty, files=files)
    payload['manifest.json'] = encode(manifest)
    with output.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w', format=tarfile.USTAR_FORMAT) as tar:
            for name, data in sorted(payload.items()):
                info = tarfile.TarInfo('nex/' + name)
                info.size = len(data)
                info.mode = files[name]['mode'] if name in files else 0o644
                tar.addfile(info, io.BytesIO(data))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--target', choices=TARGETS)
    parser.add_argument('-o', '--out', type=Path)
    args = parser.parse_args()
    if args.verify and (args.target or args.out) or not args.verify and not (args.target and args.out):
        parser.error('use --verify or --target PLATFORM -o FILE')
    try:
        m = verify() if args.verify else package(args.target, args.out)
        info = dict(target=m['target'], commit=m['commit'], dirty=m['dirty'], files=len(m['files']))
        if args.out:
            info.update(bytes=args.out.stat().st_size, sha256=hashlib.sha256(args.out.read_bytes()).hexdigest())
        print(json.dumps(info, separators=(',', ':')))
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
