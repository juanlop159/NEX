"""Worker discovery without requiring ML packages. No downloads or network calls."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
from clip_sd15_tokenizer_check import PINNED
from clip_sd15_check import SHA as CLIP
from sd15_spatial_check import SHA as UNET, digest
from taesd_check import SHA as DECODER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nex', type=Path, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument('--weights', type=Path)
    scope.add_argument('--runtime-only', action='store_true',
                       help='check imports and NEX before provisioning any assets')
    parser.add_argument('--backend', choices=['cpu','cuda','metal'], required=True)
    a = parser.parse_args()
    modules = ['numpy'] + (['mlx'] if a.backend == 'metal' else ['torch','safetensors'])
    versions = {}
    errors = []
    for name in modules:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append('missing ' + name)
    missing_import = None
    if not errors:
        try:
            import numpy
            if a.backend == 'metal':
                import mlx.core as mx
                if not mx.metal.is_available():
                    errors.append('Metal unavailable')
            else:
                import torch
                from safetensors.torch import load_file
                if a.backend == 'cuda' and not torch.cuda.is_available():
                    errors.append('CUDA unavailable')
        except ModuleNotFoundError as e:
            missing_import = e.name
            errors.append('missing import ' + (missing_import or 'unknown'))
        except (ImportError, RuntimeError, OSError) as e:
            errors.append(type(e).__name__ + ' loading host libraries')
    assets = {'clip-sd15.safetensors':CLIP, 'sd15-unet.safetensors':UNET,
              'taesd_decoder.safetensors':DECODER, **{'tokenizer/'+k:v for k,v in PINNED.items()}}
    verified = []
    for name, expected in (assets.items() if a.weights else []):
        path = a.weights / name
        if path.is_file() and digest(path) == expected:
            verified.append(name)
        else:
            errors.append('missing or wrong digest ' + name)
    version = None
    try:
        cmd = [str(a.nex.resolve())]
        env = dict(os.environ, NEX_NO_UPDATE='1')
        version = subprocess.check_output(cmd+['version'], text=True, timeout=10, env=env).strip()
        for name in ['sample.nex','detail.nex','../creator_sd15_prompt.nex']:
            source = Path(__file__).resolve().parent / name
            subprocess.run(cmd+['check',str(source)], capture_output=True, timeout=60, env=env, check=True)
    except (OSError, subprocess.SubprocessError):
        errors.append('NEX runtime or source check failed')
    if not __debug__:
        errors.append('do not use Python -O')
    report = dict(backend=a.backend, system=platform.system(), arch=platform.machine(),
                  python=platform.python_version(), nex=version, packages=versions,
                  verified=verified, disk_free_bytes=shutil.disk_usage('.').free,
                  cpu_count=os.cpu_count(), errors=errors, missing_import=missing_import,
                  scope='runtime' if a.runtime_only else 'full',
                  preflight_passed=not a.runtime_only and not errors)
    for key, name in [('cgroup_memory_limit','memory.max'), ('cgroup_cpu_limit','cpu.max')]:
        limit = Path('/sys/fs/cgroup') / name
        if limit.is_file():
            report[key] = limit.read_text().strip()
    print(json.dumps(report, indent=2))
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
