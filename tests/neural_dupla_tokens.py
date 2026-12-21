"""Optional o200k_base count of equivalent successful Eli CLI exchanges."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shlex

import tiktoken

from neural_dupla_audit import check

SCENE = 'direct gaze on a dark harbor at night, blue moonlight, warm lights on the pier'
ACTOR = 'adult man with short dark brown hair, short beard, charcoal wool coat'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex', type=Path)
    p.add_argument('worker', type=Path)
    p.add_argument('compact', type=Path)
    p.add_argument('worker_log', type=Path)
    p.add_argument('compact_log', type=Path)
    a = p.parse_args()
    records = []
    for folder in [a.worker, a.compact]:
        check(folder, a.nex.resolve())
        records.append(json.loads((folder/'dupla.json').read_bytes()))
    first, second = records
    for key in first.keys()-{'trace', 'seconds', 'rss_bytes', 'host'}:
        assert first[key] == second[key], key
    for u, v in zip(first['trace'], second['trace']):
        assert u['states'] == v['states']
    assert first['unet'] == 34 and first['backend'] == 'metal' and first['side'] == -1
    assert [q['seed'] for q in first['jobs']] == [2654, 8143]
    assert ACTOR in first['jobs'][0]['prompt'] and SCENE in first['jobs'][1]['prompt']
    enc = tiktoken.get_encoding('o200k_base')
    def exchange(command, log, count):
        assert not log.with_suffix('.err').read_bytes()
        reply = log.read_text()
        assert len(reply.splitlines()) == count
        x, y = len(enc.encode(command)), len(enc.encode(reply))
        return dict(command=command, sent=x, received=y, total=x+y)
    # Same normalized destination. Neither a machine-specific path nor a
    # process scheduling prefix is part of the assistant interface.
    cmd = ('python3 -B tools/neural/dupla.py --nex bin/nex-darwin-arm64 --backend metal '
           '--weights ~/nex-sd15-pesos '+shlex.quote(ACTOR)+' '+shlex.quote(SCENE)+
           ' --seeds 2654 8143 --out shot --side -1')
    long = exchange(cmd, a.worker_log, 21)
    short = exchange('./dupla Eli muelle -m34 -o shot', a.compact_log, 1)
    print(json.dumps(dict(encoding=enc.name, tiktoken=version('tiktoken'), equivalent=first['images'],
                          worker=long, compact=short,
                          percent_less={key: round((1-short[key]/long[key])*100, 2)
                                        for key in ('sent', 'received', 'total')}), indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
