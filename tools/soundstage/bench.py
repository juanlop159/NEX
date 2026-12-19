"""Summarise all steady-state iterations. The first call per process is warm-up."""
import json
import statistics
import sys
from pathlib import Path


def timing(root):
    result = {}
    for kind in ('serial','bus','rust','fused'):
        groups = [[float(x)*1000 for x in (root/(kind+str(i))).read_text().splitlines()]
                  for i in range(1,7)]
        assert all(len(g)==(4 if kind=='serial' else 11) for g in groups)
        samples = [x for g in groups for x in g[1:]]
        result[kind] = dict(count=len(samples),median_ms=statistics.median(samples),
                            min_ms=min(samples),max_ms=max(samples),runs_ms=groups)
    return result


if __name__=='__main__':
    print(json.dumps(timing(Path(sys.argv[1])),indent=2))
