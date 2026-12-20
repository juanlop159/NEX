"""Measure stdout and normalized commands on a verified portable delivery (optional tiktoken)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import tiktoken

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('tool',type=Path)
parser.add_argument('delivery',type=Path)
a=parser.parse_args()
receipt=(a.delivery/'result.json').read_bytes()
sha=hashlib.sha256(receipt).hexdigest()
run=subprocess.run([a.tool.resolve(),'--check',a.delivery.resolve(),'--sha',sha],
                   check=True,capture_output=True,text=True,timeout=90)
enc=tiktoken.get_encoding('o200k_base')
if run.stderr or not __debug__:
    raise SystemExit('expected a clean exchange with assertions enabled')
data=json.loads(receipt)
observed=json.loads(run.stdout)
assert observed==dict(cut=data['plan']['cut'],enter=data['plan']['enter'],
                      frames=data['plan']['frames'],unet=0)
def cost(s):
    return len(enc.encode(s))
command='./enlace --check o --sha '+sha
print(json.dumps(dict(encoding=enc.name,version=tiktoken.__version__,sha256=sha,
                      normalized_command=cost(command),reply=cost(run.stdout),
                      exchange=cost(command)+cost(run.stdout),receipt=cost(receipt.decode()),
                      reply_text=run.stdout)))
