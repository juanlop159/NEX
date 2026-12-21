"""Compare two CLI requests only, after requiring identical plans."""
import json
import shlex
import subprocess

import tiktoken

short = './orilla Eli muelle -r actor -n6 -m112 -o clip'
full = ("./orilla 'adult man with short dark brown hair, short beard, charcoal wool coat' "
        "muelle --seed 2654 --scene-seed 8143 --side -1 --reuse actor --luna --cuello --giro 6 --metal 112 --out clip")
plans, rows = [], []
enc = tiktoken.get_encoding('o200k_base')
for line, suffix in ((short, 3), (full, 4)):
    plans.append(json.loads(subprocess.check_output(shlex.split(line)[:-suffix], timeout=30)))
    rows.append(dict(command=line, tokens=len(enc.encode(line))))
assert plans[0] == plans[1] and plans[0]['unet'] == 112
print(json.dumps(dict(encoding=enc.name, tiktoken=tiktoken.__version__, plan=plans[0],
                      short=rows[0], expanded=rows[1], equal=True), indent=2))
