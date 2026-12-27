"""Score logs with the notebook's own scoring code and print the v2 tables and headline summary.

Usage: python scripts/analyze.py outputs/raw_outputs.jsonl [outputs/raw_outputs_thinking.jsonl ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = json.load(open(ROOT / 'notebooks' / 'Informal_Economy_Gaps.ipynb'))
SOURCES = [''.join(c['source']) for c in NB['cells'] if c['cell_type'] == 'code']
SKIP = ('pip install', 'configs = [', 'df = load_run(RUN_TAG)', 'probe = df', 'Go / no-go',
        'Read failures', 'AutoProcessor', 'torch.cuda', 'Smoke test', 'def ask(', 'v2 = load_run', 'def share(')
REPORT = [s for s in SOURCES if 'v2 = load_run' in s or 'def share(' in s]

g = {'display': lambda x: print(x.to_string() if hasattr(x, 'to_string') else x)}
for s in SOURCES:
    if any(k in s for k in SKIP):
        continue
    exec(s.split('run_items(ITEMS_V2')[0], g)

for path in sys.argv[1:]:
    g['LOG_PATH'] = path
    print('\n########', Path(path).name)
    for s in REPORT:
        exec(s, g)
