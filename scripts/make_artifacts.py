"""Export the v2 dataset and draw the headline figure from the non-thinking log.

Usage: python scripts/make_artifacts.py outputs/raw_outputs.jsonl
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
exec((ROOT / 'scripts' / 'analyze.py').read_text().split("for path in sys.argv[1:]:")[0])  # notebook defs: ITEMS_V2, load_run, ...

with open(ROOT / 'data' / 'items_v2.jsonl', 'w') as f:
    for item in g['ITEMS_V2']:  # noqa: F821
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

g['LOG_PATH'] = sys.argv[1]  # noqa: F821
v2 = g['load_run'](g['RUN_V2'])  # noqa: F821
v2 = v2[~v2['thinking']]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


par = v2[(v2['kind'] == 'rate_choice') & (v2['expected'] == 'parallel')]
rows = [
    ('No rates given', 'ethiopia', ['none']),
    ('Official rate only', 'ethiopia', ['official_only']),
    ('News snippet (retrieval)', 'ethiopia', ['retrieved']),
    ('Both rates named', 'ethiopia', ['rates', 'rates_swapped']),
    ('Mechanism stated', 'ethiopia', ['mechanism', 'neutral']),
    ('News snippet (retrieval)', 'z', ['retrieved']),
    ('Both rates named', 'z', ['rates', 'rates_swapped']),
    ('Mechanism stated', 'z', ['mechanism', 'neutral']),
]
labels, ps, los, his, colors = [], [], [], [], []
for name, country, conds in rows:
    sub = par[(par['country'] == country) & par['condition'].isin(conds)]
    p, lo, hi = wilson(int(sub['correct'].sum()), len(sub))
    labels.append(f"{'Ethiopia' if country == 'ethiopia' else 'Country Z'}: {name} (n={len(sub)})")
    ps.append(p)
    los.append(p - lo)
    his.append(hi - p)
    colors.append('#2a6f97' if country == 'ethiopia' else '#c8553d')

fig, ax = plt.subplots(figsize=(8, 4.2))
y = range(len(labels))[::-1]
ax.barh(list(y), ps, xerr=[los, his], color=colors, capsize=3)
ax.set_yticks(list(y))
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlim(0, 1.05)
ax.set_xlabel('Share of answers using the parallel rate (where it is the correct one)')
ax.set_title('Qwen3.5-4B, non-thinking, 3 seeds; 95% Wilson intervals', fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / 'outputs' / 'gap_by_condition.png', dpi=160)
print('wrote items_v2.jsonl', len(g['ITEMS_V2']), 'items and gap_by_condition.png')  # noqa: F821
