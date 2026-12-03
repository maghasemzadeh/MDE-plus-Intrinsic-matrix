#!/usr/bin/env python3
"""Tables from tools/multidomain/spurious_probe.py outputs.

  python tools/multidomain/summarize_spurious.py results/spurious md1_P md1_C md1_C0 [...]

Per model: systematic scale shift (x) of every intervention on every test set,
then a model-level score per cue family: mean |log scale shift| over sets
(in %, 0 = invariant) and the mean AbsRel change.
"""
import json
import os
import sys

import numpy as np

FAMILIES = {
    'compression': ['jpeg95', 'jpeg75', 'jpeg40'],
    'colour/exposure': ['gray', 'gamma0.6', 'gamma1.6', 'warm', 'cool'],
    'sharpness/noise': ['blur', 'noise', 'half'],
    'mirror': ['hflip'],
    'aspect ratio': ['aspect'],
    'vertical position': ['win_top', 'win_bot'],  # relative to win_mid
    'declared pixel count': ['vres0.5', 'vres2'],
    'network input size': ['in392', 'in686'],
}


def load(root, run):
    return json.load(open(os.path.join(root, run, 'summary.json')))['results']


def shift(res, ds, n):
    iv = res[ds]['iv']
    if n not in iv:
        return None
    s = np.log(iv[n]['scale_shift'])
    if n in ('win_top', 'win_bot') and 'win_mid' in iv:
        s -= np.log(iv['win_mid']['scale_shift'])
    return s


def main():
    root, runs = sys.argv[1], sys.argv[2:]
    allres = {r: load(root, r) for r in runs}
    for r, res in allres.items():
        names = []
        for ds in res:
            names += [n for n in res[ds]['iv'] if n not in names]
        print(f"\n## {r}: scale shift per intervention (x1.00 = invariant)\n")
        print('| intervention | ' + ' | '.join(res) + ' |')
        print('|---|' + '---:|' * len(res))
        print('| clean AbsRel | ' + ' | '.join(f"{res[d]['abs_rel_clean']:.3f}" for d in res) + ' |')
        for n in names:
            print(f'| {n} | ' + ' | '.join(
                f"x{res[d]['iv'][n]['scale_shift']:.2f}" if n in res[d]['iv'] else '-' for d in res) + ' |')
    print('\n## Cue families: mean |scale shift| in % over test sets and interventions '
          '(mean AbsRel change in brackets)\n')
    print('| cue | ' + ' | '.join(runs) + ' |')
    print('|---|' + '---:|' * len(runs))
    for fam, ivs in FAMILIES.items():
        cells = []
        for r in runs:
            res = allres[r]
            s = [shift(res, d, n) for d in res for n in ivs]
            s = [abs(x) for x in s if x is not None]
            da = [res[d]['iv'][n]['abs_rel'] - res[d]['iv'][n]['abs_rel_ref']
                  for d in res for n in ivs if n in res[d]['iv']]
            cells.append(f"{100 * (np.exp(np.mean(s)) - 1):.1f} ({np.mean(da):+.3f})" if s else '-')
        print(f'| {fam} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
