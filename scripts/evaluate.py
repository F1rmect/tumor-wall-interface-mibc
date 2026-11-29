"""Evaluate the out-of-fold predictions -> evaluation.json

Discrimination, size subgroups, variants and branches, sequences withheld and zones removed at inference, and decision
curves. Variants and conditions that were not predicted are left out.
"""
import argparse
from pathlib import Path

import _path
from mibc.common import load_config, save_json
from mibc.evaluate import Evaluation

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1], help='the first seed is the reference model')
    ap.add_argument('--config', type=Path)
    args = ap.parse_args()
    result = Evaluation(args.work, load_config(args.config), args.seeds).run()
    save_json(args.work/'evaluation.json', result)
    for group, r in result.items():
        if group == 'centers':
            continue
        print(f"{group}: n = {r['n']}, MIBC = {r['mibc']}")
        for name, d in r['discrimination'].items():
            p = f"p = {d['p_vs_proposed']:.3g}" if 'p_vs_proposed' in d else ''
            rates = '  '.join(f"{k} {a}/{b}" for k, (a, b) in ((k, d[k]) for k in
                              ('sensitivity', 'specificity', 'accuracy') if k in d))
            print(f"  {name:18s} AUC {d['auc']:.3f} ({d['ci95'][0]:.3f}-{d['ci95'][1]:.3f})  {p:12s} {rates}")
