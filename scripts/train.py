"""Train one fold and predict its test patients -> runs/<variant>/seed<s>/fold_<k>/predictions.json

By default the complete input is used; the proposed model can also be predicted with sequences withheld at inference
and with zones removed at inference.
"""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

import _path
from mibc import VARIANTS
from mibc.common import load_config, read_json, read_manifest, run_dir, save_json
from mibc.network import imagenet_state
from mibc.tabular import fit_transform_fold, withhold
from mibc.train import load_model, predict_fold, train_fold

SCENARIOS = {'minus_T1': ['T1'], 'minus_DWI': ['DWI'], 'minus_ADC': ['ADC'], 'minus_DWI_ADC': ['DWI', 'ADC'],
             'minus_all_but_T2': ['DWI', 'ADC', 'T1']}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--variant', choices=VARIANTS, default='proposed')
    ap.add_argument('--weights', type=Path, help='ConvNeXt-Tiny ImageNet weights (default: download from torchvision)')
    ap.add_argument('--withhold', action='store_true', help='also predict with sequences withheld')
    ap.add_argument('--zones', action='store_true', help='also zone removal')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--config', type=Path)
    args = ap.parse_args()
    cfg, rows = load_config(args.config), read_manifest(args.work)
    split = read_json(args.work/'splits.json')[args.fold]
    train_fold(args.work, rows, split, args.seed, cfg, args.device, imagenet_state(args.weights), args.variant,
               log=lambda r: print(r, flush=True))
    model, ckpt = load_model(args.work, args.variant, args.seed, args.fold, cfg, args.device)
    assert ckpt['fit_indices'] == split['fit'] and not set(split['fit']) & set(split['test'])
    predict = partial(predict_fold, model, args.work, rows, fold=args.fold, clinical=ckpt['clinical'], cfg=cfg,
                      device=args.device, variant=args.variant)
    out = {'full': predict(split['test'])}
    if args.withhold and args.variant == 'proposed':
        with np.load(args.work/'radiomics/features.npz') as z:
            X, names = z['X'], [str(n) for n in z['names']]
        transform = fit_transform_fold(X, np.array(split['fit']), cfg['radiomics']['components'])
        test = [i for i in split['test'] if not rows[i]['public']]
        for name, dropped in SCENARIOS.items():
            out[name] = predict(test, withheld=dropped, tabular=transform(withhold(X, names, dropped)))
    if args.zones and args.variant == 'proposed':
        zones = cfg['zones']['names']
        for j, name in enumerate(zones):
            out[f'without_{name}'] = predict(split['test'], zones_removed=[j])
        out['without_zones'] = predict(split['test'], zones_removed=list(range(len(zones))))
    save_json(run_dir(args.work, args.variant, args.seed, args.fold)/'predictions.json', out)
