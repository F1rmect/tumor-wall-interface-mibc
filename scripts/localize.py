"""Train the localizer of one fold and write the tumor-centered T2WI views and zones of all patients."""
import argparse
from pathlib import Path

import numpy as np

import _path
from mibc import localizer
from mibc.common import case_name, load_config, read_json, read_manifest, save_npz
from mibc.views import make_views, proposal_boxes
from mibc.zones import make_zones


def one_case(work, fold, index, probability, cfg):
    """Views and zones of one patient from the tumor probability on the native T2WI grid."""
    name = case_name(index)
    native = np.load(work/f'native_t2/{name}.npy').astype(np.float32)
    t2, geometry = read_json(work/f'native_t2/{name}.json'), read_json(work/f'images/{name}.json')
    boxes = proposal_boxes(probability, t2['spacing_xyz'], cfg['localizer'])
    with np.load(work/f'images/{name}.npz') as z:
        views, used = make_views(native, z['T2'], boxes, t2['spacing_xyz'], cfg['views'])
    zones = make_zones(probability, t2, geometry, used, cfg['zones'], cfg['localizer']['mask_probability'],
                       cfg['frame_size'], cfg['grid_size'])
    save_npz(work/f'views_{fold}/{name}.npz', views=views)
    save_npz(work/f'zones_{fold}/{name}.npz', **zones)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--config', type=Path)
    args = ap.parse_args()
    cfg, rows = load_config(args.config), read_manifest(args.work)
    split = read_json(args.work/'splits.json')[args.fold]
    fit_public = [i for i in split['fit'] if rows[i]['public']]
    assert not set(fit_public) & set(split['test'])
    localizer.prepare(args.work, rows, fit_public, args.fold, cfg)
    print(localizer.train(args.work, fit_public, args.fold, cfg))
    from mibc.localizer import LocalizerPredictor
    predict = LocalizerPredictor(args.work, args.fold, cfg)
    for row in rows:
        name = case_name(row['index'])
        native = np.load(args.work/f'native_t2/{name}.npy').astype(np.float32)
        probability = predict(native, read_json(args.work/f'native_t2/{name}.json'), name)
        one_case(args.work, args.fold, row['index'], probability, cfg)
