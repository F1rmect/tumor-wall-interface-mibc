"""Patient-level folds and the normalized 224 x 224 frames of every sequence -> splits.json, images/, native_t2/,
targets/"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import _path
from mibc import SEQUENCES
from mibc.common import case_name, load_config, read_manifest, save_json, save_npz
from mibc.splits import make_splits


def prepare_one(row, work, cfg):
    import SimpleITK as sitk
    from mibc.preprocess import prepare_images, training_target
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    name = case_name(row['index'])
    volumes = {s: sitk.ReadImage(row[s], sitk.sitkFloat32) for s in SEQUENCES if row.get(s)}
    frames, geometry, native_t2, references = prepare_images(volumes, cfg['frame_size'], cfg['n4_iterations'])
    save_npz(work/f'images/{name}.npz', **frames)
    save_json(work/f'images/{name}.json', geometry)
    (work/'native_t2').mkdir(exist_ok=True)
    np.save(work/f'native_t2/{name}.npy', native_t2)
    save_json(work/f'native_t2/{name}.json', geometry['T2'])
    if row['public']:
        masks = [sitk.ReadImage(p.strip()) for p in row['masks'].split(';')]
        target = training_target(masks, volumes['T2'], references['T2'], cfg['grid_size'])
        save_npz(work/f'targets/{name}.npz', mask=target)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    cfg, rows = load_config(args.config), read_manifest(args.work)
    splits = make_splits(rows, cfg['folds'], cfg['split_seed'])
    save_json(args.work/'splits.json', splits)
    for s in splits:
        print(f"fold {s['fold']}: {len(s['fit'])} training and {len(s['test'])} test patients")
    with ProcessPoolExecutor(args.workers) as pool:
        for k, _ in enumerate(pool.map(partial(prepare_one, work=args.work, cfg=cfg), rows), 1):
            if k % 25 == 0 or k == len(rows):
                print(f'{k}/{len(rows)}', flush=True)
