"""Handcrafted radiomics features and tumor size of every patient, then the components of every fold ->
radiomics/features.npz, tabular/<set>_fold_<k>.npz"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import _path
from mibc import SEQUENCES
from mibc.common import case_name, load_config, read_json, read_manifest, save_npz
from mibc.radiomics import FEATURE_NAMES
from mibc.tabular import fit_transform_fold, t2_only_columns


def extract_one(row, work, cfg):
    import SimpleITK as sitk
    from mibc.radiomics import extract
    from mibc.roi import full_field_roi, physical_roi
    from mibc.size import tumor_size
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    r = cfg['radiomics']
    masks = [sitk.ReadImage(p.strip()) for p in row['masks'].split(';')]
    if row['public']:
        t2 = sitk.ReadImage(row['T2'], sitk.sitkFloat32)
        case = full_field_roi(t2, masks, tuple(r['full_field_shape']), cfg['n4_iterations'])
    else:
        volumes = {s: sitk.ReadImage(row[s], sitk.sitkFloat32) for s in SEQUENCES if row.get(s)}
        union = masks[0] > 0
        for m in masks[1:]:
            union = union | (m > 0)
        case = physical_roi(volumes, union, tuple(r['roi_shape']))
    wall = work/f"radiomics/wall/{case_name(row['index'])}.npz"
    if wall.exists():
        with np.load(wall) as z:
            case['wall'] = {k: z[k] for k in z.files}
    size = tumor_size(case['mask'], case['spacing_zyx'])
    return extract(case, r['minimum_coverage']), size['max_axial_diameter_mm'], size['volume_ml']


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--config', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    cfg, rows = load_config(args.config), read_manifest(args.work)
    with ProcessPoolExecutor(args.workers) as pool:
        out = list(pool.map(partial(extract_one, work=args.work, cfg=cfg), rows))
    save_npz(args.work/'radiomics/features.npz', X=np.stack([o[0] for o in out]), names=np.array(FEATURE_NAMES),
             max_axial_diameter_mm=np.array([o[1] for o in out]), volume_ml=np.array([o[2] for o in out]))
    with np.load(args.work/'radiomics/features.npz') as z:
        X, names = z['X'], [str(n) for n in z['names']]
    for feature_set, data in (('all', X), ('t2', X[:, t2_only_columns(names)])):
        for split in read_json(args.work/'splits.json'):
            fit = np.array(split['fit'])
            transform = fit_transform_fold(data, fit, cfg['radiomics']['components'])
            save_npz(args.work/f"tabular/{feature_set}_fold_{split['fold']}.npz", X64=transform(data), fit_indices=fit)
