import importlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.ndimage import gaussian_filter
from torchvision.models import convnext_tiny

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from mibc import SEQUENCES, VARIANTS
from mibc.common import (case_name, load_config, read_json, read_manifest, run_dir, save_json,
                         save_npz)
from mibc.evaluate import Evaluation
from mibc.network import TumorWallNet
from mibc.radiomics import FEATURE_NAMES
from mibc.splits import make_splits
from mibc.tabular import fit_transform_fold, t2_only_columns, withhold
from mibc.train import load_model, predict_fold, train_fold

PATIENTS, FOLDS = 24, 2


def write_image(array, spacing, path):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin([-spacing[0]*array.shape[2]/2, -spacing[1]*array.shape[1]/2, 0.])
    sitk.WriteImage(image, str(path))


def synthetic_patient(folder, rng, public, y, missing):
    folder.mkdir(parents=True)
    spacing, shape = (1.5, 1.5, 4.), (6, 64, 64)
    z, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    bladder = ((yy-30)/16)**2+((xx-32)/18)**2+((z-2.5)/4)**2 < 1
    radius = (5 if y else 3)+rng.uniform(0, 2)
    tumor = ((yy-44)/radius)**2+((xx-32)/radius)**2+((z-2.5)/2)**2 < 1
    paths = {s: '' for s in SEQUENCES}
    for s in (('T2',) if public else SEQUENCES):
        if s in missing:
            continue
        a = 100+20*rng.standard_normal(shape)+(300 if s == 'T2' else 60)*bladder+(120 if s == 'DWI' else -40)*tumor
        paths[s] = folder/f'{s}.nii.gz'
        write_image(gaussian_filter(np.clip(a, 1, None), .7).astype(np.float32), spacing, paths[s])
    write_image(tumor.astype(np.uint8), spacing, folder/'mask.nii.gz')
    return paths, folder/'mask.nii.gz'


def make_data(work, rng):
    lines = ['index,cohort,public,center,y,age,sex,T2,DWI,ADC,T1,masks']
    for i in range(PATIENTS):
        public, y = int(i >= PATIENTS//2), i % 2
        missing = ('ADC',) if i == 3 else ()
        paths, mask = synthetic_patient(work/f'data/{i:03d}', rng, public, y, missing)
        age = '' if i == 5 else 50+i
        lines.append(','.join(map(str, [i, 'siteB' if public else 'siteA', public, 'center1' if public else '', y,
                                        age, i % 2, *(paths[s] for s in SEQUENCES), mask])))
    (work/'manifest.csv').write_text('\n'.join(lines)+'\n')


def small_config():
    cfg = load_config()
    cfg['folds'], cfg['radiomics']['components'], cfg['train']['loader_workers'] = FOLDS, 8, 0
    cfg['evaluation'].update(bootstrap_replicates=50, size_cutoff_mm=14, secondary_cutoffs_mm=[12, 18])
    return cfg


def run(work):
    cfg, rng = small_config(), np.random.default_rng(0)
    make_data(work, rng)
    rows = read_manifest(work)
    splits = make_splits(rows, FOLDS, cfg['split_seed'])
    save_json(work/'splits.json', splits)
    assert sorted(i for s in splits for i in s['test']) == list(range(PATIENTS))

    prepare = importlib.import_module('prepare').prepare_one
    one_case = importlib.import_module('localize').one_case
    extract = importlib.import_module('features').extract_one
    for row in rows:
        prepare(row, work, cfg)
        name = case_name(row['index'])
        probability = sitk.GetArrayFromImage(sitk.ReadImage(row['masks'])).astype(np.float32)
        probability = np.clip(gaussian_filter(probability, .6)*1.3, 0, 1)
        for k in range(FOLDS):
            one_case(work, k, row['index'], probability, cfg)
        with np.load(work/f'images/{name}.npz') as z, np.load(work/f'zones_0/{name}.npz') as zones:
            assert set(z.files) == {s for s in SEQUENCES if row[s]} and z['T2'].shape == (6, 224, 224)
            assert 0 <= z['T2'].min() and z['T2'].max() <= 1
            assert zones['global_T2'].shape == (6, 3, 28, 28) and zones['local'].shape == (6, 2, 3, 28, 28)
            assert zones['global_T2'].sum() > 0 and zones['global_T2'].sum(1).max() <= 1+1e-3
    print('images, views and zones: ok', flush=True)

    out = [extract(row, work, cfg) for row in rows]
    X = np.stack([o[0] for o in out])
    assert X.shape == (PATIENTS, len(FEATURE_NAMES)) and np.isfinite(X).all()
    absent = np.array([any(s in n for s in ('DWI', 'ADC', 'T1')) for n in FEATURE_NAMES])
    assert not X[PATIENTS//2:, absent].any()
    assert not X[3, [n.startswith('ADC_') for n in FEATURE_NAMES]].any()
    save_npz(work/'radiomics/features.npz', X=X, names=np.array(FEATURE_NAMES),
             max_axial_diameter_mm=np.array([o[1] for o in out]), volume_ml=np.array([o[2] for o in out]))
    for feature_set, data in (('all', X), ('t2', X[:, t2_only_columns(FEATURE_NAMES)])):
        for s in splits:
            transform = fit_transform_fold(data, np.array(s['fit']), cfg['radiomics']['components'])
            save_npz(work/f"tabular/{feature_set}_fold_{s['fold']}.npz", X64=transform(data))
    print('radiomics: ok', flush=True)

    torch.manual_seed(0)
    backbone = convnext_tiny(weights=None).state_dict()
    for variant in VARIANTS:
        for s in splits:
            train_fold(work, rows, s, 1, cfg, 'cpu', backbone, variant, epochs=1, log=lambda r: None)
            model, ckpt = load_model(work, variant, 1, s['fold'], cfg, 'cpu')
            args = (model, work, rows)
            common = dict(fold=s['fold'], clinical=ckpt['clinical'], cfg=cfg, device='cpu', variant=variant)
            result = {'full': predict_fold(*args, s['test'], **common)}
            for r in result['full']:
                present = r['present']
                assert abs(r['logit']-r['z_img']-r['z_rad']) < 1e-4 and abs(r['g']) <= cfg['model']['clinical_bound']
                expected = [bool(rows[r['index']][q]) for q in SEQUENCES]
                assert present == (expected if variant != 't2_only' else [True, False, False, False])
            if variant == 'proposed':
                test = [i for i in s['test'] if not rows[i]['public']]
                transform = fit_transform_fold(X, np.array(s['fit']), cfg['radiomics']['components'])
                dropped = ['DWI', 'ADC', 'T1']
                result['minus_all_but_T2'] = predict_fold(*args, test, withheld=dropped, tabular=transform(
                    withhold(X, FEATURE_NAMES, dropped)), **common)
                assert all(r['present'] == [True, False, False, False] for r in result['minus_all_but_T2'])
                result['without_zones'] = predict_fold(*args, s['test'], zones_removed=[0, 1, 2], **common)
            save_json(run_dir(work, variant, 1, s['fold'])/'predictions.json', result)
        print(f'{variant}: training and inference ok', flush=True)

    evaluation = Evaluation(work, cfg, [1]).run()
    assert set(evaluation) == {'in_house', 'public', 'all', 'centers'}
    table = evaluation['in_house']['discrimination']
    assert {'proposed', 't2_only', 'image_only', 'image_branch', 'radiomics_branch', 'max_diameter',
            'max_diameter_rule'} == set(table)
    assert all(0 <= r['auc'] <= 1 for r in table.values())
    assert set(evaluation['in_house']['withheld_at_inference']) == {'minus_all_but_T2'}
    save_json(work/'evaluation.json', evaluation)
    assert read_json(work/'evaluation.json')['all']['n'] == PATIENTS
    print('evaluation: ok', flush=True)


def test_zone_pool_falls_back_to_the_whole_slice():
    f, zones = torch.rand(2, 192, 28, 28), torch.zeros(2, 3, 28, 28)
    zones[0, 1, :14] = 1
    pooled = TumorWallNet.zone_pool(f, zones).reshape(2, 4, 192)
    assert torch.allclose(pooled[0, 2], f[0, :, :14].mean((1, 2)), atol=1e-5)
    for a, b in ((0, 1), (0, 3), (1, 1), (1, 2), (1, 3)):
        assert torch.equal(pooled[a, b], pooled[a, 0])


def test_complete_run():
    work = Path(tempfile.mkdtemp())
    try:
        run(work)
    finally:
        shutil.rmtree(work)


if __name__ == '__main__':
    test_zone_pool_falls_back_to_the_whole_slice()
    test_complete_run()
    print('all tests passed')
