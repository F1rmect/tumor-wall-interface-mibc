"""Handcrafted features of the radiomics branch.

Input of one patient (``case``), all arrays on one grid (see roi.py):

    volumes   {sequence: float array (slices, rows, columns)}; voxels outside the field of view of a sequence are NaN
    valid     {sequence: boolean array}, field of view of the sequence
    acquired  {sequence: bool}
    mask      tumor mask of the interface features
    raw       tumor mask of the coverage features (the same array unless two masks exist)
    support   boolean array to which the shells are restricted (T2WI field of view)
    coverage_support   the same for the coverage features; may be a 2D array (rows, columns)
    expert    True for expert contours, False for automatic masks
    wall      precomputed wall-texture features (wall_texture.py)

Blocks
    interface  intensity and gradient statistics of the tumor and of the shells across the tumor-wall interface,
               differences between neighboring regions, and two cross-sequence patterns
    wall       texture of the 3-voxel shell (wall_texture.py)
    coverage   field-of-view coverage, availability, mask source, and size and fragmentation of the mask

A sequence that covers less than 50% of the mask counts as missing: its features are zero, except its coverage values
and the flag that it was acquired.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import SEQUENCES
from .wall_texture import WALL_FEATURES, wall_names

FEATURE_NAMES = json.loads((Path(__file__).parent/'feature_names.json').read_text())
STATS8 = ('mean', 'std', 'p5', 'p10', 'p50', 'p90', 'iqr', 'frac_gt_p90')
STATS6 = ('mean', 'std', 'p10', 'p50', 'p90', 'iqr')


def _stats8(v):
    v = np.asarray(v, np.float32)
    v = v[np.isfinite(v)]
    v = v[v != 0] if v.size else v
    if v.size < 5:
        return [0.0]*8
    p5, p10, p25, p50, p75, p90 = np.percentile(v, [5, 10, 25, 50, 75, 90])
    return [float(x) for x in (v.mean(), v.std(), p5, p10, p50, p90, p75-p25, (v > p90).mean())]


def _stats6(v):
    v = np.asarray(v, np.float32)
    v = v[np.isfinite(v)]
    if v.size < 5:
        return [0.0]*6
    p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
    return [float(x) for x in (v.mean(), v.std(), p10, p50, p90, p75-p25)]


def _band(mask, inner, outer):
    outer_mask = ndimage.binary_dilation(mask, iterations=outer)
    inner_mask = mask if inner <= 0 else ndimage.binary_dilation(mask, iterations=inner)
    return outer_mask & ~inner_mask


def effective_presence(case, minimum_coverage=0.5):
    """A sequence is available if it was acquired and covers at least half of the (uncorrected) tumor mask."""
    raw = np.asarray(case['raw'], bool)
    n = max(1, int(raw.sum()))
    return {s: bool(case['acquired'].get(s)) and s in case['valid'] and
            float((np.asarray(case['valid'][s], bool) & raw).sum()/n) >= minimum_coverage for s in SEQUENCES}


def regions(mask, support):
    """Tumor regions, shells, and the near-wall / far-wall parts of the 1-4-voxel shell (30th / 70th percentile of the
    distance to the edge of the support)."""
    eroded = ndimage.binary_erosion(mask, iterations=1) if mask.any() else mask
    core = eroded if eroded.any() else mask
    out = {'tumor': mask, 'inner_boundary': mask & ~core, 'core': core, 'shell1': _band(mask, 0, 1) & support,
           'shell2_4': _band(mask, 1, 4) & support, 'shell4_8': _band(mask, 4, 8) & support}
    shell14 = _band(mask, 0, 4) & support
    distance = ndimage.distance_transform_edt(support) if support.any() else np.zeros(mask.shape, np.float32)
    if shell14.any():
        d = distance[shell14]
        out['nearwall'] = shell14 & (distance <= np.percentile(d, 30))
        out['farwall'] = shell14 & (distance >= np.percentile(d, 70))
    else:
        out['nearwall'] = out['farwall'] = np.zeros(mask.shape, bool)
    return out, distance


def interface_features(case, present):
    f = {}

    def put(prefix, values):
        f.update(zip([f'{prefix}_{n}' for n in STATS8], _stats8(values)))
    mask = np.asarray(case['mask'], bool)
    if mask.sum() < 20:
        mask = np.zeros_like(mask)
    support = np.asarray(case['support'], bool)
    if support.shape != mask.shape:
        support = np.ones_like(mask)
    reg, distance = regions(mask, support)
    for name, r in reg.items():
        put(f'distfg_{name}', distance[r])
    for s in SEQUENCES:
        ok = bool(present.get(s)) and s in case['volumes'] and bool(np.any(case['volumes'][s]))
        f[f'{s}_present'] = float(ok)
        if not ok:
            continue
        v = np.asarray(case['volumes'][s], np.float32)
        gradient = ndimage.gaussian_gradient_magnitude(v, sigma=1.0)
        tumor = v[mask]
        tumor = tumor[np.isfinite(tumor)]
        t25, t75 = np.percentile(tumor, [25, 75]) if tumor.size >= 5 else (0.0, 0.0)
        values, means = {}, {}
        for name, r in reg.items():
            values[name] = v[r] if r.any() else np.array([], np.float32)
            put(f'{s}_{name}', values[name])
            put(f'{s}_grad_{name}', gradient[r] if r.any() else np.array([], np.float32))
            finite = values[name][np.isfinite(values[name])]
            means[name] = float(np.mean(finite)) if finite.size else 0.0
        f[f'{s}_inner_minus_core'] = means['inner_boundary']-means['core']
        f[f'{s}_shell1_minus_inner'] = means['shell1']-means['inner_boundary']
        f[f'{s}_shell2_4_minus_shell1'] = means['shell2_4']-means['shell1']
        f[f'{s}_near_minus_far'] = means['nearwall']-means['farwall']
        for name in ('shell1', 'nearwall'):
            x = values[name]
            f[f'{s}_{name}_frac_low_p25'] = float((x < t25).mean()) if x.size else 0.0
            f[f'{s}_{name}_frac_high_p75'] = float((x > t75).mean()) if x.size else 0.0

    def pattern(prefix, first, second, high_first):
        if not (f.get(f'{first}_present') and f.get(f'{second}_present')):
            return
        a, b = (np.asarray(case['volumes'][k], np.float32) for k in (first, second))
        m = mask & np.isfinite(a) & np.isfinite(b)
        if m.sum() < 5:
            return
        ta, tb = np.percentile(a[m], 75 if high_first else 25), np.percentile(b[m], 25)
        cond = ((a > ta) if high_first else (a < ta)) & (b < tb)
        for name in ('shell1', 'shell2_4', 'nearwall'):
            f[f'{prefix}_{name}_frac'] = float(cond[reg[name]].mean()) if reg[name].any() else 0.0
    pattern('DWIhi_ADClow', 'DWI', 'ADC', True)
    pattern('T2low_ADClow', 'T2', 'ADC', False)
    return f


def coverage_features(case, present):
    f = {}
    raw = np.asarray(case['raw'], bool)
    support = np.asarray(case['coverage_support'], bool)
    labels, n = ndimage.label(raw)
    sizes = np.bincount(labels.ravel())[1:] if n else np.zeros(0, int)
    ids = np.flatnonzero(sizes >= 30)+1
    ids = ids[np.argsort(sizes[ids-1])[::-1]]
    selected = labels == int(ids[0]) if len(ids) else raw
    reg = {'largest': selected, 'raw': raw, 'shell0_1': _band(selected, 0, 1), 'shell1_4': _band(selected, 1, 4),
           'shell4_8': _band(selected, 4, 8)}
    reg = {k: r & support for k, r in reg.items()}
    f['mask_source_expert'], f['mask_source_automatic'] = float(case['expert']), float(not case['expert'])
    f['n_components_ge30'] = float((sizes >= 30).sum())
    f['mask_voxels'] = f['raw_voxels'] = float(raw.sum())
    f['largest_component_fraction'] = float(selected.sum()/max(1, raw.sum()))
    f['fragment_fraction'] = float(1.0-selected.sum()/max(1, raw.sum()))
    for s in SEQUENCES:
        f[f'{s}_acquired'] = float(bool(case['acquired'].get(s)) and s in case['volumes'])
        f[f'{s}_present#coverage'] = float(present[s])
        for name, r in reg.items():
            f[f'{s}_{name}_coverage'] = 0.0
            f.update(zip([f'{s}_{name}_valid_{k}' for k in STATS6], [0.0]*6))
        if not f[f'{s}_acquired']:
            continue
        a = np.asarray(case['volumes'][s], np.float32)
        ok = np.asarray(case['valid'][s], bool) & np.isfinite(a)
        for name, r in reg.items():
            use = r & ok
            f[f'{s}_{name}_coverage'] = float(use.sum()/max(1, int(r.sum())))
            f.update(zip([f'{s}_{name}_valid_{k}' for k in STATS6], _stats6(a[use])))
    joint = 0.0
    if present['DWI'] and present['ADC']:
        j = reg['largest'] & np.asarray(case['valid']['DWI'], bool) & np.asarray(case['valid']['ADC'], bool)
        joint = float(j.sum()/max(1, int(reg['largest'].sum())))
    f['DWI_ADC_joint_largest_coverage'] = joint
    return f


def extract(case, minimum_coverage=0.5):
    """Features in the order of feature_names.json."""
    present = effective_presence(case, minimum_coverage)
    f = interface_features(case, present)
    f.update(coverage_features(case, present))
    wall = case.get('wall')
    if wall is not None:
        f['wall_shell_vox'] = float(wall['shell_voxels'])
        for s in SEQUENCES:
            if s in wall:
                f[f'wall_{s}_available'] = 1.0
                f.update(zip(wall_names(s), [float(x) for x in wall[s][:WALL_FEATURES]]))
    # a sequence that does not cover half of the mask within the support is treated as missing in every block
    for s in SEQUENCES:
        if f[f'{s}_acquired'] >= 0.5 and f[f'{s}_raw_coverage'] >= minimum_coverage:
            f[f'{s}_present'] = f[f'{s}_present#coverage'] = 1.0
            continue
        keep = {f'{s}_acquired'}
        for name in f:
            own = name.startswith(f'{s}_') or name.startswith(f'wall_{s}_')
            if own and not name.endswith('_coverage') and name not in keep:
                f[name] = 0.0
        if s in ('DWI', 'ADC'):
            for name in f:
                if name.startswith(('DWIhi_ADClow_', 'T2low_ADClow_', 'DWI_ADC_joint_')):
                    f[name] = 0.0
    return np.nan_to_num(np.array([f.get(n, 0.0) for n in FEATURE_NAMES], np.float32))
