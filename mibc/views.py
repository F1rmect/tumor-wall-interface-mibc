"""Tumor proposals of the fold localizer and the two tumor-centered T2WI views per slice."""
import numpy as np
import torch
from scipy.ndimage import find_objects, label
from torch.nn.functional import interpolate


def proposal_boxes(probability, spacing_xyz, cfg):
    """Up to three connected components of the localizer probability, ordered by probability mass."""
    components, n = label(probability >= cfg['proposal_probability'])
    counts = np.bincount(components.ravel())
    mass = np.bincount(components.ravel(), weights=probability.ravel())
    minimum = cfg['minimum_component_mm3']/np.prod(spacing_xyz)
    eligible = [j for j in range(1, n+1) if counts[j] >= minimum]
    chosen = sorted(eligible, key=lambda j: (-mass[j], j))[:cfg['maximum_components']]
    slices = find_objects(components)
    return [{'bounds_zyx': [[s.start, s.stop] for s in slices[j-1]], 'mass': float(mass[j]), 'voxels': int(counts[j])}
            for j in chosen]


def crop_box(box, shape, spacing_xyz, margin_mm, minimum_width_mm):
    bounds = []
    for axis in (1, 2):
        lo, hi = box['bounds_zyx'][axis]
        spacing = spacing_xyz[2-axis]
        width = max((hi-lo)*spacing+2*margin_mm, minimum_width_mm)/spacing
        width = min(int(np.ceil(width)), shape[axis])
        start = max(0, min(int(np.floor((lo+hi-width)/2)), shape[axis]-width))
        bounds.append([start, start+width])
    return bounds


def make_views(native, frames_t2, boxes, spacing_xyz, cfg):
    """Views (2, slices, 224, 224). Slices without a proposal keep the full field of view."""
    assert native.ndim == 3 and len(native) == len(frames_t2)
    size = frames_t2.shape[-1]
    views = np.repeat(frames_t2[None], 2, axis=0).astype(np.float16)
    used = []
    for z in range(len(native)):
        available = [b for b in boxes if b['bounds_zyx'][0][0] <= z < b['bounds_zyx'][0][1]]
        if not available:
            continue
        for slot, margin in enumerate(cfg['margins_mm']):
            box = available[(z+slot) % len(available)]
            (y0, y1), (x0, x1) = crop_box(box, native.shape, spacing_xyz, margin, cfg['minimum_width_mm'])
            patch = torch.from_numpy(np.asarray(native[z, y0:y1, x0:x1], dtype=np.float32).copy())[None, None]
            views[slot, z] = interpolate(patch, size=(size, size), mode='bilinear', align_corners=False)[0, 0].numpy()
            used.append({'slice': z, 'slot': slot, 'yx': [[y0, y1], [x0, x1]]})
    assert np.isfinite(views).all() and views.min() >= 0 and views.max() <= 1
    return views, used
