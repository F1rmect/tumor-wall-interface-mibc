"""Common grids of the radiomics branch.

``physical_roi``   every sequence resampled in physical space onto a T2WI-centered grid (0.625 x 0.625 x 2.0 mm),
                   z-scored within its own field of view, cropped to 48 x 160 x 160 voxels around the tumor mask.
``full_field_roi`` the complete T2WI field of view on a 64 x 256 x 256 grid, N4, clipped to the 0.5th-99.5th
                   percentiles and z-scored.

Both return the ``case`` dictionary that radiomics.extract expects.
"""
from itertools import product

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from . import SEQUENCES
from .preprocess import bias_corrected

FULL_SHAPE = (48, 224, 224)                              # reference grid (z, y, x)
BOX_MM = (140.0, 140.0, 96.0)                            # and its extent (x, y, z)


def _resample(image, reference, interpolator, pixel):
    """Array of an image resampled onto the reference grid in physical space."""
    identity = sitk.Transform(3, sitk.sitkIdentity)
    return sitk.GetArrayFromImage(sitk.Resample(image, reference, identity, interpolator, 0.0, pixel))


def bladder_center(t2):
    """Centroid of the brightest voxels (urine) in the central part of T2WI, in physical coordinates."""
    a = sitk.GetArrayFromImage(t2).astype(np.float32)
    nz, ny, nx = a.shape
    positive = a[np.isfinite(a) & (a > 0)]
    if positive.size < 100:
        return t2.TransformContinuousIndexToPhysicalPoint([nx/2.0, ny/2.0, nz/2.0])
    region = np.zeros(a.shape, bool)
    region[int(nz*.10):max(int(nz*.90), int(nz*.10)+1), int(ny*.20):max(int(ny*.88), int(ny*.20)+1),
           int(nx*.20):max(int(nx*.80), int(nx*.20)+1)] = True
    m = (a > float(np.percentile(positive, 97.0))) & region
    z, y, x = np.argwhere(m).mean(0) if int(m.sum()) >= 50 else (nz/2.0, ny*.6, nx/2.0)
    return t2.TransformContinuousIndexToPhysicalPoint([float(x), float(y), float(z)])


def physical_reference(center):
    size = tuple(reversed(FULL_SHAPE))
    ref = sitk.Image(size, sitk.sitkFloat32)
    ref.SetSpacing(tuple(b/n for b, n in zip(BOX_MM, size)))
    ref.SetOrigin(tuple(float(center[i]-BOX_MM[i]/2.0) for i in range(3)))
    ref.SetDirection((1., 0., 0., 0., 1., 0., 0., 0., 1.))
    return ref


def mask_center(mask):
    """Centroid of the largest connected component."""
    labels, _ = ndimage.label(mask)
    return np.argwhere(labels == np.argmax(np.bincount(labels.ravel())[1:])+1).mean(0)


def _crop(a, center, shape):
    out = np.zeros(shape, a.dtype)
    src, dst = [], []
    for dim, c, size in zip(a.shape, center, shape):
        start = int(round(float(c)-size/2.0))
        s0, s1 = max(0, start), min(dim, start+size)
        d0 = s0-start
        src.append(slice(s0, s1))
        dst.append(slice(d0, d0+max(0, s1-s0)))
    if all(s.stop > s.start for s in src):
        out[tuple(dst)] = a[tuple(src)]
    return out


def physical_roi(volumes, mask_image, shape=(48, 160, 160), center=None):
    """volumes: {sequence: SimpleITK image}; mask_image: tumor mask in the physical space of T2WI.

    center: crop center in voxels of the reference grid (default: centroid of the largest component of the mask).
    """
    ref = physical_reference(bladder_center(volumes['T2']))
    mask = _resample(sitk.Cast(mask_image, sitk.sitkUInt8), ref, sitk.sitkNearestNeighbor, sitk.sitkUInt8) > 0
    assert mask.any(), 'the tumor mask lies outside the reference grid'
    center = mask_center(mask) if center is None else center
    arrays, valid, acquired = {}, {}, {}
    for s in SEQUENCES:
        acquired[s] = s in volumes
        if not acquired[s]:
            continue
        image = volumes[s]
        ones = sitk.Image(image.GetSize(), sitk.sitkUInt8)
        ones.CopyInformation(image)
        inside = _resample(ones+1, ref, sitk.sitkNearestNeighbor, sitk.sitkUInt8).astype(bool)
        a = np.nan_to_num(_resample(image, ref, sitk.sitkLinear, sitk.sitkFloat32).astype(np.float32))
        v = a[inside]
        a = (a-float(v.mean()))/(float(v.std())+1e-6) if v.size >= 16 else a
        a[~inside] = 0.0
        a, ok = _crop(a.astype(np.float16), center, shape).astype(np.float32), _crop(inside, center, shape)
        a[~ok] = np.nan
        arrays[s], valid[s] = a, ok
    m = _crop(mask, center, shape)
    return {'volumes': arrays, 'valid': valid, 'acquired': acquired, 'mask': m, 'raw': m, 'support': valid['T2'],
            'coverage_support': valid['T2'], 'expert': False, 'spacing_zyx': list(ref.GetSpacing()[::-1])}


def full_field_roi(t2, mask_images, shape=(64, 256, 256), n4_iterations=20):
    corners = np.asarray([t2.TransformContinuousIndexToPhysicalPoint(list(p))
                          for p in product(*[[-0.5, s-0.5] for s in t2.GetSize()])])
    low, high = corners.min(0), corners.max(0)
    size = list(reversed(shape))
    spacing = [float(b/n) for b, n in zip(high-low, size)]
    ref = sitk.Image(size, sitk.sitkFloat32)
    ref.SetSpacing(spacing)
    ref.SetOrigin((low+np.asarray(spacing)/2).tolist())
    image = bias_corrected(sitk.Cast(t2, sitk.sitkFloat32), n4_iterations)
    a = sitk.GetArrayFromImage(sitk.Resample(image, ref, sitk.Transform(), sitk.sitkLinear, 0.0))
    ok = np.isfinite(a) & (a != 0)
    assert ok.sum() >= 32
    lo, hi = np.percentile(a[ok], [0.5, 99.5])
    a = np.clip(np.nan_to_num(a), lo, hi).astype(np.float32)
    a = (a-a[ok].mean())/max(float(a[ok].std()), 1e-6)
    a[~ok] = 0
    a = a.astype(np.float16).astype(np.float32)
    mask = np.zeros(shape, bool)
    for m in mask_images:
        mask |= sitk.GetArrayFromImage(sitk.Resample(m, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
    assert mask.any()
    return full_field_case(a, mask, spacing[::-1])


def full_field_case(a, mask, spacing_zyx):
    """``case`` dictionary from a T2WI array and an expert mask."""
    return {'volumes': {'T2': a}, 'valid': {'T2': np.isfinite(a) & (np.abs(a) > 1e-6)},
            'acquired': {'T2': True, 'DWI': False, 'ADC': False, 'T1': False}, 'mask': mask, 'raw': mask,
            'support': np.ones(mask.shape, bool), 'coverage_support': np.any(a != 0, axis=0), 'expert': True,
            'spacing_zyx': list(spacing_zyx)}
