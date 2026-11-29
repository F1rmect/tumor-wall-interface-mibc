"""Image preparation of the image branch.

Every sequence stays in its own acquisition plane: N4 bias-field correction (not for ADC), scaling to [0, 1] between
the 0.5th and 99.5th percentiles of the non-zero voxels, and in-plane resampling of every slice to 224 x 224 over the
full field of view. The sequence geometry is kept so that zones can be mapped into every sequence in physical space.
"""
import numpy as np
import SimpleITK as sitk

from . import SEQUENCES


def bias_corrected(image, iterations=20):
    """N4 bias-field correction, estimated on a shrunken copy within an Otsu mask."""
    mask = sitk.OtsuThreshold(image, 0, 1, 128)
    shrink = [max(1, min(3, s//8)) for s in image.GetSize()]
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([iterations])
    n4.Execute(sitk.Shrink(image, shrink), sitk.Shrink(mask, shrink))
    return image/sitk.Exp(n4.GetLogBiasFieldAsImage(image))


def normalize_native(image, sequence, n4_iterations=20):
    """Normalized image on its native grid, and its geometry."""
    image = sitk.Cast(image, sitk.sitkFloat32)
    assert image.GetDimension() == 3 and image.GetNumberOfComponentsPerPixel() == 1 and image.GetSize()[2] >= 3
    if sequence != 'ADC':
        image = bias_corrected(image, n4_iterations)
    array = sitk.GetArrayFromImage(image)
    valid = np.isfinite(array) & (array != 0)
    assert valid.sum() >= 32, 'too few finite non-zero voxels'
    lo, hi = np.percentile(array[valid], [.5, 99.5])
    scaled = np.clip((np.nan_to_num(array)-lo)/max(float(hi-lo), 1e-6), 0, 1)
    scaled[~valid] = 0
    out = sitk.GetImageFromArray(scaled.astype(np.float32))
    out.CopyInformation(image)
    meta = {'spacing_xyz': list(image.GetSpacing()), 'size_xyz': list(image.GetSize()),
            'direction': list(image.GetDirection()), 'origin': list(image.GetOrigin())}
    return out, meta


def frame_reference(image, size):
    """Grid of size x size pixels per slice over the same field of view and the same slices."""
    old = image.GetSize()
    spacing = [image.GetSpacing()[0]*old[0]/size, image.GetSpacing()[1]*old[1]/size, image.GetSpacing()[2]]
    ref = sitk.Image([size, size, old[2]], sitk.sitkFloat32)
    ref.SetDirection(image.GetDirection())
    ref.SetSpacing(spacing)
    direction = np.array(image.GetDirection()).reshape(3, 3)
    ref.SetOrigin(tuple(np.asarray(image.GetOrigin())+direction @ ((np.asarray(spacing)-image.GetSpacing())/2)))
    return ref


def prepare_images(volumes, size=224, n4_iterations=20):
    """volumes: {sequence: SimpleITK image}. Returns frames (float16), geometry, native T2WI and reference grids."""
    frames, geometry, references, native_t2 = {}, {}, {}, None
    for name in SEQUENCES:
        if name not in volumes:
            continue
        normalized, meta = normalize_native(volumes[name], name, n4_iterations)
        ref = frame_reference(normalized, size)
        data = sitk.GetArrayFromImage(sitk.Resample(normalized, ref, sitk.Transform(), sitk.sitkLinear, 0.))
        assert np.isfinite(data).all() and np.count_nonzero(data) >= 32
        frames[name] = data.astype(np.float16)
        meta['resampled_spacing_xyz'], meta['resampled_origin_lps'] = list(ref.GetSpacing()), list(ref.GetOrigin())
        geometry[name], references[name] = meta, ref
        if name == 'T2':
            native_t2 = sitk.GetArrayFromImage(normalized).astype(np.float16)
    assert 'T2' in frames, 'T2WI is required'
    return frames, geometry, native_t2, references


def training_target(mask_images, t2_image, reference, grid=28):
    """Union of the expert masks on the T2WI frames, area-averaged to grid x grid (auxiliary segmentation target)."""
    union = np.zeros(tuple(reversed(t2_image.GetSize())), np.uint8)
    for m in mask_images:
        union |= (sitk.GetArrayFromImage(sitk.Resample(m, t2_image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
                  ).astype(np.uint8)
    assert union.any(), 'empty training mask'
    image = sitk.GetImageFromArray(union)
    image.CopyInformation(t2_image)
    mapped = sitk.GetArrayFromImage(sitk.Resample(image, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
    assert mapped.any()
    k = mapped.shape[1]//grid
    return mapped.reshape(len(mapped), grid, k, grid, k).mean((2, 4)).astype(np.float16)
