"""Tumor zones of the image branch, from the fold-localizer mask, on the 28 x 28 feature grid of every input image.

    core         more than 2.7 mm inside the boundary
    margin       within 2.7 mm of the boundary
    peritumoral  2.7 to 10.7 mm outside the boundary
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion, map_coordinates


def disk(radius_mm, spacing_yx):
    ry, rx = max(1, int(round(radius_mm/spacing_yx[0]))), max(1, int(round(radius_mm/spacing_yx[1])))
    yy, xx = np.ogrid[-ry:ry+1, -rx:rx+1]
    return (yy/ry)**2+(xx/rx)**2 <= 1.0


def zones_native(mask, spacing_yx, cfg):
    """Slice-wise morphology in millimeters; (3, slices, rows, columns) booleans: core, margin, peritumoral."""
    inner, outer = disk(cfg['margin_mm'], spacing_yx), disk(cfg['peritumoral_mm'], spacing_yx)
    out = np.zeros((3,)+mask.shape, bool)
    for z in range(mask.shape[0]):
        m = mask[z]
        if not m.any():
            continue
        eroded, near, far = binary_erosion(m, inner), binary_dilation(m, inner), binary_dilation(m, outer)
        out[0, z], out[1, z], out[2, z] = eroded, near & ~eroded, far & ~near
    return out


def to_grid(volume, grid=28):
    """(zones, images, size, size) -> (images, zones, grid, grid): area fractions."""
    t = torch.from_numpy(volume.astype(np.float32))
    return F.avg_pool2d(t.permute(1, 0, 2, 3), volume.shape[-1]//grid).numpy().astype(np.float16)


def sample_frames(zone, t2_geometry, geometry, size=224):
    """A zone on the native T2WI grid, sampled in physical space into the frames of another sequence."""
    slices = zone.shape[0]
    sp, origin = t2_geometry['spacing_xyz'], t2_geometry['origin']
    n = geometry['size_xyz'][2]
    rsp, ro = geometry['resampled_spacing_xyz'], geometry['resampled_origin_lps']
    direction = np.array(geometry['direction']).reshape(3, 3)
    out = np.zeros((n, size, size), np.float32)
    cols, rows = np.meshgrid(np.arange(size), np.arange(size))
    z_t2 = origin[2]+np.arange(slices)*sp[2]
    for k in range(n):
        pix = np.stack([cols*rsp[0], rows*rsp[1], np.full_like(cols, k*rsp[2], dtype=np.float64)], -1)
        pix = pix @ direction.T+np.array(ro)             # physical position of every pixel center of the frame
        zi = np.clip(np.round((pix[..., 2]-origin[2])/sp[2]), 0, slices-1)
        yi, xi = (pix[..., 1]-origin[1])/sp[1], (pix[..., 0]-origin[0])/sp[0]
        zc = int(np.round(np.median(zi)))
        if abs(np.median(pix[..., 2])-z_t2[zc]) > 1.5*sp[2]:
            continue                                     # outside the T2WI stack: no zone
        out[k] = map_coordinates(zone[zc].astype(np.float32), [yi, xi], order=0, mode='constant', cval=0.0)
    return out


def make_zones(probability, t2_geometry, geometry, used_boxes, cfg, mask_probability=0.5, size=224, grid=28):
    """Zone weights of every frame of every sequence and of both T2WI views.

    probability: localizer output on the native T2WI grid; geometry: {sequence: geometry} from preprocess.py;
    used_boxes: crop records of views.make_views.
    Returns {'global_<sequence>': (n, 3, 28, 28), 'local': (n, 2, 3, 28, 28)}.
    """
    mask = probability >= mask_probability
    zn = zones_native(mask, (t2_geometry['spacing_xyz'][1], t2_geometry['spacing_xyz'][0]), cfg)
    out = {}
    for name, geo in geometry.items():
        frames = np.stack([sample_frames(zn[k], t2_geometry, geo, size) for k in range(3)])
        out[f'global_{name}'] = to_grid(frames, grid)
    n = mask.shape[0]
    local = np.zeros((3, n, 2, size, size), np.float32)
    for u in used_boxes:
        (y0, y1), (x0, x1) = u['yx']
        patch = torch.from_numpy(zn[:, u['slice'], y0:y1, x0:x1].astype(np.float32))[None]
        patch = F.interpolate(patch, size=(size, size), mode='bilinear', align_corners=False)
        local[:, u['slice'], u['slot']] = patch[0].numpy()
    out['local'] = np.stack([to_grid(local[:, :, s], grid) for s in range(2)], 1)
    return out
