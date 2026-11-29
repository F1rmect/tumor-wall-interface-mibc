"""Geometric augmentation shared by all tensors of one patient: an in-plane rotation and a smooth elastic field.

The same normalized-coordinate transform warps the 224 x 224 images and views, the 28 x 28 segmentation targets and the
28 x 28 zone weights, so they stay aligned.
"""
import numpy as np
import torch
import torch.nn.functional as F

BASE = 224


def draw_transform(rng, rotation_deg, sigma, alpha):
    from scipy.ndimage import gaussian_filter
    theta = float(np.deg2rad(rng.uniform(-rotation_deg, rotation_deg)))
    raw = rng.uniform(-1, 1, size=(2, BASE, BASE)).astype(np.float32)
    dx = (gaussian_filter(raw[0], sigma, mode='reflect')*alpha).astype(np.float32)
    dy = (gaussian_filter(raw[1], sigma, mode='reflect')*alpha).astype(np.float32)
    return theta, dx, dy


def _grid(size, theta, dx, dy, device):
    cos, sin = float(np.cos(theta)), float(np.sin(theta))
    affine = torch.tensor([[cos, -sin, 0.], [sin, cos, 0.]], dtype=torch.float32, device=device)
    grid = F.affine_grid(affine[None], (1, 1, size, size), align_corners=False)[0]
    flow = torch.stack([torch.from_numpy(dx), torch.from_numpy(dy)], -1).to(device)
    if size != BASE:
        flow = flow.permute(2, 0, 1)[None]
        flow = F.interpolate(flow, size=(size, size), mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
    return grid+flow*(2./BASE)


def _warp(x, transform):
    """x: (n, channels, size, size)."""
    grid = _grid(x.shape[-1], *transform, x.device)[None].expand(len(x), -1, -1, -1)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


def warp_images(images, views, target, transform):
    """images (n, 3, 224, 224), views (n, 2, 3, 224, 224), target (n, 28, 28)."""
    n, slots, c, h, w = views.shape
    return (_warp(images, transform), _warp(views.reshape(-1, c, h, w), transform).reshape(n, slots, c, h, w),
            _warp(target[:, None], transform)[:, 0])


def warp_zones(zones, view_zones, transform):
    """zones (n, 3, 28, 28), view_zones (n, 2, 3, 28, 28)."""
    n, slots, c, h, w = view_zones.shape
    return _warp(zones, transform), _warp(view_zones.reshape(-1, c, h, w), transform).reshape(n, slots, c, h, w)
