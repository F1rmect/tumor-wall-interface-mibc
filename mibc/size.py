"""Tumor size on the radiomics masks: maximum axial diameter (pixel-edge Feret diameter) of the largest connected
component, and total volume."""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist


def _feret(points):
    if len(points) < 3:
        return float(pdist(points).max()) if len(points) > 1 else 0.0
    try:
        points = points[ConvexHull(points).vertices]
    except Exception:
        pass
    return float(pdist(points).max())


def tumor_size(mask, spacing_zyx):
    mask = np.asarray(mask, bool)
    out = {'volume_ml': float(mask.sum()*np.prod(spacing_zyx)/1000), 'max_axial_diameter_mm': 0.0}
    if not mask.any():
        return out
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    component = labels == int(np.argmax(np.bincount(labels.ravel())[1:]))+1
    corners = np.array([[-.5, -.5], [-.5, .5], [.5, -.5], [.5, .5]])
    for z in np.where(component.any((1, 2)))[0]:
        pixels = np.argwhere(component[z]).astype(float)
        points = (pixels[:, None, :]+corners[None]).reshape(-1, 2)*[spacing_zyx[1], spacing_zyx[2]]
        out['max_axial_diameter_mm'] = max(out['max_axial_diameter_mm'], _feret(np.unique(points, axis=0)))
    return out
