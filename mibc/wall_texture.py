"""Wall texture: first-order, GLCM, Laplacian-of-Gaussian and gradient features of one sequence in the 3-voxel shell
around the tumor."""
import numpy as np
from scipy import ndimage
from scipy.stats import kurtosis, skew

WALL_FEATURES = 32


def wall_names(sequence):
    return [f'wall_{sequence}_tex{i}' for i in range(WALL_FEATURES)]


def wall_shell(mask):
    m = np.asarray(mask, bool)
    shell = ndimage.binary_dilation(m, iterations=3) & ~m
    if shell.sum() < 50:
        shell = ndimage.binary_dilation(m, iterations=5) & ~ndimage.binary_erosion(m, iterations=1)
    return shell


def first_order(v):
    if v.size < 20:
        return [0.]*16
    p = np.percentile(v, [10, 25, 50, 75, 90])
    hist, _ = np.histogram(v, bins=32)
    hist = hist/(hist.sum()+1e-9)
    entropy = -(hist[hist > 0]*np.log(hist[hist > 0])).sum()
    return [v.mean(), v.std(), v.min(), v.max(), v.max()-v.min(), *p, float(skew(v)), float(kurtosis(v)), (v**2).mean(),
            entropy, np.median(np.abs(v-np.median(v))), p[3]-p[1]]


def glcm(volume, levels=16):
    """In-plane co-occurrence (horizontal and vertical, symmetric) of a volume with NaN outside the region."""
    values = volume[np.isfinite(volume)]
    if values.size < 50:
        return [0.]*5
    lo, hi = np.percentile(values, 1), np.percentile(values, 99)
    filled = np.where(np.isfinite(volume), volume, lo)
    q = np.clip(np.round((filled-lo)/(hi-lo+1e-6)*(levels-1)), 0, levels-1).astype(int)
    p = np.zeros((levels, levels))
    for a in q:
        for x, y in ((a[:, :-1].ravel(), a[:, 1:].ravel()), (a[:-1, :].ravel(), a[1:, :].ravel())):
            np.add.at(p, (x, y), 1)
            np.add.at(p, (y, x), 1)
    total = p.sum()
    if total == 0:
        return [0.]*5
    p /= total
    i, j = np.indices((levels, levels))
    mi, mj = (i*p).sum(), (j*p).sum()
    si, sj = np.sqrt(((i-mi)**2*p).sum()), np.sqrt(((j-mj)**2*p).sum())
    return [(p*(i-j)**2).sum(), (p/(1+(i-j)**2)).sum(), (p**2).sum(), -(p[p > 0]*np.log(p[p > 0])).sum(),
            (((i-mi)*(j-mj)*p).sum())/(si*sj+1e-6)]


def log_features(volume, region, sigmas=(1.0, 2.0, 3.0)):
    out = []
    for s in sigmas:
        v = ndimage.gaussian_laplace(volume, s)[region]
        if v.size < 20:
            out += [0., 0., 0.]
            continue
        h, _ = np.histogram(v, bins=24)
        h = h/(h.sum()+1e-9)
        out += [float(v.mean()), float(v.std()), float(-(h[h > 0]*np.log(h[h > 0])).sum())]
    return out


def wall_features(volume, shell):
    v = np.asarray(volume, np.float32)
    g = ndimage.gaussian_gradient_magnitude(v, 1.0)[shell]
    out = first_order(v[shell])+glcm(np.where(shell, v, np.nan))+log_features(v, shell)+[g.mean(), g.std()]
    return np.nan_to_num(np.array(out, np.float32))
