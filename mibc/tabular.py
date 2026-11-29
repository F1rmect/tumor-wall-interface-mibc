"""Radiomics components of one fold: variance filter, z-score, 64 principal components and a second z-score.

All steps are fitted on the training patients of the fold and applied to all patients.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

from . import SEQUENCES


def fit_transform_fold(features, fit, components=64):
    """Returns a function that maps (n, features) to (n, components)."""
    x = np.nan_to_num(np.asarray(features, np.float32), nan=0, posinf=0, neginf=0)
    variance = VarianceThreshold(1e-8).fit(x[fit])
    a = variance.transform(x)
    scale = StandardScaler().fit(a[fit])
    a = scale.transform(a)
    pca = PCA(components, random_state=0).fit(a[fit])
    b = pca.transform(a)
    rescale = StandardScaler().fit(b[fit])

    def apply(new):
        new = np.nan_to_num(np.asarray(new, np.float32), nan=0, posinf=0, neginf=0)
        z = rescale.transform(pca.transform(scale.transform(variance.transform(new)))).astype(np.float32)
        return np.clip(z, -8, 8)
    return apply


def withhold(features, names, dropped):
    """Set every feature derived from the dropped sequences to zero, as for a missing sequence."""
    x = np.array(features, np.float32, copy=True)
    columns = np.array([any(s in n for s in SEQUENCES if s in dropped) for n in names])
    x[:, columns] = 0
    return x


def t2_only_columns(names):
    """Columns of the T2WI-only model: T2WI and sequence-independent features (a feature that combines T2WI with another
    sequence is dropped)."""
    return np.array([not any(s in n for s in SEQUENCES if s != 'T2') for n in names])
