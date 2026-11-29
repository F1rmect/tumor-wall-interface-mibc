"""Statistics: AUC, paired DeLong test, stratified bootstrap, Clopper-Pearson, Holm, discordant pairs, net benefit."""
import numpy as np
from scipy.stats import beta, norm, rankdata


def auc(y, s):
    y = np.asarray(y)
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y)-n1
    return float((r[y == 1].sum()-n1*(n1+1)/2)/(n1*n0))


def _components(y, s):
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    t = rankdata(np.concatenate([pos, neg]))
    return (t[:m]-rankdata(pos))/n, 1-(t[m:]-rankdata(neg))/m


def delong(y, s1, s2):
    """Two-sided p value of the paired DeLong test for two correlated AUCs."""
    y = np.asarray(y)
    a1, b1 = _components(y, np.asarray(s1, float))
    a2, b2 = _components(y, np.asarray(s2, float))
    var = np.var(a1-a2, ddof=1)/len(a1)+np.var(b1-b2, ddof=1)/len(b1)
    return float(2*norm.sf(abs((a1.mean()-a2.mean())/np.sqrt(var))))


def strata_of(cohort, y, mask):
    """Indices of the patients in mask, split by cohort and label."""
    strata = [np.where(mask & (cohort == c) & (y == lab))[0] for c in sorted(set(cohort[mask])) for lab in (0, 1)]
    return [s for s in strata if len(s)]


def bootstrap(stat, strata, replicates=5000, seed=20261011):
    """stat(indices) on resamples stratified by cohort and label; returns the replicates."""
    rng = np.random.default_rng(seed)
    resample = (np.concatenate([rng.choice(s, len(s), replace=True) for s in strata]) for _ in range(replicates))
    return np.array([stat(ix) for ix in resample], float)


def percentile_ci(values):
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def clopper_pearson(k, n):
    return [float(beta.ppf(.025, k, n-k+1)) if k > 0 else 0.0, float(beta.ppf(.975, k+1, n-k)) if k < n else 1.0]


def holm(p):
    """Holm-adjusted p values."""
    p = np.asarray(p, float)
    out, running = np.empty(len(p)), 0.0
    for rank, j in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p)-rank)*p[j]))
        out[j] = running
    return out


def discordant_pairs(y, score, diameter):
    """Pairs of an MIBC and a larger NMIBC: share in which the MIBC scores higher (ties count one half), and number."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    pairs = diameter[pos][:, None] < diameter[neg][None]
    higher = (score[pos][:, None] > score[neg][None])+0.5*(score[pos][:, None] == score[neg][None])
    n = int(pairs.sum())
    return (float(higher[pairs].sum()/n) if n else float('nan')), n


def net_benefit(y, called, threshold):
    """Net benefit of a classification at a threshold probability (decision curve analysis)."""
    n = len(y)
    return float((called & (y == 1)).sum()/n-(called & (y == 0)).sum()/n*threshold/(1-threshold))
