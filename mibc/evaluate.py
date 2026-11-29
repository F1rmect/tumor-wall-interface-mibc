"""Statistics of the out-of-fold predictions: discrimination, subgroup and decision-curve analyses."""
from pathlib import Path

import numpy as np

from . import VARIANTS, stats
from .common import read_json, read_manifest, run_dir

OUTPUTS = ('logit', 'z_img', 'z_rad')


class Evaluation:
    def __init__(self, work, cfg, seeds):
        self.cfg, self.e, self.seeds = cfg, cfg['evaluation'], list(seeds)
        rows = read_manifest(work)
        self.n = len(rows)
        self.y = np.array([r['y'] for r in rows])
        self.cohort = np.array([r['cohort'] for r in rows])
        self.center = np.array([r.get('center') or '' for r in rows])
        public = np.array([r['public'] for r in rows]) == 1
        self.groups = {'in_house': ~public, 'public': public, 'all': np.ones(self.n, bool)}
        self.groups = {k: m for k, m in self.groups.items() if 0 < self.y[m].sum() < m.sum()}
        self.scores = {}
        for variant in VARIANTS:
            for seed in self.seeds:
                self._load(work, variant, seed)
        with np.load(Path(work)/'radiomics/features.npz') as z:
            self.diameter = z['max_axial_diameter_mm'].astype(float)

    def _load(self, work, variant, seed):
        paths = [run_dir(work, variant, seed, f)/'predictions.json' for f in range(self.cfg['folds'])]
        if not all(p.exists() for p in paths):
            return
        for p in paths:
            for scenario, records in read_json(p).items():
                key = (variant, seed, scenario)
                a = self.scores.setdefault(key, {o: np.full(self.n, np.nan) for o in OUTPUTS})
                for r in records:
                    for o in OUTPUTS:
                        a[o][r['index']] = r[o]

    def get(self, variant='proposed', scenario='full', output='logit', seed=None):
        return self.scores[(variant, self.seeds[0] if seed is None else seed, scenario)][output]

    def has(self, variant, scenario='full'):
        return all((variant, s, scenario) in self.scores for s in self.seeds)

    def ci(self, stat, mask):
        strata = stats.strata_of(self.cohort, self.y, mask)
        return stats.percentile_ci(stats.bootstrap(stat, strata, self.e['bootstrap_replicates'],
                                                   self.e['bootstrap_seed']))

    def auc_ci(self, score, mask):
        y = self.y
        if not 0 < y[mask].sum() < mask.sum():
            return {'auc': None, 'ci95': None}
        return {'auc': stats.auc(y[mask], score[mask]), 'ci95': self.ci(lambda ix: stats.auc(y[ix], score[ix]), mask)}

    def rates(self, called, mask):
        pos, neg = mask & (self.y == 1), mask & (self.y == 0)
        tp, tn = int(called[pos].sum()), int((~called)[neg].sum())
        return {'sensitivity': [tp, int(pos.sum())], 'specificity': [tn, int(neg.sum())],
                'accuracy': [tp+tn, int(mask.sum())]}

    @property
    def cut(self):
        p = self.e['probability_threshold']
        return np.log(p/(1-p))

    def discrimination(self, mask):
        """AUC with 95% CI, p value of the paired DeLong test against the proposed model, and rates at 0.5."""
        reference, d = self.get(), self.diameter
        rows = {'proposed': reference}
        rows.update({v: self.get(v) for v in VARIANTS[1:] if self.has(v)})
        rows.update(image_branch=self.get(output='z_img'), radiomics_branch=self.get(output='z_rad'))
        out = {}
        for name, s in rows.items():
            out[name] = {**self.auc_ci(s, mask), **self.rates(s >= self.cut, mask)}
        out['max_diameter'] = self.auc_ci(d, mask)
        large = d >= self.e['size_cutoff_mm']
        out['max_diameter_rule'] = {**self.auc_ci(large.astype(float), mask), **self.rates(large, mask)}
        rows.update(max_diameter=d, max_diameter_rule=large.astype(float))
        for name in list(rows)[1:]:
            out[name]['p_vs_proposed'] = stats.delong(self.y[mask], reference[mask], rows[name][mask])
        return out

    def size_groups(self, mask):
        """Correct classification of size-discordant and size-concordant tumors, pairs, and AUC within size strata."""
        y, d, s = self.y, self.diameter, self.get()
        called, c = s >= self.cut, self.e['size_cutoff_mm']
        lo, hi = self.e['secondary_cutoffs_mm']
        groups = {f'MIBC < {c} mm': (y == 1) & (d < c), f'MIBC < {lo} mm': (y == 1) & (d < lo),
                  f'NMIBC >= {c} mm': (y == 0) & (d >= c), f'NMIBC >= {hi} mm': (y == 0) & (d >= hi),
                  f'MIBC >= {c} mm': (y == 1) & (d >= c), f'NMIBC < {c} mm': (y == 0) & (d < c)}
        out = {}
        for name, g in groups.items():
            g = g & mask
            k, n = int((called[g] == (y[g] == 1)).sum()), int(g.sum())
            out[name] = {'correct': k, 'n': n, 'ci95': stats.clopper_pearson(k, n) if n else None}
        share, n = stats.discordant_pairs(y[mask], s[mask], d[mask])
        out['discordant_pairs'] = {'n': n, 'share_correct': share if n else None, 'ci95': self.ci(
            lambda ix: stats.discordant_pairs(y[ix], s[ix], d[ix])[0], mask) if n else None}
        for name, g in ((f'stratum < {c} mm', mask & (d < c)), (f'stratum >= {c} mm', mask & (d >= c))):
            out[name] = {'n': int(g.sum()), 'model': self.auc_ci(s, g), 'diameter': self.auc_ci(d, g)}
        return out

    def seed_mean_difference(self, first, second, mask):
        """Mean over the run seeds of the AUC difference; first, second: lists of scores, one per seed."""
        y = self.y

        def difference(ix):
            return np.mean([stats.auc(y[ix], a[ix])-stats.auc(y[ix], b[ix]) for a, b in zip(first, second)])
        return {'difference': float(difference(np.where(mask)[0])), 'ci95': self.ci(difference, mask)}

    def gain_over_t2(self, mask):
        return self.seed_mean_difference([self.get(seed=s) for s in self.seeds],
                                         [self.get('t2_only', seed=s) for s in self.seeds], mask)

    def withheld(self, mask):
        """Sequences withheld at inference: AUC per seed, and non-inferiority of the seed-mean AUC difference."""
        out = {}
        for scenario in sorted({k[2] for k in self.scores if k[0] == 'proposed' and k[2].startswith('minus_')}):
            first = [self.get(scenario=scenario, seed=s) for s in self.seeds]
            if any(np.isnan(a[mask]).any() for a in first):
                continue
            r = {'auc': [stats.auc(self.y[mask], a[mask]) for a in first]}
            r.update(self.seed_mean_difference(first, [self.get(seed=s) for s in self.seeds], mask))
            r['noninferior'] = r['ci95'][0] > -self.e['noninferiority_margin']
            out[scenario] = r
        return out

    def zones_removed(self, mask):
        """AUC of the image branch (first seed) with zones removed at inference."""
        names = sorted({k[2] for k in self.scores if k[0] == 'proposed' and k[2].startswith('without')})
        return {name: stats.auc(self.y[mask], self.get(scenario=name, output='z_img')[mask]) for name in ['full']+names}

    def decision_curves(self, mask):
        thresholds = np.round(np.arange(.01, 1, .01), 2)
        y, p = self.y[mask], 1/(1+np.exp(-self.get()[mask]))
        rule = self.diameter[mask] >= self.e['size_cutoff_mm']
        curves = {'model': [stats.net_benefit(y, p >= t, t) for t in thresholds],
                  'diameter_rule': [stats.net_benefit(y, rule, t) for t in thresholds],
                  'treat_all': [stats.net_benefit(y, np.ones(len(y), bool), t) for t in thresholds]}
        if self.has('t2_only'):
            q = 1/(1+np.exp(-self.get('t2_only')[mask]))
            curves['t2_only'] = [stats.net_benefit(y, q >= t, t) for t in thresholds]
        return {'thresholds': thresholds.tolist(), 'net_benefit': curves}

    def subgroups(self):
        """Discrimination of the proposed model by center, if the manifest has a 'center' column."""
        out = {}
        for c in sorted(set(self.center)-{''}):
            m = self.center == c
            if 0 < self.y[m].sum() < m.sum():
                s = self.get()
                out[c] = {'n': int(m.sum()), **self.auc_ci(s, m), **self.rates(s >= self.cut, m)}
        return out

    def run(self):
        out = {}
        for name, mask in self.groups.items():
            r = {'n': int(mask.sum()), 'mibc': int(self.y[mask].sum()), 'discrimination': self.discrimination(mask),
                 'size': self.size_groups(mask), 'decision_curves': self.decision_curves(mask)}
            if self.has('t2_only'):
                r['gain_over_t2_only'] = self.gain_over_t2(mask)
            r['withheld_at_inference'] = self.withheld(mask)
            r['zones_removed_at_inference'] = self.zones_removed(mask)
            out[name] = r
        out['centers'] = self.subgroups()
        return out
