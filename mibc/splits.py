"""Patient-level cross-validation stratified by cohort and label."""
from sklearn.model_selection import StratifiedKFold


def make_splits(rows, folds, seed):
    strata = [f"{r['cohort']}:{r['y']}" for r in rows]
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    out = []
    for k, (_, held) in enumerate(cv.split(rows, strata)):
        test = sorted(int(i) for i in held)
        fit = sorted(set(range(len(rows)))-set(test))
        assert not set(fit) & set(test)
        out.append({'fold': k, 'fit': fit, 'test': test})
    return out
