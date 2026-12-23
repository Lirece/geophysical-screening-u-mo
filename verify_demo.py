"""Run after the four demo commands. Optionally compare a second computer's outputs."""
import runtime
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

KEY = 'scheme task mode method cut budget allocation'
ITEMS = {
    'choices.csv': ('fold task mode', 140, 20),
    'screening.csv': (KEY, 3528, 1176),
    'quantitative.csv': ('scheme', 3, 1),
    'overlap.csv': ('scheme mode budget', 24, 8),
    'uncertainty.csv': (KEY + ' measure', 960, 960),
    'ridge_perturb_fold_draw.csv.gz': ('scheme fold feature amplitude budget draw', 53760, 7680),
    'ridge_perturbation.csv': ('scheme feature amplitude budget', 144, 48),
}
CONTINUOUS = set('expected AP AUC rho Recall Precision Lift_batch field_expectation Lift_CF R2 MAE RMSE Spearman low high Jaccard hits_mean mean_rank_rho mean_Jaccard delta_mean'.split())


def compare(x, y, name, scope=False):
    key = ITEMS[name][0].split()
    if scope and name == 'choices.csv':
        drop = ['scope', 'design_sha256', 'config_sha256']
        x, y = x.drop(columns=drop), y.drop(columns=drop)
    assert list(x) == list(y) and x.dtypes.equals(y.dtypes), name + ' schema'
    x, y = [d.set_index(key, verify_integrity=True).sort_index() for d in (x, y)]
    assert x.index.equals(y.index) and x.isna().equals(y.isna()), name + ' keys or missing cells'
    peak = 0.0
    for c in x:
        if c in CONTINUOUS:
            a, b = (d[c].dropna().to_numpy() for d in (x, y))
            assert np.isfinite(a).all() and np.isfinite(b).all()
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12, err_msg=name+' '+c)
            peak = max(peak, float(np.max(np.abs(a-b), initial=0.0)))
        else:
            assert x[c].equals(y[c]), name + ' ' + c
    return peak


def check(root, other=None):
    folders = ['demo_selected', 'demo_refit', 'demo_loco', 'demo_loco_refit']
    for label in folders:
        assert {p.name for p in (root/label).iterdir()} == set(ITEMS)
    for name, (keys, full, fields) in ITEMS.items():
        def read(path):
            return pd.read_csv(path/name, float_precision='round_trip')
        a, b, c, d = tables = [read(root/v) for v in folders]
        for ix, t in enumerate(tables):
            assert len(t) == (full if ix < 2 else fields)
            assert not t[keys.split()].isna().any().any()
            if name == 'choices.csv':
                assert set(t.scope) == ({'all'} if ix < 2 else {'fields'})
                assert set(t.format) == {'screening-3'}
                hashes = t.groupby('fold').split_sha256
                assert (hashes.nunique() == 1).all()
                if ix < 2:
                    assert list(hashes.first().index) == list(range(35))
                    print('Split SHA-256', hashlib.sha256(''.join(hashes.first()).encode('ascii')).hexdigest())
            if name == 'uncertainty.csv':
                q = t[t.measure == 'recall_enumeration']
                assert set(q.task) == {'U', 'Mo'} and len(q[q.task == 'U']) == 120
                assert (t[t.measure == 'mean_hits_minus_GR'].valid == 2000).all()
                for task, counts in [('U', [3125, 3124, 2101]), ('Mo', [3125, 3093, 2101])]:
                    for cut, valid in zip([2, 5, 10], counts):
                        assert set(q[(q.task == task) & (q.cut == cut)].valid) == {valid}
        diffs = [compare(a, b, name), compare(c, d, name),
                 compare(a[a.scheme == 'Coalfield'], c, name, True)]
        if other:
            diffs += [compare(t, read(other/v), name) for t, v in zip(tables, folders)]
        print(name, 'rows', full, fields, 'max absolute differences', *diffs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--other', type=Path, help='Another screening folder with all four demo outputs')
    if not __debug__:
        cli.error('Enable assertions')
    check(Path(__file__).resolve().parent, cli.parse_args().other)
    print('PASS')