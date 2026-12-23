"""Load parent or replicate measurements and define nested splits."""

import os
import configuration as config
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
from strict_csv import read_table

ID = "Sample_ID"
R = Path(os.environ["OUTPUT_DIR"])
measurements = ["DEN", "GR", "MS", "Vp", "RES"]
units = ["Group_ID", "Location", "Coalfield"]
meta = units + [
    "Lithology",
    "U",
    "U_CC",
    "Mo_CC",
    "sample_order",
    "tie_priority",
    "cal_priority",
]


def load_parents(path):
    rows = read_table(path, [ID] + meta + measurements,
                      {"sample_order", "tie_priority", "cal_priority"},
                      measurements + ["U", "U_CC", "Mo_CC"], measurements)
    df = pd.DataFrame(rows)
    grouped = df.groupby(ID, sort=False)
    if grouped[meta].nunique().max().max() > 1:
        raise ValueError("Inconsistent parent metadata or targets")
    d = (
        grouped[meta]
        .first()
        .join(grouped[measurements].median())
        .sort_values("sample_order")
        .reset_index()
    )
    for key in ["sample_order", "tie_priority"]:
        config.check(d[key].is_unique, "Duplicate " + key)
    for a, b in [
        ("Group_ID", "Location"),
        ("Location", "Coalfield"),
        ("Group_ID", "cal_priority"),
        ("cal_priority", "Group_ID"),
    ]:
        config.check(
            d.groupby(a)[b].nunique().max() == 1,
            "Inconsistent units or calibration priorities",
        )
    d["RES log"] = np.log10(d.RES + 0.001)
    d["DEN*Vp"] = d.DEN * d.Vp
    d["GR*DEN"] = d.GR * d.DEN
    d["MS/DEN"] = d.MS / d.DEN
    d["RES log*Vp"] = d["RES log"] * d.Vp
    return d, config.input_digest(df, measurements)


D, INPUT_DIGEST = load_parents(os.environ["MEASUREMENTS"])
FULL_RUN = os.environ.get("SCREEN_ALL") == "1"
SAVED = config.read_choices(os.environ.get("SCREEN_CHOICES"), FULL_RUN)
PARTITIONS = config.order_units(D, units, SAVED)
N = len(D)
ALL = np.arange(N)
CF, G, L = (D[x].to_numpy() for x in ("Coalfield", "Group_ID", "Lithology"))
CAL_ORDER = dict(zip(G, D.cal_priority))
TIE = D.tie_priority.to_numpy()
Y = {k: D[k + "_CC"].to_numpy() for k in ["U", "Mo"]}
B = {k: (v > 2).astype(int) for k, v in Y.items()}
B["Joint"] = np.maximum(B["U"], B["Mo"])
def balanced(tr, codes, count):
    """Assign whole development units, with explicit ties on both sides."""
    labels, sizes = np.unique(codes[tr], return_counts=True)
    bins = [[] for _ in range(count)]
    totals = [0] * count
    for unit, size in sorted(zip(labels, sizes), key=lambda p: (-p[1], -p[0])):
        fold = min(range(count), key=lambda i: (totals[i], i))
        bins[fold].append(unit)
        totals[fold] += int(size)
    for members in bins:
        train = tr[~np.isin(codes[tr], members)]
        for unit in sorted(members):
            yield train, tr[codes[tr] == unit]


FOLDS, INNER = [], []
for sc in units:
    seen = []
    for h, idx in D.groupby(sc).groups.items():
        te = np.asarray(idx)
        tr = np.setdiff1d(ALL, te)
        seen.extend(te)
        assert not np.intersect1d(G[te], G[tr]).size
        FOLDS.append((sc, h, tr, te))
        count = 4 if sc == "Coalfield" else 3
        inner = list(balanced(tr, D[sc].values, count))
        if len(tr):
            assert sorted(np.concatenate([v for _, v in inner])) == list(tr)
        INNER.append(inner)
    assert sorted(seen) == list(ALL)
RAW = ["DEN", "GR", "MS", "Vp", "RES"]
full = RAW + ["RES log", "DEN*Vp", "GR*DEN", "MS/DEN", "RES log*Vp"]
cols = {
    "F01": ["GR"],
    "F02": RAW[:2],
    "F03": RAW[:3],
    "F04": RAW[:4],
    **{f"F0{k}": RAW[:4] + ["RES log"] for k in range(5, 9)},
    "F09": full,
}
weights = {"F06": 0.5, "F07": 0.25, "F08": 0.1}
ALPHAS = [1.0, 0.9, 0.75, 0.5, 0.0]
BUD = [10, 20, 30, 50]


def write(df, file):
    (R / file).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(R / file, index=False, encoding="utf-8-sig", na_rep="NA",
              compression={"method": "gzip", "mtime": 0} if file.endswith(".gz") else None)


def array(frame, f):
    return frame[cols[f]].to_numpy(dtype=float)


def robust(base, raw, pool, fields, poolfields):
    z = np.empty_like(raw)
    for field in np.unique(fields):
        a = pool[poolfields == field]
        mask = fields == field
        for j in range(z.shape[1]):
            r = a[:, j]
            r = r[np.isfinite(r)]
            for vals in (r, base[:, j]):
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    continue
                med = np.median(vals)
                iqr = np.subtract(*np.percentile(vals, [75, 25]))
                if len(vals) >= 5 and iqr > 1e-10 * max(1.0, abs(med)):
                    break
            z[mask, j] = (raw[mask, j] - med) / (
                iqr if iqr > 1e-10 * max(1.0, abs(med)) else 1.0
            )
    return z


class Transform:
    def __init__(self, tr, f, bg):
        self.tr = tr
        self.f = f
        self.bg = bg
        self.raw = array(D.iloc[tr], f)
        a = (
            robust(self.raw, self.raw, self.raw, CF[tr], CF[tr])
            if bg == "field"
            else self.raw
        )
        self.med = np.nanmedian(a, axis=0)
        config.check(np.isfinite(self.med).all(), f"Invalid training median for {f} ({bg})")
        a = np.where(np.isfinite(a), a, self.med)
        self.sc = StandardScaler().fit(a)
        self.a = self.scale(a)

    def scale(self, a):
        x = self.sc.transform(a)
        x[:, -1] *= weights.get(self.f, 1.0)
        return x

    def apply(self, frame, mode):
        a = array(frame, self.f)
        if self.bg == "field":
            pool, pfields = (
                (a, frame.Coalfield.to_numpy())
                if mode == "B"
                else (self.raw, CF[self.tr])
            )
            a = robust(self.raw, a, pool, frame.Coalfield.to_numpy(), pfields)
        return self.scale(np.where(np.isfinite(a), a, self.med))

def detector_masks(tr, task):
    eligible = B[task][tr] == 0
    groups = sorted(set(G[tr][eligible]), key=CAL_ORDER.__getitem__)
    cal = eligible & np.isin(G[tr], groups[::3])
    return eligible & ~cal, cal


def preflight(optional=False):
    """Validate only the development slices used by the selected entry point."""
    def check_slice(tr, feature, stage, tasks):
        for name in cols[feature]:
            x = D[name].values[tr]
            n = np.isfinite(x).sum()
            if not n or not np.isfinite(np.nanmedian(x)) or np.isinf(x).any():
                raise ValueError(f"{stage} {feature} {name}: finite={n}, need >=1 and a finite development median, no infinity")
        for task in tasks:
            fit, cal = detector_masks(tr, task)
            if fit.sum() < 5 or cal.sum() < 2:
                raise ValueError(f"{stage} {task} detector negatives: fit={fit.sum()} (need >=5), calibration={cal.sum()} (need >=2)")
            if task == "Mo" and not np.isfinite(D.GR.values[tr][fit | cal]).any():
                raise ValueError(f"{stage} Mo GR: 0 finite negatives, need >=1")

    for k, (scheme, _, tr, te) in enumerate(FOLDS):
        if not FULL_RUN and scheme != "Coalfield":
            continue
        stage = f"outer {k} {scheme}"
        need = 1 if optional else (4 if scheme == "Coalfield" else 3)
        have = len(INNER[k])
        if have < need:
            raise ValueError(f"{stage}: {have} development groups, need >={need}")
        check_slice(tr, "F04" if optional else "F09", stage + (" Mo" if optional else " U/Mo"), () if optional else ("U", "Mo"))
        if optional:
            continue
        visited = set()
        for train, batch in INNER[k]:
            key = tuple(train)
            if key in visited:
                continue
            visited.add(key)
            label = f"{stage} inner {len(visited)-1}"
            if SAVED is None:
                check_slice(train, "F04", label + " U/Mo", ("U", "Mo"))
            else:
                check_slice(train, "F01", label + " U", ())
