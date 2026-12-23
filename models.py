from data import *
from scipy.stats import skew
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import SplineTransformer


def gr(tr, ev, task, direct=False):
    normal = tr[B[task][tr] == 0]
    v = D.GR.to_numpy()
    x = np.where(np.isfinite(v[ev]), v[ev], np.nanmedian(v[tr]))
    return x if task == "U" or direct else np.abs(x - np.nanmedian(v[normal]))


def percentile(p, ref, mode):
    if mode == "B":
        return (rankdata(p) - 0.5) / len(p)
    vals, c = np.unique(ref, return_counts=True)
    q = (np.cumsum(c) - c / 2) / sum(c)
    if len(vals) == 1:
        return 0.5 + np.arctan(p - vals[0]) / np.pi
    out = np.interp(p, vals, q)
    spread = max(np.ptp(vals), 1e-12)
    for left in [True, False]:
        bound = vals[0] if left else vals[-1]
        tail = p < bound if left else p > bound
        frac = 1 / (1 + np.abs(p[tail] - bound) / spread)
        out[tail] = q[0] * frac if left else 1 - (1 - q[-1]) * frac
    return out


def fuse(g, p, alpha):
    return g * alpha + p * (1 - alpha)


class Detect:
    def __init__(self, a, tr, task):
        fit, cal = detector_masks(tr, task)
        self.ref = a[fit]
        config.check(cal.sum() > 1 and fit.sum() >= 5, f"{task} detector requires 5 fit and 2 calibration negatives")
        self.iso = IsolationForest(n_estimators=100, random_state=42, n_jobs=1).fit(
            self.ref
        )
        self.sorted = np.sort(self.ref, axis=0)
        self.sg = np.sign(np.nan_to_num(skew(self.ref, axis=0)))
        z = self.raw(a[cal])
        self.mu = z.mean(0)
        self.sd = np.where(z.std(0) > 1e-10, z.std(0), 1.0)

    def raw(self, a):
        p = -self.iso.score_samples(a)
        knn = np.partition(cdist(a, self.ref), 4, axis=1)[:, 4]
        n = len(self.ref)
        lo = np.column_stack(
            [np.searchsorted(x, y, "right") for x, y in zip(self.sorted.T, a.T)]
        )
        hi = np.column_stack(
            [n - np.searchsorted(x, y, "left") for x, y in zip(self.sorted.T, a.T)]
        )
        lo = -np.log((1 + lo) / (n + 1))
        hi = -np.log((1 + hi) / (n + 1))
        ec = np.maximum(
            np.maximum(lo, hi), -np.sign(self.sg - 1) * lo + np.sign(self.sg + 1) * hi
        ).sum(1)
        return np.column_stack((p, ec, knn))

    def scores(self, a):
        z = (self.raw(a) - self.mu) / self.sd
        return {"IF": z[:, 0], "PyODMax": z.max(1), "KNN": z[:, 2]}


def fit(name, a, tr, task):
    y = B[task][tr]
    if name == "Ridge":
        return Ridge(alpha=10).fit(a, np.log1p(Y[task][tr])).predict
    if name == "RF":
        m = RandomForestClassifier(
            n_estimators=80, max_depth=5, min_samples_leaf=3, n_jobs=1, random_state=42
        )
    elif name == "ENLogit":
        m = LogisticRegression(
            C=1,
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            max_iter=5000,
            random_state=42,
        )
    else:
        m = LogisticRegression(C=1, max_iter=1000)
    if len(set(y)) == 1:
        return lambda z: np.full(len(z), (y.sum() + 0.5) / (len(y) + 1))
    m.fit(a, y)
    return lambda z: m.predict_proba(z)[:, 1]


def aux(tr, ev, task, scheme, inner):
    def base(i, j):
        pp = Transform(i, "F01", "abs")
        fitm = fit("Logit", pp.a, i, task)
        score = np.clip(fitm(pp.apply(D.iloc[j], "A")), 1e-9, 1 - 1e-9)
        return np.log(score / (1 - score))

    offset = np.zeros(N)
    base_test = base(tr, ev)
    for i, j in inner:
        offset[j] = base(i, j)
    results = {}
    for f in ["F04", "F07"]:
        pre = Transform(tr, f, "abs")
        a = pre.a.copy()
        b = pre.apply(D.iloc[ev], "A")
        ix = [j for j, n in enumerate(cols[f]) if n != "GR"]
        a = a[:, ix]
        b = b[:, ix]
        for kind in ["OffsetLinear", "OffsetGAM"]:
            aa, bb = a, b
            if kind == "OffsetGAM":
                blocks = []
                query = []
                for j in range(a.shape[1]):
                    transformer = SplineTransformer(
                        n_knots=3,
                        degree=2,
                        include_bias=False,
                        extrapolation="constant",
                    )
                    z = transformer.fit_transform(a[:, [j]])
                    v = transformer.transform(b[:, [j]])
                    w = 0.25 if f == "F07" and j == len(ix) - 1 else 1.0
                    blocks.append((z - z.mean(0)) * w)
                    query.append((v - z.mean(0)) * w)
                aa = np.column_stack(blocks)
                bb = np.column_stack(query)

            def loss(beta):
                tan = np.tanh(aa @ beta / 0.5)
                z = offset[tr] + 0.5 * tan
                y = B[task][tr]
                v = np.logaddexp(0, z).sum() - np.dot(y, z) + 2.5 * np.dot(beta, beta)
                jac = aa.T @ ((expit(z) - y) * (1 - tan * tan)) + 5 * beta
                return v, jac

            opt = minimize(loss, np.zeros(aa.shape[1]), jac=True, method="L-BFGS-B")
            assert opt.success, opt.message
            correction = 0.5 * np.tanh(bb @ opt.x / 0.5)
            results[kind, f] = (expit(base_test + correction), correction)
    return results
