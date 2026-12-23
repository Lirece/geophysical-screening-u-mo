from ordering import budget_count
from models import *
from sklearn.metrics import average_precision_score
from collections import defaultdict


HELP = ["Logit", "Ridge", "RF", "PyODMax"]


def order(p, ids):
    return np.lexsort((TIE[ids], -p))


def components(i, j, task):
    pre = Transform(i, "F04", "abs")
    a = pre.a
    b = pre.apply(D.iloc[j], "A")
    g = gr(i, j, task)
    refg = gr(i, i, task)
    out = {}
    for m in HELP:
        if m == "PyODMax":
            ds = Detect(a, i, task)
            z = ds.scores(np.vstack((a, b)))[m]
            ref, p = z[: len(a)], z[len(a) :]
        else:
            est = fit(m, a, i, task)
            ref = est(a)
            p = est(b)
        for mode in ["A", "B"]:
            out[mode, m] = (percentile(g, refg, mode), percentile(p, ref, mode), g, p)
    return out


def work(args):
    stage, k = args
    sc, held, tr, ev = FOLDS[k]
    inn = INNER[k]
    rows = []
    tunes = []

    def add(
        task, mode, model, f, background, score, alpha=np.nan, helper="-", extra=None
    ):
        assert len(score) == len(ev) and np.isfinite(score).all()
        rows.append(
            pd.DataFrame(
                dict(
                    fold=k,
                    i=ev,
                    task=task,
                    mode=mode,
                    model=model,
                    feature=f,
                    background=background,
                    score=score,
                    alpha=alpha,
                    helper=helper,
                    logit_delta=np.nan if extra is None else extra,
                )
            )
        )

    for task in ["U", "Mo"]:
        if stage == "fusion":
            cv = defaultdict(list)
            directions = defaultdict(list)
            for i, j in inn:
                out = components(i, j, task)
                y = B[task][j]
                n = budget_count(len(j), 20)

                def assess(p):
                    return (
                        y[order(p, j)[:n]].sum(),
                        average_precision_score(y, p) if y.sum() else np.nan,
                        int(y.sum()),
                    )

                for (mode, m), (g, p, raw_gr, raw_model) in out.items():
                    for alpha in ALPHAS:
                        cv[mode, m, alpha].append(
                            assess(
                                raw_gr
                                if alpha == 1
                                else raw_model
                                if alpha == 0
                                else fuse(g, p, alpha)
                            )
                        )
                if task == "Mo":
                    for direction in ["two-sided", "direct"]:
                        directions[direction].append(
                            assess(gr(i, j, task, direction == "direct"))
                        )

            def summary(v):
                a = np.array(v)
                aps = a[:, 1]
                return (a[:, 0].sum(), np.nanmean(aps) if np.isfinite(aps).any() else 0)

            sparse = (
                sum(x[2] for x in next(iter(cv.values()))) < 5
                or sum(x[2] > 0 for x in next(iter(cv.values()))) < 2
            )
            out = components(tr, ev, task)
            for mode in ["A", "B"]:
                for m in HELP:
                    for alpha in ALPHAS:
                        g, p = out[mode, m][:2]
                        add(
                            task,
                            mode,
                            "Fusion",
                            "F04",
                            "absolute",
                            fuse(g, p, alpha),
                            alpha,
                            m,
                        )
                        hits, ap = summary(cv[mode, m, alpha])
                        tunes.append((k, task, mode, m, alpha, hits, ap, sparse))
                    a = (
                        1.0
                        if sparse
                        else max(ALPHAS, key=lambda v: summary(cv[mode, m, v]))
                    )
                    add(
                        task,
                        mode,
                        "FusionSelected",
                        "F04",
                        "absolute",
                        fuse(*out[mode, m][:2], a),
                        a,
                        m,
                    )
                keys = [(a, m) for a in ALPHAS for m in HELP]
                a, m = (
                    keys[0]
                    if sparse
                    else max(keys, key=lambda x: summary(cv[mode, x[1], x[0]]))
                )
                add(
                    task,
                    mode,
                    "FusionJointSelected",
                    "F04",
                    "absolute",
                    fuse(*out[mode, m][:2], a),
                    a,
                    m,
                )
                if task == "Mo":
                    d = (
                        "two-sided"
                        if sparse
                        else max(directions, key=lambda v: summary(directions[v]))
                    )
                    add(
                        task,
                        mode,
                        "GR_inner",
                        "F01",
                        "absolute",
                        gr(tr, ev, task, d == "direct"),
                        helper=d,
                    )
                    for v in directions:
                        hit, ap = summary(directions[v])
                        tunes.append(
                            (k, task, mode, "GR_" + v, np.nan, hit, ap, sparse)
                        )

    return pd.concat(rows), tunes
