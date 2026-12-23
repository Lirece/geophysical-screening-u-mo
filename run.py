"""Spatial screening. The default example is entirely simulated."""

import runtime
import argparse, os, itertools
from pathlib import Path
import configuration as config

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument(
    "--input", type=Path, default=Path(__file__).with_name("SIMULATED.csv")
)
cli.add_argument("--output", type=Path, default=Path("demo_output"))
cli.add_argument(
    "--all", action="store_true", help="Also run locality and sampling-group holdouts"
)
cli.add_argument(
    "--choices", type=Path, help="Refit a user-supplied, frozen configuration"
)
arg = cli.parse_args()
if not arg.input.is_file():
    cli.error("Missing measurements")
if arg.output.exists():
    cli.error("Use a new output directory")
if arg.choices is not None and not arg.choices.is_file():
    cli.error("Missing configuration file")
if not __debug__:
    cli.error("Run Python without -O")
with runtime.staging(arg.output, cli, arg.choices is not None) as stage:
    os.environ.update(
        MEASUREMENTS=str(arg.input),
        OUTPUT_DIR=str(stage),
        SCREEN_ALL="1" if arg.all else "0",
        SCREEN_CHOICES=str(arg.choices) if arg.choices else "",
    )
    from selection import *
    signature = config.feature_digest(cols, weights, ALPHAS, HELP)
    layout = config.metadata(
            D, FOLDS, INNER, FULL_RUN, INPUT_DIGEST, PARTITIONS, signature
        )
    settings = config.validate(SAVED, layout, HELP, ALPHAS)
    preflight()
    runtime.report_pools()
    import ordering, stress
    from quantitative import predict_u
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score, r2_score

    print("Full inner selection" if settings is None else "Validated fixed choices")
    scores = []

    choices = []
    rf = []
    for k, (scheme, held, tr, te) in enumerate(FOLDS):
        if not arg.all and scheme != "Coalfield":
            continue
        print(k, scheme, flush=True)
        n = len(te)
        rf.append(
            pd.DataFrame(
                dict(
                    scheme=scheme,
                    obs=D.U.to_numpy()[te],
                    pred=predict_u(D.iloc[tr], D.iloc[te]),
                )
            )
        )
        if settings is None:
            fits, _ = work(("fusion", k))
            selected = fits.query("model=='FusionJointSelected'").drop_duplicates(
                ["task", "mode"]
            )
            table = selected.set_index(["fold", "task", "mode"], verify_integrity=True)
        else:
            table = settings

        def record(task, mode, method, v):
            assert np.isfinite(v).all()
            r = ordering.ranking(v, TIE[te])
            a = pd.DataFrame(
                dict(
                    scheme=scheme,
                    fold=k,
                    task=task,
                    mode=mode,
                    method=method,
                    rank=r,
                    i=te,
                    rank_score=v,
                )
            )
            groups = [np.flatnonzero(L[te] == l) for l in sorted(set(L[te]))]
            for ix in groups:
                a.loc[ix, "lith_rank"] = ordering.ranking(v[ix], TIE[te[ix]])
            for b in BUD:
                q = ordering.budget_count(n, b)
                a["common" + str(b)] = r <= q
                a["quota" + str(b)] = False
                for ix, take in zip(groups, ordering.weights(groups, q)):
                    a.loc[ix, "quota" + str(b)] = a.loc[ix, "lith_rank"] <= take
                assert a["quota" + str(b)].sum() == q
            scores.append(a)

        offsets = aux(tr, np.r_[te, tr], "U", scheme, INNER[k])
        u = offsets["OffsetLinear", "F04"][0]
        for f in cols:
            pre = Transform(tr, f, "absolute")
            pred = fit("Ridge", pre.a, tr, "Mo")(
                np.vstack([pre.apply(D.iloc[te], "A"), pre.a])
            )
            if f == "F05":
                mo = pred
            record("Mo", "A", "Ridge_" + f, pred[:n])
            if f in ("F05", "F06"):
                record("Mo", "B", "Ridge_" + f, pred[:n])
        for task in ("U", "Mo"):
            comp = components(tr, te, task)
            for mode in ("A", "B"):
                row = table.loc[k, task, mode]
                m, alpha = row.helper, row.alpha
                assert m in HELP and alpha in ALPHAS
                choices.append((k, task, mode, m, alpha))
                g, p, raw_g, raw_p = comp[mode, m]
                v = raw_g if alpha == 1 else raw_p if alpha == 0 else fuse(g, p, alpha)
                record(task, mode, "Inner", v)
                record(task, mode, "GR", raw_g)
                if task == "U":
                    record(task, mode, "OffsetLinear_F04", u[:n])
                    record(task, mode, "OffsetGAM_F04", offsets["OffsetGAM", "F04"][0][:n])
                else:
                    record(task, mode, "HighGR", gr(tr, te, "Mo", True))
                if task == "U":
                    pre = Transform(tr, "F01", "absolute")
                    record(
                        task,
                        mode,
                        "GR_Logit",
                        fit("Logit", pre.a, tr, task)(pre.apply(D.iloc[te], mode)),
                    )
                    continue
                for bg in ("absolute", "field"):
                    pre = Transform(tr, "F05", bg)
                    b = pre.apply(D.iloc[te], mode)
                    vals = Detect(pre.a, tr, task).scores(np.vstack([b, pre.a]))["PyODMax"]
                    record(task, mode, "PyODMax_" + bg, vals[:n])
        for mode in ("A", "B"):
            pre = Transform(tr, "F04", "absolute")
            mat = np.vstack([pre.apply(D.iloc[te], mode), pre.a])
            parts = []
            for task in ("U", "Mo"):
                values = fit("Logit", pre.a, tr, task)(mat)
                record("Joint", mode, task + "_only", values[:n])
                parts.append(percentile(values[:n], values[n:], mode))
            for name, func in [("MeanRank", np.mean), ("MaxRank", np.max)]:
                record("Joint", mode, name, func(parts, axis=0))
            for name in ["RF", "Logit"]:
                record("Joint", mode, name, fit(name, pre.a, tr, "Joint")(mat)[:n])
            record("Joint", mode, "GR_Mo", gr(tr, te, "Mo"))
            record("Joint", mode, "GR", gr(tr, te, "U"))
            record(
                "Joint",
                mode,
                "EqualPercentile",
                (percentile(u[:n], u[n:], mode) + percentile(mo[:n], mo[n:], mode)) / 2,
            )

    z = pd.concat(scores, ignore_index=True)
    write(config.export_choices(choices, layout), "choices.csv")
    w = pd.concat(rf)
    out = []
    for scheme, y in w.groupby("scheme"):
        e = y.pred - y.obs
        out.append(
            (
                scheme,
                len(y),
                r2_score(y.obs, y.pred),
                abs(e).mean(),
                np.sqrt((e**2).mean()),
                spearmanr(y.obs, y.pred).statistic,
            )
        )
    write(
        pd.DataFrame(out, columns="scheme n R2 MAE RMSE Spearman".split()),
        "quantitative.csv",
    )
    ridge = z[z.method.str.startswith("Ridge_")].copy()
    ridge["feature"] = ridge.method.str[-3:]
    ridge["model"] = "Ridge"
    stress.run(ridge)

    records = []
    keys = ["scheme", "task", "mode", "method"]
    for group, part in z.groupby(keys + ["fold"]):
        sc, t, mode, method, k = group
        ix = part.i.values
        cc = (np.maximum(Y["U"], Y["Mo"]) if t == "Joint" else Y[t])[ix]
        score = part.rank_score.values
        rho = spearmanr(cc, score).statistic if np.ptp(cc) and np.ptp(score) else np.nan
        for cut in (2, 5, 10):
            truth = cc > cut
            ap = average_precision_score(truth, score) if truth.any() else np.nan
            auc = roc_auc_score(truth, score) if np.unique(truth).size == 2 else np.nan
            for b, alloc in itertools.product(BUD, ["common", "quota"]):
                sent = part[alloc + str(b)].values
                expected = sent.sum() * truth.mean()
                if alloc == "quota":
                    expected = sum(
                        sent[L[ix] == l].sum() * truth[L[ix] == l].mean()
                        for l in sorted(set(L[ix]))
                    )
                records.append(
                    (
                        *group,
                        cut,
                        b,
                        alloc,
                        CF[ix[0]],
                        len(ix),
                        truth.sum(),
                        sent.sum(),
                        (sent & truth).sum(),
                        expected,
                        ap,
                        auc,
                        rho,
                    )
                )
    raw = pd.DataFrame(
        records,
        columns=keys
        + " fold cut budget allocation field n positives sent hits expected AP AUC rho".split(),
    )
    grouping = keys + ["cut", "budget", "allocation"]
    a = (
        raw.groupby(grouping)
        .agg({c: "mean" if c in ("AP", "AUC", "rho") else "sum" for c in raw.columns[9:]})
        .reset_index()
    )
    a["Recall"] = a.hits / a.positives.replace(0, np.nan)
    a["Precision"] = a.hits / a.sent
    a["Lift_batch"] = a.hits / a.expected.replace(0, np.nan)
    f = raw.groupby(grouping + ["field"])[["n", "positives", "sent"]].sum()
    f["field_expectation"] = f.sent * f.positives / f.n
    a = a.merge(
        f.groupby(grouping).field_expectation.sum().reset_index(), validate="one_to_one"
    )
    a["Lift_CF"] = a.hits / a.field_expectation.replace(0, np.nan)
    write(a, "screening.csv")
    overlap = []
    for (sc, mode), part in z.groupby(["scheme", "mode"]):
        for b in BUD:

            def chosen(t, m):
                return set(
                    part.loc[
                        (part.task == t) & (part.method == m) & part["common" + str(b)], "i"
                    ]
                )

            u = chosen("U", "OffsetLinear_F04")
            mo = chosen("Mo", "Ridge_F05")
            joint = chosen("Joint", "EqualPercentile")
            high = chosen("Joint", "GR")
            assert len(u) == len(mo) == len(joint) == len(high)
            count = lambda ids: int(B["Joint"][list(ids)].sum())
            overlap.append(
                (
                    sc,
                    mode,
                    b,
                    len(u),
                    len(u & mo),
                    len(u | mo),
                    count(u | mo),
                    count(joint),
                    count(high),
                )
            )
    write(
        pd.DataFrame(
            overlap,
            columns="scheme mode budget quota intersection union union_hits equal_hits high_GR_hits".split(),
        ),
        "overlap.csv",
    )
    # Fixed OOF selection. Resample whole fields, paired for hit differences.
    nf = len(np.unique(CF))
    draw = np.random.default_rng(42).integers(nf, size=(2000, nf))
    sequences = np.array(list(itertools.product(range(nf), repeat=nf))) if nf <= 5 else None
    out = []
    for group, rows in raw.groupby(grouping):
        sc, t, mode, method, cut, budget, alloc = group
        if sc != "Coalfield" or alloc != "common":
            continue
        base = raw[
            (raw.scheme == sc)
            & (raw.task == t)
            & (raw["mode"] == mode)
            & (raw.cut == cut)
            & (raw.budget == budget)
            & (raw.method == "GR")
            & (raw.allocation == alloc)
        ]
        diff = rows.set_index("field").hits - base.set_index("field").hits
        v = diff.sort_index().values[draw].mean(axis=1)
        out.append((*group, "mean_hits_minus_GR", len(v), *np.percentile(v, [2.5, 97.5])))
        if t in ("U", "Mo") and sequences is not None:
            block = rows.sort_values("field")
            num = block.hits.values[sequences].sum(1)
            den = block.positives.values[sequences].sum(1)
            v = num[den > 0] / den[den > 0]
            interval = np.percentile(v, [2.5, 97.5]) if len(v) else [np.nan, np.nan]
            out.append((*group, "recall_enumeration", len(v), *interval))
    write(
        pd.DataFrame(out, columns=grouping + ["measure", "valid", "low", "high"]),
        "uncertainty.csv",
    )
print("Finished", N, "parents", len(choices), "choices", len(a), "summaries")
