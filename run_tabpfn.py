"""Optional Mo screening comparator. Requires an authorized local TabPFN v2 checkpoint."""

import runtime
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

CHECKPOINT_SHA256 = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise PermissionError("This comparator uses a local checkpoint only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path(__file__).with_name("SIMULATED.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("tabpfn_output"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Authorized local v2 classifier checkpoint",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also withhold localities and sampling groups",
    )
    opt = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O.")
    if opt.output.exists():
        parser.error("Use a new output directory.")
    if not opt.input.is_file():
        parser.error("Missing measurements.")
    if not opt.checkpoint.is_file():
        parser.error("Supply the local checkpoint. This script does not download it.")
    with opt.checkpoint.open("rb") as h:
        if hashlib.file_digest(h, "sha256").hexdigest() != CHECKPOINT_SHA256:
            parser.error(
                "Checkpoint differs from the specified v2 reference. No model was loaded."
            )
    sys.addaudithook(offline)
    with runtime.staging(opt.output, parser) as stage:
        os.environ.update(
            MEASUREMENTS=str(opt.input),
            OUTPUT_DIR=str(stage),
            SCREEN_ALL="1" if opt.all else "0",
            SCREEN_CHOICES="",
            TABPFN_DISABLE_TELEMETRY="1",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            DO_NOT_TRACK="1",
        )
        from data import preflight
        preflight(optional=True)
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["TABPFN_STATE_DIR"] = tmp
            try:
                import torch
                import tabpfn
            except ImportError:
                parser.error(
                    "Install the optional dependencies in a separate environment. See README.md."
                )
            if tabpfn.__version__ != "6.4.1":
                parser.error("This comparator targets tabpfn 6.4.1.")
            if not torch.cuda.is_available():
                parser.error("The reference implementation requires CUDA-enabled PyTorch.")
            print(
                "Optional comparator",
                tabpfn.__version__,
                torch.__version__,
                torch.version.cuda,
            )
            runtime.report_pools()
            table = evaluate(opt, tabpfn.TabPFNClassifier)
        table.to_csv(
            stage / "tabpfn_screening.csv",
            index=False,
            encoding="utf-8-sig",
            na_rep="NA",
        )
    print("Finished", len(table), "aggregate rows")


def evaluate(opt, classifier):
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score
    from data import D, FOLDS, B, Y, TIE, BUD, L, Transform
    from ordering import ranking, weights, budget_count

    rows = []
    for k, (scheme, _, tr, te) in enumerate(FOLDS):
        if not opt.all and scheme != "Coalfield":
            continue
        print(k, scheme, flush=True)
        y = B["Mo"][tr]
        pre = Transform(tr, "F04", "absolute")
        query = pre.apply(D.iloc[te], "A")
        if len(np.unique(y)) == 1:
            score = np.full(len(te), (y.sum() + 0.5) / (len(y) + 1))
        else:
            model = classifier(
                model_path=opt.checkpoint.resolve(),
                device="cuda",
                n_estimators=2,
                n_preprocessing_jobs=1,
                random_state=42,
            )
            model.fit(pre.a, y)
            score = model.predict_proba(query)[:, 1]
        if not np.all(np.isfinite(score)):
            raise ValueError("Nonfinite classifier score")
        cc = Y["Mo"][te]
        rank = ranking(score, TIE[te])
        by_lith = [np.flatnonzero(L[te] == l) for l in sorted(set(L[te]))]
        local_rank = np.empty_like(rank)
        for ix in by_lith:
            local_rank[ix] = ranking(score[ix], TIE[te[ix]])
        rho = spearmanr(cc, score).statistic if np.ptp(cc) and np.ptp(score) else np.nan
        for threshold in (2, 5, 10):
            truth = cc > threshold
            ap = average_precision_score(truth, score) if truth.any() else np.nan
            auc = roc_auc_score(truth, score) if 0 < truth.sum() < len(te) else np.nan
            for budget in BUD:
                count = budget_count(len(te), budget)
                quota = np.zeros(len(te), bool)
                expected = 0.0
                for ix, amount in zip(by_lith, weights(by_lith, count)):
                    quota[ix] = local_rank[ix] <= amount
                    expected += amount * truth[ix].mean()
                for allocation, flag, baseline in [
                    ("common", rank <= count, count * truth.mean()),
                    ("quota", quota, expected),
                ]:
                    assert flag.sum() == count
                    rows.append(
                        (
                            scheme,
                            threshold,
                            budget,
                            allocation,
                            len(te),
                            truth.sum(),
                            count,
                            (truth & flag).sum(),
                            baseline,
                            ap,
                            auc,
                            rho,
                        )
                    )
    keys = ["scheme", "cut", "budget", "allocation"]
    fields = "n positives sent hits expected AP AUC rho".split()
    out = (
        pd.DataFrame(rows, columns=keys + fields)
        .groupby(keys)
        .agg({n: ("mean" if n in ("AP", "AUC", "rho") else "sum") for n in fields})
        .reset_index()
    )
    out["Recall"] = out.hits / out.positives.replace(0, np.nan)
    out["Precision"] = out.hits / out.sent
    out["Lift_batch"] = out.hits / out.expected.replace(0, np.nan)
    return out


if __name__ == "__main__":
    main()
