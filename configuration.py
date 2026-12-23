"""Compatibility checks for frozen selections. No identifiers are stored here."""

import ast
from strict_csv import read_table
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import pandas as pd

VERSION = "screening-3"
ORDER = ["fold", "task", "mode", "helper", "alpha"]
KEY = ORDER[:3]
FIELDS = ORDER + [
    "format",
    "scope",
    "scheme",
    "held_unit",
    "held_sha256",
    "n_train",
    "n_test",
    "input_sha256",
    "design_sha256",
    "split_sha256",
    "features_sha256",
    "config_sha256",
]


def digest(value):
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(value):
    """Preserve parsed precision. Treat blanks and signed zero consistently."""
    if pd.isna(value):
        return None
    x = float(value)
    check(math.isfinite(x), "Non-finite input")
    return (x or 0.0).hex()


def input_digest(df, measurements):
    """Include every measurement, even when a change leaves the median intact."""
    numeric_fields = measurements + ["U", "U_CC", "Mo_CC"]
    columns = [
        "sample_order",
        "tie_priority",
        "cal_priority",
        "Lithology",
    ] + numeric_fields
    records = []
    for row in df[columns].itertuples(index=False, name=None):
        records.append(
            digest(
                [
                    *(int(x) for x in row[:3]),
                    str(row[3]),
                    *(numeric(x) for x in row[4:]),
                ]
            )
        )
    return digest([columns, sorted(records)])


def feature_digest(columns, weights, alphas, helpers):
    # Include executable definitions, preprocessing, selection rules and tie logic.
    # Formatting, comments and local paths are irrelevant.
    code = {}
    for name in ("data", "models", "ordering", "selection", "strict_csv"):
        src = Path(__file__).with_name(name + ".py").read_text(encoding="utf-8")
        code[name] = ast.dump(ast.parse(src), include_attributes=False)
    return digest([columns, weights, alphas, helpers, code])


def read_choices(path, full):
    if not path:
        return None
    rows = read_table(path, FIELDS, {"fold", "held_unit", "n_train", "n_test"}, {"alpha"}, exact=True)
    for row in rows:
        check(row["format"] == VERSION, "Expected screening-3 format. Older choices are incompatible.")
        check(row["scope"] == ("all" if full else "fields"), "Scope differs. Check --all.")
    return rows


def order_units(d, units, rows):
    """Recover fold order by membership, even if all spatial labels changed."""
    partitions = {}
    for scheme in units:
        codes = {}
        for label, members in d.groupby(scheme, sort=False):
            codes[label] = digest(sorted(int(v) for v in members.sample_order))
        labels = list(codes)
        # Match integer ordering for numeric codes and use lexical order otherwise.
        try:
            labels.sort(key=lambda x: (int(x), str(x)))
        except ValueError:
            labels.sort(key=str)
        ordered = [codes[label] for label in labels]
        if rows is not None and (rows[0]["scope"] == "all" or scheme == "Coalfield"):
            pairs = {
                (r["held_unit"], r["held_sha256"])
                for r in rows
                if r["scheme"] == scheme
            }
            check(
                len(pairs) == len(codes)
                and {i for i, _ in pairs} == set(range(len(codes))),
                f"{scheme} holdout codes or membership are incomplete",
            )
            ordered = [v for _, v in sorted(pairs)]
            check(
                set(ordered) == set(codes.values()),
                f"{scheme} held-out membership differs",
            )
        lookup = {v: i for i, v in enumerate(ordered)}
        d[scheme] = d[scheme].map({k: lookup[v] for k, v in codes.items()})
        # Non-active partitions are still checked, independently of their names.
        partitions[scheme] = sorted(ordered)
    return digest(partitions)


def metadata(d, folds, inner, full, inputs, partition, features):
    order = d.sample_order.to_numpy()

    def members(ix):
        return [int(i) for i in order[ix]]

    info = {}
    for k, (scheme, held, tr, te) in enumerate(folds):
        if not full and scheme != "Coalfield":
            continue
        split = [
            members(tr),
            members(te),
            [[members(i), members(j)] for i, j in inner[k]],
        ]
        info[k] = dict(
            format=VERSION,
            scope="all" if full else "fields",
            scheme=scheme,
            held_unit=int(held),
            held_sha256=digest(sorted(members(te))),
            n_train=len(tr),
            n_test=len(te),
            input_sha256=inputs,
            split_sha256=digest(split),
            features_sha256=features,
        )
    design = digest(
        [
            partition,
            [
                [k, v["scheme"], v["held_unit"], v["split_sha256"]]
                for k, v in info.items()
            ],
        ]
    )
    for row in info.values():
        row["design_sha256"] = design
    return info


def config_digest(rows):
    return digest(
        sorted([[r[col] for col in FIELDS if col != "config_sha256"] for r in rows])
    )


def validate(rows, info, helpers, alphas):
    if rows is None:
        return None
    expected = set(product(info, ("U", "Mo"), ("A", "B")))
    keys = {tuple(r[x] for x in KEY) for r in rows}
    check(
        len(rows) == len(keys) == len(expected) and keys == expected,
        "Missing, repeated or unexpected fold/task/mode keys",
    )
    for row in rows:
        check(
            row["helper"] in helpers and row["alpha"] in alphas,
            "Invalid helper or GR weight",
        )
        for field, value in info[row["fold"]].items():
            check(
                value == row[field],
                f"Configuration mismatch in {field} at fold {row['fold']}",
            )
    check(
        {r["config_sha256"] for r in rows} == {config_digest(rows)},
        "Configuration contents changed. Reselect with no --choices.",
    )
    return pd.DataFrame(rows)[ORDER].set_index(KEY, verify_integrity=True)


def export_choices(choices, info):
    rows = []
    for k, task, mode, helper, alpha in choices:
        row = dict(zip(ORDER, [int(k), task, mode, helper, float(alpha)]))
        rows.append({**row, **info[k]})
    fingerprint = config_digest(rows)
    for row in rows:
        row["config_sha256"] = fingerprint
    return pd.DataFrame(rows, columns=FIELDS)
