"""Validate raw text before constructing a typed data frame."""
import csv
import math
import re
from pathlib import Path

DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
INTEGER = re.compile(r"[+-]?[0-9]+")


def read_table(path, required, integers, decimals, optional=(), exact=False):
    name = Path(path).name
    out = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = None
        try:
            for cells in reader:
                pos = f"{name}, line {reader.line_num}"
                for i, cell in enumerate(cells, 1):
                    if "\0" in cell:
                        raise ValueError(f"{pos}, column {i}: NUL")
                if header is None:
                    header = cells
                    for i, key in enumerate(header, 1):
                        if not key.strip() or key != key.strip() or key in header[:i-1]:
                            raise ValueError(f"{pos}, column {i}: empty, padded or repeated header")
                    missing = sorted(set(required) - set(header))
                    if missing:
                        raise ValueError(f"{pos}, missing columns {', '.join(missing)}")
                    if exact and len(required) != len(header):
                        raise ValueError(f"{pos}, unexpected columns")
                    continue
                if len(cells) != len(header):
                    raise ValueError(f"{pos}, expected {len(header)} columns, got {len(cells)}")
                row = dict(zip(header, cells))
                for key in required:
                    s = row[key]
                    loc = f"{pos}, column {key}"
                    if s == "" and key in optional:
                        row[key] = math.nan
                    elif not s or s != s.strip():
                        raise ValueError(f"{loc}: blank or padded field")
                    elif key in integers:
                        if not INTEGER.fullmatch(s) or len(s) > 20 or not -(2**63) <= int(s) < 2**63:
                            raise ValueError(f"{loc}: expected signed 64-bit integer")
                        row[key] = int(s)
                    elif key in decimals:
                        if not DECIMAL.fullmatch(s) or not math.isfinite(float(s)):
                            raise ValueError(f"{loc}: expected finite decimal")
                        v = float(s)
                        if (key in ("U", "U_CC", "Mo_CC", "RES") and v < 0) or (key == "DEN" and v <= 0):
                            raise ValueError(f"{loc}: outside permitted range")
                        row[key] = v
                out.append(row)
        except (csv.Error, UnicodeError):
            raise ValueError(f"{name}, near line {reader.line_num}: invalid CSV or UTF-8") from None
    if not out:
        raise ValueError(f"{name}: missing header or records")
    return out