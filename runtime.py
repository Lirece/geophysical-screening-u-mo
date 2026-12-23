"""CLI bootstrap. Import before any numerical packages."""
import os
for key in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
    os.environ[key + "_NUM_THREADS"] = "1"

import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def report_pools():
    from threadpoolctl import threadpool_info
    fields = ("internal_api", "version", "num_threads", "architecture", "threading_layer")
    print("Pool limits", json.dumps([{k: x.get(k) for k in fields}
                                     for x in threadpool_info()]), file=sys.stderr, flush=True)


def commit(src, dest):
    if os.path.lexists(dest):
        raise FileExistsError("Use a new output directory")
    if sys.platform.startswith("linux"):
        import ctypes
        # Linux rename without replacement, even for a concurrent empty directory.
        lib = ctypes.CDLL(None, use_errno=True)
        if not hasattr(lib, "renameat2"):
            raise OSError("A libc with renameat2 is required on Linux")
        if lib.renameat2(-100, os.fsencode(src), -100, os.fsencode(dest), 1):
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    else:
        os.rename(src, dest)


@contextmanager
def staging(dest, parser, frozen=False):
    tmp = None
    try:
        if os.path.lexists(dest):
            raise FileExistsError("Use a new output directory")
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = Path(tempfile.mkdtemp(prefix=".screening-", dir=dest.parent))
        yield tmp
        commit(tmp, dest)
        tmp = None
    except (OSError, ValueError, ArithmeticError, AssertionError) as exc:
        hint = " Reselect without --choices after checking inputs." if frozen else ""
        parser.error((str(exc) or "Numerical check failed") + hint)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp)