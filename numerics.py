"""Check WIRMOB trace identities. Add --benchmark to measure the three algorithms.
Run with a single BLAS thread. By default this only verifies the stored results.
"""

import gc
import json
import sys
import time
import tracemalloc
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

import check_local as cl
from lsm import GEOMETRY, OUTPUT

DATA = OUTPUT
eq = np.testing.assert_array_equal


def relative(cells, b):
    s = np.zeros(3)
    for (v,) in cells[0]:
        ii = [[i for i, x in enumerate(group) if v in x] for group in cells]
        rel = [np.empty((0, 1), int)] + [b[j][np.ix_(ii[j - 1], ii[j])] for j in range(1, 4)]
        for j, lap in enumerate(cl.laplacians(rel)):
            w = np.linalg.eigvalsh(lap)
            s[j] += w @ w + w.sum()
    a, b, c = s
    return np.array([a, (a + b) / 2, (2 * c + b - a) / 6])


def matrices(cells, dtype):
    return [np.zeros((0, len(cells[0])), dtype)] + [
        cl.boundary(cells[k - 1], cells[k]).astype(dtype, copy=False) for k in (1, 2, 3)
    ]


def direct(filts, grid, eigen):
    out = np.zeros((len(filts), 3, len(grid)))
    for i, fil in enumerate(filts):
        for j, r in enumerate(grid):
            b = matrices(cl.simplices(fil, r), float)
            for k, lap in enumerate(cl.laplacians(b)):
                if eigen:
                    w = np.linalg.eigvalsh(lap)
                    out[i, k, j] = w @ w
                else:
                    out[i, k, j] = np.sum(lap * lap)
    return out


def sweep(filts, grid):
    out = np.zeros((len(filts), 3, len(grid)), dtype=np.int64)
    for i, fil in enumerate(filts):
        counts = [Counter() for _ in range(3)]
        j = 0
        for s, r in fil:
            k = len(s) - 1
            if not k:
                continue
            while j < len(grid) and r > grid[j]:
                j += 1
            if j == len(grid):
                break
            add = k * (k + 1)
            d = counts[k - 1]
            for h in range(k + 1):
                face = s[:h] + s[h + 1 :]
                add += 2 * d[face] + 1
                d[face] += 1
            out[i, k - 1, j] += add
    out = out.cumsum(2)
    out[:, 1:] += out[:, :2].copy()
    return out


def verify(data, f):
    grid = data["grid"]
    traces = data["traces"].astype("int64")
    allchecks = np.zeros((5, *traces.shape))
    for i, fil in enumerate(f):
        for j, r in enumerate(grid):
            cells = cl.simplices(fil, r)
            b = matrices(cells, np.int64)
            for k in range(1, 4):
                eq(b[k - 1] @ b[k], 0)
            for k, lap in enumerate(cl.laplacians(b)):
                w = np.linalg.eigvalsh(lap)
                eq(sum(np.abs(w) < 1e-8), data["ordinary"][i, k, j])
                allchecks[:3, i, k, j] = np.trace(lap @ lap), np.sum(lap * lap), w @ w
            allchecks[3, i, :, j] = relative(cells, b)
    allchecks[4] = sweep(f, grid)
    errors = np.max(abs(allchecks - traces), axis=(1, 3))
    eq(errors[[0, 1, 4]], 0)
    assert errors.max() < 1.0e-8
    eq(
        np.quantile(traces / data["records"][:, 2, None, None], [0.25, 0.75], axis=0),
        data["quartiles"],
    )
    print("Maximum absolute trace errors by degree and method\n", errors)
    return dict(
        names=["trace", "frobenius", "eigenvalues", "relative", "incidences"],
        errors=errors.tolist(),
    )


def benchmark(data, filts):
    methods = {
        "Eigenvalues": lambda: direct(filts, data["grid"], True),
        "Frobenius": lambda: direct(filts, data["grid"], False),
        "Incidences": lambda: sweep(filts, data["grid"]),
    }
    for fn in methods.values():
        np.testing.assert_allclose(fn(), data["traces"], atol=1e-8, rtol=0)
    result = {k: dict(ms=[], kib=[]) for k in methods}
    for i in range(12):
        for name in np.roll(list(methods), i):
            fn = methods[name]
            gc.collect()
            start = time.perf_counter_ns()
            fn()
            result[name]["ms"].append((time.perf_counter_ns() - start) / 1e6)
    for i in range(3):
        for name, fn in methods.items():
            gc.collect()
            tracemalloc.start()
            fn()
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            result[name]["kib"].append(peak / 1024)
    for k, v in result.items():
        print(k, np.quantile(v["ms"], [0.25, 0.5, 0.75]), np.median(v["kib"]))
    return result


def main():
    data = dict(np.load(GEOMETRY / "wirmob.npz"))
    filts = [cl.filtration(data["xyz"][a:b]) for a, b in zip(data["offsets"], data["offsets"][1:])]
    assert len(filts) == 4 and data["traces"].shape == (4, 3, 40)
    results = verify(data, filts)
    if "--benchmark" in sys.argv:
        results["timings"] = benchmark(data, filts)
        results["python"] = sys.version
        results["numpy"] = np.__version__
        results["gudhi"] = cl.gudhi.__version__
        DATA.mkdir(exist_ok=True, parents=True)
        (DATA / "numerics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
