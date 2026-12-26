"""Alpha filtrations, signed boundaries and the optional gap comparison in Table S7."""

from collections import Counter
from math import sqrt

import gudhi
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh, splu

GRID = np.arange(40) / 5.0


def filtration(x, *, with_nullities=False):
    """Order each basis by birth, obtaining all prefixes from one filtration."""
    tree = gudhi.AlphaComplex(points=x, precision="safe").create_simplex_tree()
    if tree.num_vertices() != len(x):
        raise ValueError("Duplicate point")
    groups = [[(i,) for i in range(len(x))], [], [], []]
    times = [[], [], [], []]
    for simplex, r2 in tree.get_filtration():
        t = sqrt(max(0.0, r2))
        if t > GRID[-1]:
            break
        k = len(simplex) - 1
        if k:
            groups[k].append(tuple(simplex))
            times[k].append(t)
    counts = np.array([np.searchsorted(v, GRID, side="right") for v in times[1:]], dtype=np.int32)
    if not with_nullities:
        return groups, counts
    # Nullities locate spectral gaps and verify the worked example.
    tree.compute_persistence(homology_coeff_field=11, persistence_dim_max=True)
    betti = np.zeros((3, len(GRID)), np.int32)
    for k in range(3):
        b, d = np.sqrt(np.maximum(tree.persistence_intervals_in_dimension(k).reshape(-1, 2), 0)).T
        betti[k] = np.searchsorted(np.sort(b), GRID, side="right") - np.searchsorted(
            np.sort(d), GRID, side="right"
        )
    e, f, t = counts
    if np.any(len(x) - e + f - t != betti[0] - betti[1] + betti[2]) or betti.min() < 0:
        raise ValueError("Euler characteristic")
    return groups, np.vstack([betti, counts])


def boundaries(groups):
    result = []
    for k in (1, 2, 3):
        lo, hi = groups[k - 1 : k + 1]
        index = {s: i for i, s in enumerate(lo)}
        rows = np.fromiter(
            (index[s[:i] + s[i + 1 :]] for s in hi for i in range(k + 1)),
            count=len(hi) * (k + 1),
            dtype=np.int32,
        )
        data = np.tile([1.0, -1.0, 1.0, -1.0][: k + 1], len(hi))
        ptr = np.arange(len(hi) + 1, dtype=np.int32) * (k + 1)
        result.append((data, rows, ptr))
    return result


def prefix(maps, k, m, n):
    v, r, p = maps[k - 1]
    stop = (k + 1) * n
    return csc_matrix((v[:stop], r[:stop], p[: n + 1]), shape=(m, n), copy=False)


def dense(L, b):
    A = L.toarray(order="F")
    w = eigh(
        A,
        check_finite=False,
        overwrite_a=True,
        eigvals_only=True,
        subset_by_index=[max(0, b - 1), b],
    )
    if (b and abs(w[0]) > 1e-9) or not w[-1] > 1e-10:
        raise ValueError(("Dense rank mismatch", b, w, L.shape))
    return w[-1]


def gap(L, b, rng, stats):
    n = L.shape[0]
    if n == b:
        return 0.0
    if n <= 215 or b > 15:
        stats["dense"] += 1
        return dense(L, b)
    # The 3D Alpha complex is embedded in R^3. Ordinary Betti numbers here
    # are field-independent. Use the known nullity to locate the first
    # positive eigenvalue. Revert to a direct solve if ARPACK misses a zero.
    try:
        shift = -1.0e-4 if b else 0.0
        M = L
        if shift:
            M = L.copy()
            M.setdiag(M.diagonal() - shift)
        lu = splu(
            M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
        )
        inv = LinearOperator(L.shape, matvec=lu.solve, dtype=float)
        w, v = eigsh(
            L,
            k=b + 1,
            sigma=shift,
            which="LM",
            OPinv=inv,
            tol=1e-11,
            ncv=max(16, 2 * b + 6),
            maxiter=60,
            v0=rng.standard_normal(n),
        )
        res = np.linalg.norm(L @ v[:, -1] - w[-1] * v[:, -1])
        if (not b or max(abs(w[:-1])) < 1e-9) and w[-1] > 1e-10 and res < 2e-9:
            stats["sparse"] += 1
            stats["max_residual"] = max(float(res), stats["max_residual"])
            return w[-1]
    except (ArpackError, RuntimeError):
        pass
    stats["fallback"] += 1
    return dense(L, b)


def curves(points, seed=0):
    groups, raw = filtration(points, with_nullities=True)
    D = boundaries(groups)
    rng = np.random.default_rng(seed)
    stats = Counter()
    n = len(points)
    out = np.zeros((5, len(GRID)))
    out[:2] = raw[1:3]
    last = (0, 0, 0)
    for j, (e, f, t) in enumerate(raw[3:].T):
        if not e:
            continue
        out[2:, j] = out[2:, j - 1]
        if (e, f, t) == last:
            continue
        if e != last[0]:
            B1 = prefix(D, 1, n, e)
            out[2, j] = dense(B1 @ B1.T, int(raw[0, j]))
        if f != last[1] or e != last[0]:
            B2 = prefix(D, 2, e, f)
            if f:
                L1 = (B1.T @ B1 + B2 @ B2.T).tocsc()
                out[3, j] = gap(L1, int(raw[1, j]), rng, stats)
            else:
                out[3, j] = out[2, j]
        if f and (f != last[1] or t != last[2]):
            B3 = prefix(D, 3, f, t)
            L2 = (B2.T @ B2 + B3 @ B3.T).tocsc()
            out[4, j] = gap(L2, int(raw[2, j]), rng, stats)
        last = (e, f, t)
    if (
        not np.isfinite(out).all()
        or out.min() < 0
        or np.any(out[:, 0])
        or np.any(out[3] > out[2] + 1.0e-8)
        or np.any((out[2:] > 0) != (raw[[3, 3, 4]] > 0))
    ):
        raise ValueError("Invalid gap")
    return out, stats
