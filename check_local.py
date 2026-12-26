"""Check all four WIRMOB donor clouds using matrices and explicit simplex pairs."""

import csv
from itertools import combinations
from math import sqrt

import gudhi
import numpy as np

from lsm import GEOMETRY, OUTPUT

HERE = GEOMETRY
eq = np.testing.assert_array_equal


def filtration(points):
    alpha = gudhi.AlphaComplex(points=points, precision="safe").create_simplex_tree()
    return [(tuple(s), sqrt(max(0.0, r2))) for s, r2 in alpha.get_filtration()]


def simplices(filt, radius):
    cells = [[], [], [], []]
    for s, r in filt:
        if r <= radius:
            cells[len(s) - 1].append(s)
    return cells


def boundary(rows, cols):
    index = {s: i for i, s in enumerate(rows)}
    B = np.zeros((len(rows), len(cols)), dtype=np.int64)
    for i, s in enumerate(cols):
        for h in range(len(s)):
            B[index[s[:h] + s[h + 1 :]], i] = (-1) ** h
    return B


def laplacians(B):
    return [B[k].T @ B[k] + B[k + 1] @ B[k + 1].T for k in range(3)]


def local_sum(cells, B):
    # Evaluate the local formula twice, from compressed up operators
    # and from eigenvalues of the full relative Laplacians alone.
    sums = np.zeros(3, dtype=np.int64)
    spectral = np.zeros(3)
    full = np.zeros(3)
    for (v,) in cells[0]:
        ids = [[i for i, s in enumerate(basis) if v in s] for basis in cells]
        rel = [np.zeros((0, 1), dtype=np.int64)]
        rel.extend(B[j][np.ix_(ids[j - 1], ids[j])] for j in (1, 2, 3))
        a = 0.0
        for k, L in enumerate(laplacians(rel)):
            w = np.linalg.eigvalsh(L)
            s = np.sum(w * w + w)
            full[k] += s
            a = s - a
            up = rel[k + 1] @ rel[k + 1].T
            direct = np.trace(up @ up) + np.trace(up)
            np.testing.assert_allclose(a, direct, atol=1e-8, rtol=0)
            sums[k] += direct
            spectral[k] += a / (k + 1)
    eq(sums % np.arange(1, 4), 0)
    z = sums // np.arange(1, 4)
    # V S_k = k Z_k + (k+1) Z_{k+1} before pooling (Section 3.2).
    np.testing.assert_allclose(full, sums + np.r_[0, sums[:2]], atol=1e-8, rtol=0)
    s0, s1, s2 = full
    np.testing.assert_allclose(
        [s0, (s0 + s1) / 2, (2 * s2 + s1 - s0) / 6], z + np.r_[0, z[:2]], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        spectral + np.r_[0, spectral[:2]], z + np.r_[0, z[:2]], atol=1e-8, rtol=0
    )
    return z + np.r_[0, z[:2]]


def check_site_two(col, cells, B, L, pairs):
    """Verify the star and first triangle at the second donor site (Methods)."""
    if col == 5:  # 1.0 angstrom
        star = [0, 1, 3, 12, 14]
        eq(cells[1], [(0, i) for i in star[1:]])
        C = B[1][star]
        eq(C, np.vstack([-np.ones(4), np.eye(4)]))
        eq(L[0][np.ix_(star, star)], C @ C.T)
        eq(L[1], C.T @ C)
        np.testing.assert_allclose(np.linalg.eigvalsh(L[0]), [0] * 15 + [1] * 3 + [5], atol=1e-10)
        np.testing.assert_allclose(np.linalg.eigvalsh(L[1]), [1] * 3 + [5], atol=1e-10)
        assert L[2].size == 0
    if 5 <= col <= 8:
        eq(
            [len(c) for c in cells],
            [[19, 4, 0, 0], [19, 10, 0, 0], [19, 11, 1, 0], [19, 24, 4, 0]][col - 5],
        )
    if 5 <= col <= 7:
        eq(pairs[0], [6, 9, 14][col - 5])
    if col == 7:  # 1.4 angstrom
        eq(cells[2], [(0, 3, 4)])
        eq(L[2], [[3]])


def audit(cells, ref, ordinary, site, col):
    n = [len(x) for x in cells]
    eq(n[1:], ordinary[3:])
    B = [np.zeros((0, n[0]), dtype=np.int64)]
    B.extend(boundary(cells[j - 1], cells[j]) for j in (1, 2, 3))
    for j in (1, 2, 3):
        eq(B[j - 1] @ B[j], 0)
    matrices = laplacians(B)
    for k, L in enumerate(matrices):
        w = np.linalg.eigvalsh(L)
        eq(np.sum(np.abs(w) < 1e-8), ordinary[k])
        eq(np.trace(L @ L), ref[k])
        np.testing.assert_allclose(w @ w, ref[k], atol=1e-8, rtol=0)
    z, pairs = [0], []
    for j in (1, 2, 3):
        deg = np.abs(B[j]).sum(1)
        z.append(int(deg @ deg) + j * (j + 1) * n[j])
        # Two distinct j-simplices share a facet exactly when j vertices coincide.
        count = sum(len(a & b) == j for a, b in combinations(map(set, cells[j]), 2))
        eq((j + 1) ** 2 * n[j] + 2 * count, z[j])
        eq(int(np.sum(deg * (deg - 1) // 2)), count)
        pairs.append(count)
    eq(np.add(z[:3], z[1:]), ref)
    eq(local_sum(cells, B), ref)
    if site == 1:
        check_site_two(col, cells, B, matrices, pairs)
    return pairs


def main():
    with np.load(HERE / "wirmob.npz") as z:
        data = dict(z)
    eq(np.diff(data["offsets"]), data["records"][:, 2])
    eq(data["records"][:, 2], [19, 19, 17, 19])
    np.testing.assert_allclose(data["grid"], np.arange(40) / 5, rtol=0, atol=1e-12)
    eq(data["traces"].shape, [4, 3, 40])
    eq(data["traces"][1, :, 5:8].T, [[28, 28, 0], [58, 58, 0], [72, 81, 9]])
    records = []
    example = []
    variances = []
    for i, (lo, hi) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:])):
        filt = filtration(data["xyz"][lo:hi])
        first_triangle = min(radius for s, radius in filt if len(s) == 3)
        if i == 1:
            assert round(first_triangle, 3) == 1.337
        else:
            assert first_triangle > 1.4
        for col, r in enumerate(data["grid"]):
            # The worked boundary matrix uses lexicographic simplex order.
            cells = [sorted(basis) for basis in simplices(filt, r)]
            trace = data["traces"][i, :, col]
            pairs = audit(cells, trace, data["ordinary"][i, :, col], i, col)
            if i == 1 and col == 7:
                before = simplices(filt, data["grid"][col - 1])
                assert set(cells[1]) - set(before[1]) == {(0, 4)}
            records.append([i + 1, r, *map(len, cells), *pairs, *trace, *(trace / len(cells[0]))])
            if i == 1 and np.isclose(r, 1.4):
                z = np.arange(2, 5) ** 2 * np.array(list(map(len, cells[1:]))) + 2 * np.array(pairs)
                weighted = np.arange(1, 4) * z
                eq(weighted + np.r_[0, weighted[:2]], [72, 90, 18])
                eq(data["traces"][i, :, col], [72, 81, 9])
            if i < 2 and np.isclose(r, 6.6):
                eq([len(c) for c in cells], [19, 79, 104, 43])
                eq(data["ordinary"][i, :3, col], [1, 0, 0])
                eq(data["xyz"][lo], np.zeros(3))
                eq(sum(0 in e for e in cells[1]), 9)
                counts = [np.abs(boundary(cells[j - 1], cells[j])).sum(1) for j in (1, 2, 3)]
                d2 = counts[1]
                eq(
                    [d2.sum(), sum(d2 == 1), d2.max(), sum(d2 == 8)],
                    [[312, 2, 7, 0], [312, 4, 8, 1]][i],
                )
                variances.append([q.var() for q in counts])
                example.append(pairs)
    eq(example, [[605, 525, 70], [629, 544, 72]])
    np.testing.assert_allclose(np.subtract(variances[1], variances[0]), [48 / 19, 38 / 79, 4 / 104])
    delta = np.subtract(example[1], example[0])
    eq(2 * (delta + np.r_[0, delta[:2]]), data["traces"][1, :, 33] - data["traces"][0, :, 33])
    print("At 6.6 A, unordered pair counts for sites 1 and 2:", example)
    curves = data["traces"] / data["records"][:, 2, None, None]
    eq(np.quantile(curves, [0.25, 0.75], axis=0), data["quartiles"])
    assert (np.diff(curves, axis=2) >= 0).all()
    np.testing.assert_allclose(curves[:, 2, 7], [0, 9 / 19, 0, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(data["quartiles"][:, 2, 7], [0, 9 / 76], rtol=0, atol=1e-12)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "wirmob.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "site",
                "radius_A",
                "V",
                "E",
                "F",
                "C",
                "P1",
                "P2",
                "P3",
                "trace0",
                "trace1",
                "trace2",
                "M0",
                "M1",
                "M2",
            ]
        )
        writer.writerows(records)
    with (OUTPUT / "wirmob_quartiles.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["radius_A", "q25_M0", "q25_M1", "q25_M2", "q75_M0", "q75_M1", "q75_M2"])
        for j, r in enumerate(data["grid"]):
            writer.writerow([r, *data["quartiles"][:, :, j].ravel()])
    print("Verified 4 representatives x 40 radii x 3 degrees = 480 traces and both quartiles.")


if __name__ == "__main__":
    main()
