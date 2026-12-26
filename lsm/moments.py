"""LSM features of a set of channel-specific representative point clouds."""

import numpy as np

from .spectrum import boundaries, curves, filtration


def incidence_sum(rows, degree, sizes):
    """Z_j at each radius from the ordered row indices of the boundary B_j.

    The r-th incidence of a facet with d previous cofaces adds 2d+1 to
    its squared degree. Summing one additional j for each of the j+1
    facets adds j(j+1) per simplex. A stable sort preserves the time
    order of incidences within each facet. Undo the sort before sampling.
    """
    if not len(rows):
        return np.zeros_like(sizes, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    facets = rows[order]
    pos = np.arange(len(order))
    starts = np.r_[True, facets[1:] != facets[:-1]]
    previous = pos - np.maximum.accumulate(np.where(starts, pos, 0))
    increments = np.empty_like(previous)
    increments[order] = 2 * previous + 1 + degree
    cumulative = np.r_[0, increments.cumsum()]
    return cumulative[(degree + 1) * sizes]


def adjacent_sum(z):
    """Add the up and down terms. The down term is zero in degree 0."""
    result = z.copy()
    result[1:] += z[:-1]
    return result


def local_statistics(points):
    """Return integer second and first traces on the 40 radii."""
    groups, sizes = filtration(points)
    sizes = sizes.astype(np.int64)
    contributions = np.stack(
        [
            incidence_sum(rows, j, sizes[j - 1])
            for j, (_, rows, _) in enumerate(boundaries(groups), 1)
        ]
    )
    first = adjacent_sum(np.arange(2, 5)[:, None] * sizes)
    return adjacent_sum(contributions), first


def quartiles(values):
    return np.quantile(values, [0.25, 0.75], axis=0, method="linear")


def descriptors(channels, *, gaps=False, first_seed=0, traces=None):
    """Pool distinct environments equally, separately for each of three channels.

    Entries in channels are lists of (vertices, 3) Cartesian arrays.
    All moment curves are divided by the representative's own vertex count.
    Spectral gaps are unnormalized.
    Pass a list as traces to retain the unpooled integer squared traces.
    """
    if len(channels) != 3 or any(len(ch) == 0 for ch in channels):
        raise ValueError(
            "Expected carbon, donor and heavy-atom channels with at least one cloud each"
        )
    blocks = {key: [] for key in ("local", "first", "meanmax", "mediqr", "coarse")}
    if gaps:
        blocks["gap"] = []
    seed = first_seed
    for cloud_list in channels:
        second, first, gap_curves = [], [], []
        for x in cloud_list:
            tr2, tr1 = local_statistics(x)
            if traces is not None:
                traces.append(tr2)
            second.append(tr2 / len(x))
            first.append(tr1 / len(x))
            if gaps:
                gap_curves.append(curves(x, seed)[0][2:5])
            seed += 1
        values = np.stack(second)
        lo, med, hi = np.quantile(values, [0.25, 0.5, 0.75], axis=0, method="linear")
        q = np.stack([lo, hi])
        blocks["local"].append(q)
        blocks["first"].append(quartiles(first))
        blocks["meanmax"].append(np.stack([values.mean(axis=0), values.max(axis=0)]))
        blocks["mediqr"].append(np.stack([med, hi - lo]))
        blocks["coarse"].append(q[..., ::2])
        if gaps:
            blocks["gap"].append(quartiles(gap_curves))
    return {key: np.asarray(value, dtype=np.float32).ravel() for key, value in blocks.items()}
