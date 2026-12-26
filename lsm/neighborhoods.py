"""Periodic point clouds, with exact distance-matrix matching within each channel.

The anchor role, atom types and rounded pairwise distances define equivalence.
The first site in each class supplies the coordinates used for the filtration.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist, squareform

from .erph import DONORS, METALS

DIST_STEP = 1e-6
COORD_TOL = 1e-8


@dataclass
class Environment:
    # Index zero is the unique anchor. The other sites are partners, even if
    # they happen to be periodic copies of that same metal.
    symbols: tuple[str, ...]
    xyz: np.ndarray

    @property
    def key(self):
        """Necessary invariants only. A bucket match is NOT an equivalence test."""
        radii = np.rint(cdist(self.xyz[:1], self.xyz[1:])[0] / DIST_STEP).astype(np.int32)
        return self.symbols[0], tuple(sorted(zip(self.symbols[1:], radii.tolist())))


@dataclass
class LabeledDistances:
    matrix: np.ndarray
    colors: tuple

    @classmethod
    def from_environment(cls, env):
        # 2 * 10 A / 1e-6 A is well within int32.
        d = squareform(np.rint(pdist(env.xyz) / DIST_STEP).astype(np.int32))
        rows = np.sort(d, axis=1)
        colors = tuple(
            (i == 0, atom, int(d[0, i]), row.tobytes())
            for i, (atom, row) in enumerate(zip(env.symbols, rows))
        )
        return cls(d, colors)


def equivalent(a: LabeledDistances, b: LabeledDistances):
    """Test the paper's canonical-code equality by an exact bijection search.

    Each point must have the same role, element, radial distance and row
    multiset as its partner. In tied classes test *all* pairwise distances
    under one common permutation, including distances between partners.
    """
    if a.colors == b.colors and np.array_equal(a.matrix, b.matrix):
        return True
    if Counter(a.colors) != Counter(b.colors):
        return False
    bins = defaultdict(list)
    for j, color in enumerate(b.colors):
        bins[color].append(j)
    targets = [bins[color] for color in a.colors]
    order = sorted(range(len(targets)), key=lambda i: len(targets[i]))
    permutation = np.empty(len(order), dtype=int)
    # The proposed ordering normally resolves even large crystals immediately.
    pools = {k: iter(v) for k, v in bins.items()}
    for i in order:
        permutation[i] = next(pools[a.colors[i]])
    if np.array_equal(a.matrix, b.matrix[np.ix_(permutation, permutation)]):
        return True
    # Iterative backtracking avoids a recursion-depth limit for dense cores.
    used = set()
    stack = [iter(targets[order[0]])]
    while stack:
        depth = len(stack) - 1
        i = order[depth]
        for j in stack[-1]:
            if j in used:
                continue
            if all(a.matrix[i, h] == b.matrix[j, permutation[h]] for h in order[:depth]):
                permutation[i] = j
                used.add(j)
                if depth + 1 == len(order):
                    return True
                stack.append(iter(targets[order[depth + 1]]))
                break
        else:
            stack.pop()
            if stack:
                used.remove(permutation[order[depth - 1]])
    return False


class Classes:
    """Representatives for just one MOF and one chemical channel."""

    def __init__(self):
        self.reps = []
        self.members = []
        self.buckets = defaultdict(list)
        self.matrices = {}

    def add(self, env, site):
        candidates = self.buckets[env.key]
        new_matrix = None
        if candidates:
            new_matrix = LabeledDistances.from_environment(env)
            for i in candidates:
                if i not in self.matrices:
                    self.matrices[i] = LabeledDistances.from_environment(self.reps[i])
                if equivalent(new_matrix, self.matrices[i]):
                    self.members[i].append(site)
                    return
        index = len(self.reps)
        if new_matrix is not None:
            self.matrices[index] = new_matrix
        candidates.append(index)
        self.reps.append(env)
        self.members.append([site])


def deduplicate(xyz, symbols):
    """Indices retained in anchor-first order after collapsing coincident sites."""
    remove = set()
    for i, j in sorted(cKDTree(xyz).query_pairs(COORD_TOL)):
        if symbols[i] != symbols[j]:
            raise ValueError("Different elements occupy the same position")
        if i not in remove:
            remove.add(j)
    return [i for i in range(len(xyz)) if i not in remove]


def representatives(structure, cutoff=10.0, *, batched=True):
    """Return three lists of representative clouds and their metal-site classes."""
    if not structure.is_ordered:
        raise ValueError("Only ordered structures are supported")
    symbols = [s.specie.symbol for s in structure]
    anchors = [i for i, atom in enumerate(symbols) if atom in METALS]
    if not anchors:
        raise ValueError("No selected metal sites")
    cell = np.asarray(structure.lattice.matrix, dtype=float)
    # Match the original non-fused conversion of fractional sites to Cartesian
    # coordinates. A BLAS dot product may fuse multiply-adds on other platforms.
    if batched:
        frac = structure.frac_coords
        sites = frac[:, 0, None] * cell[0] + frac[:, 1, None] * cell[1] + frac[:, 2, None] * cell[2]
    else:
        sites = np.asarray([s.coords for s in structure])
    groups = [Classes() for _ in range(3)]
    retained = [[], [], []]
    for center in anchors:
        origin = sites[center]
        key0 = (center, (0, 0, 0))
        sphere = structure.get_sites_in_sphere(
            origin, cutoff, include_index=True, include_image=True
        )
        keys = {
            (int(s.index), tuple(np.rint(s.image).astype(int)))
            for s in sphere
            if symbols[s.index] != "H"
        }
        keys = [key0, *sorted(keys - {key0})]
        atoms = [symbols[i] for i, _ in keys]
        base = sites[[i for i, _ in keys]]
        shifts = np.asarray([im for _, im in keys], dtype=float)
        # Keep site/image order. For the independent cutoff control, apply
        # translations one at a time after classifying environments.
        xyz = base + shifts @ cell - origin
        if np.max(np.linalg.norm(xyz, axis=1)) > cutoff + 1.0e-7:
            raise ValueError("Inconsistent periodic image")
        for ch, group in enumerate(groups):
            candidates = [0] + [
                j
                for j, a in enumerate(atoms)
                if j and ((ch == 0 and a == "C") or (ch == 1 and a in DONORS) or ch == 2)
            ]
            labels = [atoms[j] for j in candidates]
            coords = xyz[candidates]
            keep = deduplicate(coords, labels)
            env = Environment(tuple(labels[i] for i in keep), coords[keep])
            group.add(env, center)
            if len(group.reps) > len(retained[ch]):
                order = sorted((candidates[j] for j in keep), key=keys.__getitem__)
                if batched:
                    pts = xyz[order]
                else:
                    pts = np.stack([base[i] + shifts[i] @ cell - origin for i in order])
                retained[ch].append(pts)
    return retained, [g.members for g in groups]
