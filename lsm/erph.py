"""Element-resolved persistent homology of finite supercells (SI Section S1)."""

import numpy as np

GROUPS = {
    "C0": "Li Na K Rb Cs Fr Be Mg Ca Sr Ba Ra Al Ga In Tl Sn Pb Bi".split(),
    "C1": (
        "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg "
        "Rf Db Sg Bh Hs Mt Ds Rg Cn La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
        "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
    ).split(),
    "C2": "B Si Ge As Sb Te Po".split(),
    "C3": "F Cl Br I At".split(),
    "C4": ["H"],
    "C5": ["C"],
    "C6": ["N", "P"],
    "C7": ["O", "S", "Se"],
}

METALS = frozenset(GROUPS["C0"] + GROUPS["C1"])
DONORS = frozenset("N O S Se P F Cl Br I".split())
ERPH_GRID = np.arange(250) / 10


def betti_curves(points, grid=ERPH_GRID):
    """Three Betti curves of an Alpha complex, evaluated on the physical length grid."""
    import gudhi

    curves = np.zeros((3, len(grid)), dtype=np.int32)
    if len(points) == 0:
        return curves
    tree = gudhi.AlphaComplex(
        points=np.unique(points, axis=0), precision="safe"
    ).create_simplex_tree()
    tree.compute_persistence(homology_coeff_field=11, persistence_dim_max=True)
    for dim in range(3):
        intervals = tree.persistence_intervals_in_dimension(dim)
        if len(intervals):
            lengths = np.sqrt(np.maximum(intervals, 0.0))
            born = np.searchsorted(np.sort(lengths[:, 0]), grid, side="right")
            dead = np.searchsorted(np.sort(lengths[:, 1]), grid, side="right")
            curves[dim] = born - dead
    return curves


def replication_counts(axes):
    """Number of copies along each lattice axis for the 64 angstrom target."""
    return np.maximum(1, np.rint(64.0 / axes).astype(int))


def finite_supercell(structure):
    """Replicate a half-open cell in fractional space before converting to Cartesian coordinates."""
    if not structure.is_ordered:
        raise ValueError("disordered or partially occupied structure")
    axes = np.asarray(structure.lattice.abc)
    fractional = np.asarray(structure.frac_coords) % 1.0
    if (
        not len(fractional)
        or not np.isfinite(fractional).all()
        or not np.isfinite(axes).all()
        or (axes <= 0).any()
    ):
        raise ValueError("empty structure, invalid lattice or non-finite coordinates")
    # Both faces represent the same site. A Cartesian round-trip followed by % 1
    # can send a tiny negative number to the opposite face of a *finite* supercell.
    tol = 1.0e-12
    fractional[(fractional <= tol) | (fractional >= 1.0 - tol)] = 0.0
    repeats = replication_counts(axes)
    shifts = np.indices(tuple(repeats), dtype=int).reshape(3, -1).T
    sites = (fractional[:, None, :] + shifts).reshape(-1, 3)
    a, b, c = structure.lattice.matrix
    points = sites[:, 0, None] * a + sites[:, 1, None] * b + sites[:, 2, None] * c
    elements = np.repeat([s.specie.symbol for s in structure], len(shifts))
    return elements, points, repeats, axes * repeats


def erph(structure):
    """Flatten group, degree and radius in that order, with radius fastest."""
    elements, points, _, _ = finite_supercell(structure)
    unknown = set(elements) - set().union(*GROUPS.values())
    if unknown:
        raise ValueError(f"Elements absent from Table S1: {sorted(unknown)}")
    clouds = [points[np.isin(elements, group)] for group in GROUPS.values()] + [points]
    return np.stack([betti_curves(x) for x in clouds]).astype(np.float32).ravel()
