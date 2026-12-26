"""Create descriptors and the WIRMOB numerical example from locally supplied CIFs."""

from hashlib import sha256
import warnings

import numpy as np

from . import GEOMETRY
from .erph import erph
from .moments import descriptors, quartiles, local_statistics
from .neighborhoods import representatives
from .spectrum import filtration, GRID


def parse(raw):
    from pymatgen.core import Structure

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Issues encountered while parsing CIF.*")
        return Structure.from_str(raw.decode("utf-8-sig"), fmt="cif", primitive=False)


def stable_cell(raw, st):
    """Reconstruct the conventional pymatgen basis with reproducible trigonometry.

    Round each elementary function to binary64 before the next arithmetic step.
    Small differences between math libraries can affect nearly cospherical sites.
    """
    import re
    import mpmath as mp
    from pymatgen.core import Lattice, Structure

    tags = dict(
        re.findall(r"(?im)^\s*_cell_(?:length|angle)_(\w+)\s+([0-9.]+)", raw.decode("utf-8-sig"))
    )
    params = [float(tags[k]) for k in ("a", "b", "c", "alpha", "beta", "gamma")]
    a, b, c = params[:3]
    angles = np.radians(params[3:])

    def cosine(t, bits):
        # Emulate rounding in the original coordinate pipeline with guard
        # bits before binary64 conversion, including near-orthogonal axes.
        # Fixed globally by comparing geometry, independently of any labels.
        with mp.workprec(56 if abs(t - np.pi / 2) < 1.0e-12 else bits):
            value = mp.cos(float(t))
        return float(value)

    with mp.workprec(100):
        ca, cb, cg = [cosine(t, 60) for t in angles]
        sa, sb = [float(mp.sin(float(t))) for t in angles[:2]]
        theta = float(mp.acos(max(-1.0, min(1.0, (ca * cb - cg) / (sa * sb)))))
        ct, ss = cosine(theta, 59), float(mp.sin(theta))
    cell = np.array([[a * sb, 0, a * cb], [-b * sa * ct, b * sa * ss, b * ca], [0, 0, c]])
    if not np.allclose(cell, st.lattice.matrix, rtol=0, atol=1.0e-9):
        raise ValueError("The supplied CIF does not use the expected conventional axes.")
    return Structure(Lattice(cell), st.species, st.frac_coords)


def local_features(st, cutoff=10, *, batched=True, gaps=False, seed=0):
    channels, classes = representatives(st, cutoff, batched=batched)
    features = descriptors(channels, gaps=gaps, first_seed=seed)
    sizes = np.array([len(x) for clouds in channels for x in clouds], dtype=int)
    counts = np.array([len(c) for c in classes], dtype=int)
    return dict(**features, vertices=sizes, counts=counts)


def extract(raw, cutoff=10, local_only=False):
    st = parse(raw)
    features = local_features(st, cutoff, batched=False)
    result = {key: features[key] for key in ("counts", "local")}
    if not local_only:
        result["erph"] = erph(st)
    return result


def example(raw):
    """Construct the four donor clouds and trace arrays used by check_local.py."""
    st = stable_cell(raw, parse(raw))
    channels, classes = representatives(st, 10, batched=True)
    clouds = channels[1]
    records, traces, ordinary = [], [], []
    for cloud, sites in zip(clouds, classes[1], strict=True):
        center = np.flatnonzero(np.all(cloud == 0, axis=1)).item()
        records.append([sites[0], center, len(cloud), len(sites)])
        traces.append(local_statistics(cloud)[0])
        ordinary.append(filtration(cloud, with_nullities=True)[1])
    sizes = np.array([len(x) for x in clouds])
    GEOMETRY.mkdir(exist_ok=True, parents=True)
    dest = GEOMETRY / "wirmob.npz"
    np.savez_compressed(
        dest,
        xyz=np.concatenate(clouds),
        offsets=np.r_[0, sizes.cumsum()],
        records=records,
        ordinary=ordinary,
        traces=traces,
        grid=GRID,
        quartiles=quartiles(np.array(traces) / sizes[:, None, None]),
        lattice=st.lattice.matrix,
        species=[s.specie.symbol for s in st],
        cif_hash=sha256(raw).hexdigest(),
    )
    return dest
