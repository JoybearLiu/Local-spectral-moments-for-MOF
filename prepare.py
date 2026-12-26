"""Build a private local design from the 2STD spreadsheets and CoRE ASR CIFs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from collections import Counter

import numpy as np
from threadpoolctl import threadpool_limits

from lsm import WORK, MODELS, GEOMETRY
from lsm.inputs import load_targets, check_cifs, cifs
from lsm.erph import erph, METALS
from lsm.structure import local_features, parse, example, stable_cell
from lsm.moments import descriptors
from lsm.neighborhoods import representatives

ZINC_EXAMPLE = "WIRMOB"  # CSD refcode in the article and Table S1

# Whole-array checksums permit a comparison without distributing feature vectors.
DIGEST = {
    "erph": "7ce59077610a01c4a583b0c374bb5a2fca1ceccc38461ba0bac464e8c4dea545",
    "local": "8a24050ddd3ec7bf1cdf1a80af40d324370e893e7903380139b12a12b51b8a35",
}


def save(file, **arrays):
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(file)


def cached(file, compute):
    if file.exists():
        with np.load(file) as z:
            return dict(z)
    result = compute()
    save(file, **result)
    return result


@threadpool_limits.wrap(limits=1)
def process(item):
    i, raw, batched, include_erph, controls = item
    # Keep local checkpoints outside the distributed code and resume interrupted runs.
    folder = WORK / "cache" / f"{i:05d}"
    st = None

    def structure():
        nonlocal st
        if st is None:
            st = parse(raw)
        return st

    def main_features():
        obj = structure()
        metals = Counter(site.specie.symbol for site in obj if site.specie.symbol in METALS)
        return dict(
            **local_features(stable_cell(raw, obj) if batched else obj, batched=batched),
            sites=[metals[m] for m in sorted(METALS)],
        )

    result = cached(folder / "local.npz", main_features)
    if include_erph:
        result.update(cached(folder / "erph.npz", lambda: dict(erph=erph(structure()))))
    if controls:
        for radius in (8, 10, 12):

            def control(r=radius):
                v = local_features(structure(), r, batched=False)
                return {
                    f"cut{r}": v["local"],
                    f"counts{r}": v["counts"],
                    f"vertices{r}": v["vertices"],
                }

            result.update(cached(folder / f"cut{radius}.npz", control))
    return result


@threadpool_limits.wrap(limits=1)
def gaps(item):
    i, raw, seed = item

    def compute():
        channels, _ = representatives(stable_cell(raw, parse(raw)), 10, batched=True)
        return {"gap": descriptors(channels, gaps=True, first_seed=seed)["gap"]}

    return cached(WORK / "cache" / f"{i:05d}" / "gap.npz", compute)["gap"]


def execute(fn, items, jobs, n, label):
    worker = ProcessPoolExecutor(jobs) if jobs > 1 else nullcontext()
    rows = []
    with worker as pool:
        it = pool.map(fn, items, chunksize=2) if pool else map(fn, items)
        for j, value in enumerate(it, 1):
            rows.append(value)
            if j % 100 == 0 or j == n:
                print(f"{label}: {j}/{n}", flush=True)
    return rows


def build(d, path, jobs, local_only, all_variants):
    ids = d["ids"]
    hrows = np.union1d(d["HN_rows"], d["HO_rows"])
    henry = set(hrows)
    # Earlier batches used matrix translations, the final batch applied one
    # image at a time. Both use site/image order and identical equivalence rules.
    batch = henry.union(d["UO_rows"])
    items = (
        (i, raw, i in batch, not local_only, all_variants and i in henry)
        for i, (_, raw) in enumerate(cifs(path, ids))
    )
    rows = execute(process, items, jobs, len(ids), "Structures")
    for key in ("counts", "local") if local_only else ("counts", "local", "erph"):
        d[key] = np.stack([v[key] for v in rows])
        if key in DIGEST:
            digest = sha256(d[key].astype("<f4").tobytes()).hexdigest()
            print(
                key,
                d[key].shape,
                "matches study" if digest == DIGEST[key] else "different from study (see DATA.md)",
                digest,
                flush=True,
            )
    sites = np.stack([v["sites"] for v in rows])
    keep = sites.sum(0) > 0
    env = dict(
        vertices=np.concatenate([v["vertices"] for v in rows]),
        counts=d["counts"],
        sites=sites[:, keep],
        metals=np.array(sorted(METALS))[keep],
        henry=hrows,
    )
    variants = {"rows": hrows}
    for key in ("first", "meanmax", "mediqr", "coarse"):
        variants[key] = np.stack([rows[i][key] for i in hrows])
    if all_variants:
        for r in (8, 10, 12):
            variants[f"cut{r}"] = np.stack([rows[i][f"cut{r}"] for i in hrows])
            env[f"counts{r}"] = np.stack([rows[i][f"counts{r}"] for i in hrows])
            env[f"vertices{r}"] = np.concatenate([rows[i][f"vertices{r}"] for i in hrows])
        env["unequal_columns"] = np.count_nonzero(variants["cut10"] != d["local"][hrows], axis=1)
        env["equal_rows"] = env["unequal_columns"] == 0
    save(GEOMETRY / "environments.npz", **env)
    save(MODELS / "variants.npz", **variants)
    if local_only:
        save(MODELS / "local_only.npz", local=d["local"], counts=d["counts"])
    else:
        save(MODELS / "design.npz", **d)
    if all_variants:
        offsets = np.r_[0, d["counts"][hrows].sum(1).cumsum()]
        inputs = (
            (int(i), raw, int(start))
            for i, start, (_, raw) in zip(hrows, offsets[:-1], cifs(path, ids[hrows]), strict=True)
        )
        variants["gap"] = np.stack(execute(gaps, inputs, jobs, len(hrows), "Spectral gaps"))
        save(MODELS / "variants.npz", **variants)
    print("Private working directory:", WORK)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", type=Path, help="Directory of eight 2STD workbooks")
    ap.add_argument("--cifs", type=Path, required=True, help="ASR zip or directory")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="Verify all labels and source CIFs without extracting descriptors",
    )
    mode.add_argument("--example", action="store_true", help="Prepare the WIRMOB example only")
    mode.add_argument(
        "--local-only",
        action="store_true",
        help="Recompute the local blocks without the global ERPH calculation",
    )
    mode.add_argument(
        "--all-variants",
        action="store_true",
        help="Also compute the independent cutoff and gap comparisons",
    )
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    if not args.example:
        if not args.targets:
            ap.error("--targets is required except with --example")
        d = load_targets(args.targets)
        d["cif_sha256"] = check_cifs(args.cifs, d["ids"])
        if args.check_only:
            return
    # The zinc example in the article uses the ASR naming convention.
    _, raw = next(cifs(args.cifs, [f"{ZINC_EXAMPLE}_clean"]))
    print("Prepared", example(raw), flush=True)
    if not args.example:
        build(d, args.cifs, args.jobs, args.local_only, args.all_variants)


if __name__ == "__main__":
    main()
