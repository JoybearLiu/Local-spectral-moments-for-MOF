"""Recalculate the published metrics and write numerical results as CSV files."""

import argparse
from pathlib import Path
import csv
import json

import numpy as np
from numpy.testing import assert_array_equal as eq

from lsm import GEOMETRY, OUTPUT, PREDICTIONS, PRIMARY, REFERENCE, TASKS, VARIANTS
from lsm.erph import GROUPS, replication_counts
from lsm.model import (
    partitions,
    stored_scores,
    design,
    model_input,
    matrix_digest,
    GBT,
    SEEDS,
    SPLITS,
)
from lsm.inputs import task_info, load_targets

CODES = TASKS
DEST = OUTPUT / "published"
# Published sample sizes in the order of TASKS. Labels in the input files retain
# their physical units. Apply the paper's scale only to the indicated summaries.
REFN = [4744, 5036, 5132, 5241, 5056, 5223, 5192, 5097]
SCALE = [1e7, 1e7, 100, 100, 1e5, 1e5, 1e5, 1e5]


def read(file):
    with file.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(key, rows):
    with (DEST / (key + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def metric(y, p):
    res = p - y
    return (
        1 - (res**2).sum(-1) / ((y - y.mean(-1, keepdims=True)) ** 2).sum(-1),
        abs(res).mean(-1),
        np.sqrt((res**2).mean(-1)),
    )


def dataset(data):
    rows, bins = [], []
    for i, x in enumerate(data):
        y = x["labels"] * SCALE[i]
        lo, q1, median, q3, hi = np.quantile(y, [0, 0.25, 0.5, 0.75, 1])
        rows.append(
            dict(
                task=CODES[i],
                n_published=REFN[i],
                n=len(y),
                tested=len(np.unique(x["test"])),
                minimum=lo,
                q25=q1,
                median=median,
                q75=q3,
                maximum=hi,
                mean=y.mean(),
                sd=y.std(ddof=1),
            )
        )
        # Use the same bin edges for both gases of a given property.
        edges = np.linspace(0, [100, 120, 60, 60][i // 2], 21)
        counts, _ = np.histogram(y, bins=edges)
        eq(counts.sum(), len(y))
        bins.extend(
            dict(task=CODES[i], lower=a, upper=b, count=n, percent=100 * n / len(y))
            for a, b, n in zip(edges[:-1], edges[1:], counts, strict=True)
        )
    write("Table_S3", rows)
    write("target_histograms", bins)


def literature():
    lit = read(REFERENCE / "benchmarks.csv")
    benchmarks = []
    for key, label in [
        ("source", "Source"),
        ("scratch", "Scratch"),
        ("erph", "ERPH"),
        ("itt", "ITT"),
    ]:
        values = [float(row[key]) for row in lit]
        benchmarks.append(
            dict(method=label, **dict(zip(CODES, values, strict=True)), mean=np.mean(values))
        )
    write("Table_S4", benchmarks)


def environments():
    with np.load(GEOMETRY / "environments.npz") as archive:
        a = dict(archive)
    vertices, counts, sites = a["vertices"], a["counts"], a["sites"]
    channels = np.repeat(np.tile(np.arange(3), len(counts)), counts.ravel())
    clouds, distribution = [], []
    for j, label in enumerate(("carbon", "donor", "heavy", "all")):
        x = vertices[channels == j] if j < 3 else vertices
        cc = counts[:, j] if j < 3 else counts.ravel()
        names = ("min", "p25", "median", "p75", "p95", "max")
        q = np.quantile(x, [0, 0.25, 0.5, 0.75, 0.95, 1])
        clouds.append(
            dict(
                channel=label,
                clouds=len(x),
                **dict(zip(names, q, strict=True)),
                anchor_only=(x == 1).sum(),
                m1=(cc == 1).sum(),
                m2=(cc == 2).sum(),
            )
        )
        if j < 3:
            freq = np.bincount(np.minimum(6, cc), minlength=7)[1:]
            eq(freq.sum(), len(counts))
            distribution.extend(
                dict(
                    channel=label,
                    environments=str(m) if m < 6 else "6+",
                    frameworks=n,
                    percent=100 * n / len(counts),
                )
                for m, n in enumerate(freq, 1)
            )
    write("Table_S5", clouds)
    write("environment_counts", distribution)
    total = (sites > 0).sum(0)
    order = np.argsort(-total, kind="stable")
    write(
        "metals",
        [dict(symbol=a["metals"][i], frameworks=total[i], sites=sites[:, i].sum()) for i in order],
    )
    if "counts10" not in a:
        return
    cutoffs = []
    for r in (8, 10, 12):
        v = a[f"vertices{r}"]
        eq(len(v), a[f"counts{r}"].sum())
        cutoffs.append(dict(cutoff_A=r, clouds=len(v), median_vertices=np.median(v)))
    write("cutoff_clouds", cutoffs)
    print("Metals, sites, multi-metal MOFs:", len(order), sites.sum(), sum((sites > 0).sum(1) > 1))
    print(
        "Changed class counts, matched structures and changed entries:",
        np.any(counts[a["henry"]] != a["counts10"], axis=1).sum(),
        a["equal_rows"].sum(),
        a["unequal_columns"].sum(),
    )


def numerical():
    """Summarize the reference measurements, independent of local BLAS timings."""
    z = json.loads((REFERENCE / "numerics.json").read_text(encoding="utf8"))
    err = np.array(z["errors"])
    assert err.max() < 1.0e-8
    eq(err[[0, 1, 4]], 0)
    write(
        "Table_S6",
        [
            dict(method=name, k0=a, k1=b, k2=c)
            for name, (a, b, c) in zip(z["names"], err, strict=True)
        ],
    )
    rows = []
    for name, v in z["timings"].items():
        lo, med, hi = np.quantile(v["ms"], [0.25, 0.5, 0.75])
        rows.append(
            dict(
                method=name,
                q25_ms=lo,
                median_ms=med,
                q75_ms=hi,
                median_peak_KiB=np.median(v["kib"]),
            )
        )
    write("Table_S12", rows)


def pairs(scores):
    # Average model seeds first. The overall row pools 8 tasks x 10 split means.
    er, ls = (np.array([m[k].mean(1) for m in scores]) for k in ("erph", "lsm"))
    gain = ls - er
    print("Mean R2 for ERPH and LSM:", er.mean(), ls.mean())
    print("Overall, adsorption and diffusion gains:", gain.mean(), gain[:4].mean(), gain[4:].mean())
    print("LSM wins against ERPH:", (gain > 0).sum(), "of", gain.size)
    rows = []
    for i, code in enumerate((*CODES, "Overall")):
        ix = i if i < len(CODES) else slice(None)
        g = gain[ix]
        lo, q1, q3, hi = np.quantile(g, [0, 0.25, 0.75, 1], method="linear")
        rows.append(
            dict(
                task=code,
                ERPH=er[ix].mean(),
                LSM=ls[ix].mean(),
                gain=g.mean(),
                sd=g.std(ddof=1),
                minimum=lo,
                maximum=hi,
                wins=(g > 0).sum(),
                splits=g.size,
                q25=q1,
                q75=q3,
            )
        )
    write("Table_S8", rows)


def variants(scores):
    """Use model seed 13 in every comparison. Rebuilt cutoffs share cut10 as control."""

    def row(method, reference="lsm"):
        result = dict(
            method=method, reference=reference, local_columns=360 if method == "coarse" else 720
        )
        for code, sc in zip(CODES[:2], scores[:2], strict=True):
            v = sc[method][:, 0]
            delta = v - sc[reference][:, 0]
            result[code + "_r2"] = v.mean()
            result[code + "_gain"] = delta.mean()
            result[code + "_wins"] = int(sum(delta > 0)) if method != reference else "Ref."
        return result

    write("Table_S7", [row(m) for m in ("lsm", "first", "gap", "meanmax", "mediqr")])
    write("Table_S11", [row("lsm"), row("coarse"), *[row(f"cut{r}", "cut10") for r in (10, 8, 12)]])
    print(
        "10 A repeat minus original:",
        [float(np.mean(s["cut10"][:, 0] - s["lsm"][:, 0])) for s in scores[:2]],
    )


def paper_tables(metrics):
    """Use unrounded task summaries and the same rounding as the article."""
    from decimal import ROUND_HALF_UP, Decimal

    def fmt(value, digits=2):
        result = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
        return str(result if result else abs(result))

    literature = read(REFERENCE / "benchmarks.csv")
    info = task_info()
    perf, published, paired, sizes = [], [], [], []
    for i, code in enumerate(CODES):
        n = int(info[code]["n"])
        r2, mae, rmse = metrics[i]["lsm"].transpose(2, 0, 1)
        local = r2.mean(axis=1).mean()
        baseline = metrics[i]["erph"][:, :, 0].mean(axis=1).mean()
        assert code == literature[i]["task"]
        perf.append(
            dict(
                task=code,
                MOFs=n,
                R2=fmt(local),
                SD=fmt(r2.mean(1).std(ddof=1)),
                MAE=fmt(mae.mean() * SCALE[i]),
                RMSE=fmt(rmse.mean() * SCALE[i]),
            )
        )
        sizes.append(
            dict(
                task=code,
                MOFs=n,
                **dict(
                    zip(("train", "validation", "test"), map(len, partitions(n, 23)), strict=True)
                ),
            )
        )
        published.append(
            [float(literature[i][k]) for k in ("source", "scratch", "erph", "itt")] + [local]
        )
        paired.append([baseline, local, local - baseline])
    names = [*CODES, "Overall mean"]

    def rows(values, keys, places):
        totals = np.mean(values, axis=0)
        return [
            dict(
                task=key,
                **{k: fmt(v, 3 if i == 8 else places) for k, v in zip(keys, line, strict=True)},
            )
            for i, (key, line) in enumerate(zip(names, [*values, totals], strict=True))
        ]

    published = rows(published, ["Source", "Scratch", "ERPH", "ITT", "LSM"], 2)
    paired = rows(paired, ["ERPH", "LSM", "gain"], 3)
    write("Table_1", perf)
    write("Table_2", published)
    write("Table_3", paired)
    write("Table_S2", sizes)
    print("Table 3   ERPH   LSM    Gain")
    for row in paired:
        print(f"{row['task']:12s} {row['ERPH']}  {row['LSM']}  {row['gain']}")
    print("Results written to", DEST)


def atom_counts():
    with np.load(GEOMETRY / "wirmob.npz") as w:
        atoms = w["species"]
        cells = int(replication_counts(np.linalg.norm(w["lattice"], axis=1)).prod())
        counts = [int(np.isin(atoms, g).sum()) * cells for g in GROUPS.values()] + [
            len(atoms) * cells
        ]
        eq(counts, [0, 216, 0, 0, 5184, 8100, 0, 1026, 14526])
        write(
            "Table_S1",
            [
                dict(channel=k, elements=" ".join(g), WIRMOB=n)
                for (k, g), n in zip([*GROUPS.items(), ("All", ["All"])], counts, strict=True)
            ],
        )


def local_diagnostics(data):
    """Estimate errors and exclusion sensitivities from the reader's own refits."""
    profiles, overlaps, errors, tails = [], [], [], []
    for i, x in enumerate(data):
        y = x["labels"][x["test"]][:, None, :]
        p = x["lsm"]
        prefix = np.array([s[:6] for s in x["ids"]])
        score, mae, rmse = metric(y, p)
        m, sd = score.mean(), score.mean(1).std(ddof=1)
        neg = int((p < 0).sum())
        lo, hi = np.quantile(y, [0.1, 0.9], axis=-1, keepdims=True)
        low, high = [
            ((mask * (p - y)).sum(-1) / mask.sum(-1)).mean() for mask in [y <= lo, y >= hi]
        ]
        med, p90 = np.quantile(abs(p - y).mean(1), [0.5, 0.9])
        scale = SCALE[i]
        errors.append(
            dict(
                task=CODES[i],
                sd=sd,
                MAE=mae.mean() * scale,
                RMSE=rmse.mean() * scale,
                p50=med * scale,
                p90=p90 * scale,
                low=low * scale,
                high=high * scale,
                negative=neg,
            )
        )
        tails.append(
            dict(
                task=CODES[i],
                r2_split23_seed13=score[0, 0],
                bottom_decile_over_mae=low / mae.mean(),
                top_decile_over_mae=high / mae.mean(),
            )
        )
        filtered = []
        for j, (train, test) in enumerate(zip(x["train"], x["test"])):
            same = np.isin(x["group"][test], x["group"][train])
            stem = np.isin(prefix[test], prefix[train])
            assert not np.any(same & ~stem)
            result = [int(same.sum()), int(stem.sum())]
            for mask in (same, stem):
                for name in ("erph", "lsm"):
                    result.append(metric(y[j][:, ~mask], x[name][j][:, ~mask])[0].mean())
            filtered.append(result)
            profiles.append(
                dict(
                    code=CODES[i],
                    split=23 + j,
                    n_exact=result[0],
                    n_prefix=result[1],
                    erph_exact=result[2],
                    lsm_exact=result[3],
                    erph_prefix=result[4],
                    lsm_prefix=result[5],
                )
            )
        filt = np.asarray(filtered)
        n1, n2 = filt[:, :2].sum(0).astype("int")
        _, ls1, er2, ls2 = filt[:, 2:].mean(0)
        overlaps.append(
            dict(
                task=CODES[i],
                n_exact=n1,
                delta_exact_x1e5=(ls1 - m) * 1e5,
                n_prefix=n2,
                erph_prefix=er2,
                lsm_prefix=ls2,
                gain_prefix=ls2 - er2,
            )
        )
    write("screened", profiles)
    write("Table_S9", errors)
    write("Table_S10", overlaps)
    write("decile_errors", tails)


def summarize(records):
    """Assemble arrays by task, method, split and seed. No mixing of saved and refitted scores."""
    metrics, matched, detail = [], [], []
    for i, task in enumerate(CODES):
        block = {}
        for method in PRIMARY + (VARIANTS if i < 2 and (task, "gap", 23, 13) in records else ()):
            seeds = SEEDS if method in PRIMARY else [13]
            arr = np.empty((len(SPLITS), len(seeds), 3))
            for j, s in enumerate(SPLITS):
                for k, u in enumerate(seeds):
                    values = records[task, method, s, u]
                    arr[j, k] = [values[key] for key in ("r2", "mae", "rmse")]
                    detail.append(dict(code=task, method=method, split=s, seed=u, **values))
            block[method] = arr
        metrics.append(block)
        for j, s in enumerate(SPLITS):
            er, ls = [block[m][j, :, 0].mean() for m in PRIMARY]
            matched.append(dict(code=task, split=s, erph=er, lsm=ls, gain=ls - er))
    if len(detail) != len(records):
        raise ValueError("Incomplete or unexpected fits")
    write("splits", matched)
    scores = [{k: v[:, :, 0] for k, v in block.items()} for block in metrics]
    pairs(scores)
    if "gap" in scores[0]:
        variants(scores)
    paper_tables(metrics)


def task_arrays(names, values):
    parts = [partitions(len(names), s) for s in SPLITS]
    return dict(
        ids=names,
        labels=values,
        train=np.stack([p[0] for p in parts]),
        test=np.stack([p[2] for p in parts]),
    )


def identical_inputs(d):
    """Group byte-identical ERPH and local vectors before splitting, without sample names."""
    from hashlib import sha256

    def fingerprint(erph, local):
        h = sha256(erph.tobytes())
        h.update(local.tobytes())
        return h.digest()

    groups = {}
    indices = []
    for a, b in zip(d["erph"], d["local"], strict=True):
        key = fingerprint(a, b)
        indices.append(groups.setdefault(key, len(groups)))
    return np.asarray(indices)


def refitted(folder, full):
    d = design()
    groups = identical_inputs(d)
    data = []
    records = {}
    for i, code in enumerate(CODES):
        block = task_arrays(d[code + "_ids"], d[code + "_labels"])
        block["group"] = groups[d[code + "_rows"]]
        y = block["labels"][block["test"]][:, None, :]
        for method in PRIMARY + (VARIANTS if i < 2 and full else ()):
            seeds = SEEDS if method in PRIMARY else [13]
            x, target = model_input(code, method)
            fingerprint = matrix_digest(x, target)
            del x
            pred = np.empty((len(SPLITS), len(seeds), y.shape[-1]))
            for j, s in enumerate(SPLITS):
                for k, u in enumerate(seeds):
                    source = folder / f"{code}_{method}_{s}_{u}.npz"
                    if not source.is_file():
                        raise FileNotFoundError(
                            f"Missing {source}. Complete refit.py before evaluation."
                        )
                    with np.load(source) as f:
                        for attr, val in dict(
                            task=code,
                            method=method,
                            split=s,
                            seed=u,
                            test=block["test"][j],
                            design_hash=fingerprint,
                            estimators=GBT["n_estimators"],
                        ).items():
                            eq(f[attr], val)
                        eq(f["pred"].shape, (y.shape[-1],))
                        pred[j, k] = f["pred"]
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite predictions")
            scores = metric(y, pred)
            for j, s in enumerate(SPLITS):
                for k, u in enumerate(seeds):
                    records[code, method, s, u] = dict(
                        zip(("r2", "mae", "rmse"), [v[j, k] for v in scores], strict=True)
                    )
            if method in PRIMARY:
                block[method] = pred
        data.append(block)
    write(
        "fits",
        [dict(code=t, method=m, split=s, seed=u, **v) for (t, m, s, u), v in records.items()],
    )
    dataset(data)
    local_diagnostics(data)
    return records


def main():
    global DEST
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--targets", type=Path, help="Recompute Table S3 from locally supplied 2STD files"
    )
    mode.add_argument(
        "--geometry", action="store_true", help="Summarize locally generated geometry"
    )
    mode.add_argument(
        "--refits", type=Path, nargs="?", const=PREDICTIONS, help="Evaluate local training outputs"
    )
    ap.add_argument(
        "--all-variants", action="store_true", help="Also require the 160 local sensitivity fits"
    )
    args = ap.parse_args()
    if args.all_variants and args.refits is None:
        ap.error("--all-variants requires --refits")
    local = args.refits is not None or args.geometry or args.targets is not None
    DEST = OUTPUT / ("local" if local else "published")
    DEST.mkdir(exist_ok=True, parents=True)
    if args.targets is not None:
        d = load_targets(args.targets)
        dataset([task_arrays(d[t + "_ids"], d[t + "_labels"]) for t in TASKS])
    elif args.geometry:
        atom_counts()
        if (GEOMETRY / "environments.npz").exists():
            environments()
    else:
        if args.refits is None:
            print("Aggregating published fit metrics. No model is trained in this mode.")
            records = stored_scores()
            for table in ("Table_S1", "Table_S5", "Table_S9", "Table_S10"):
                write(table, read(REFERENCE / (table + ".csv")))
            numerical()
        else:
            records = refitted(args.refits, args.all_variants)
        literature()
        summarize(records)
    print("Outputs:", DEST)


if __name__ == "__main__":
    main()
