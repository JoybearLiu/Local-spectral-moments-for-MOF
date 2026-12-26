"""Train a specific model, or repeat the complete set of fits in the study."""

import argparse
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from lsm import PREDICTIONS, PRIMARY, TASKS, VARIANTS
from lsm.model import (
    GBT,
    SEEDS,
    SPLITS,
    matrix_digest,
    fit,
    model_input,
    partitions,
    scores,
    stored_scores,
)


def run(task, method, cases, dry_run, out):
    x, y = model_input(task, method)
    print(f"{task} {method}: {x.shape}, {len(cases)} fit(s)", flush=True)
    fingerprint = matrix_digest(x, y)
    for split, seed in cases:
        stored = stored_scores()[task, method, split, seed]
        parts = partitions(len(y), split)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
        target = out / f"{task}_{method}_{split}_{seed}.npz"
        if dry_run:
            continue
        test = parts[2]
        if target.is_file():
            with np.load(target) as z:
                for k, val in dict(
                    test=test,
                    design_hash=fingerprint,
                    task=task,
                    method=method,
                    split=split,
                    seed=seed,
                    columns=x.shape[1],
                    estimators=GBT["n_estimators"],
                ).items():
                    np.testing.assert_array_equal(z[k], val)
                pred = z["pred"]
            action = "Existing"
        else:
            pred = fit(x, y, parts, seed)
            out.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                task=task,
                method=method,
                split=split,
                seed=seed,
                test=test,
                design_hash=fingerprint,
                pred=pred,
                columns=x.shape[1],
                estimators=GBT["n_estimators"],
                sklearn=sklearn.__version__,
            )
            tmp.replace(target)
            action = "Fitted"
        if pred.shape != y[test].shape or not np.isfinite(pred).all():
            raise ValueError(f"Unexpected predictions in {target.name}")
        got = scores(y[test], pred)
        print(
            action,
            target.name,
            "  ".join(f"{k}={v:.10g} (reference {stored[k]:.10g})" for k, v in got.items()),
            f"delta R2={got['r2'] - stored['r2']:+.3g}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", nargs="?", choices=TASKS)
    p.add_argument("method", nargs="?", choices=PRIMARY + VARIANTS)
    p.add_argument("split", nargs="?", type=int, choices=SPLITS)
    p.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    p.add_argument(
        "--all",
        action="store_true",
        help="Run all 1,760 fits sequentially, resuming saved predictions",
    )
    p.add_argument(
        "--primary", action="store_true", help="Fit just ERPH and LSM for the eight tasks"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all selected matrices and partitions without fitting",
    )
    p.add_argument("--out", type=Path, default=PREDICTIONS)
    args = p.parse_args()
    single = args.task, args.method, args.split, args.seed
    if args.all or args.primary:
        if (args.all and args.primary) or any(s is not None for s in single):
            p.error("Select one of --primary, --all, or a single fit")
        cases = sorted(k for k in stored_scores() if args.all or k[1] in PRIMARY)
    elif single in stored_scores():
        cases = [single]
    else:
        p.error(
            "Specify TASK METHOD SPLIT SEED or --all. SI alternatives require HN or HO and model seed 13."
        )
    jobs = {}
    for t, m, s, u in cases:
        jobs.setdefault((t, m), []).append((s, u))
    for (t, m), group in jobs.items():
        run(t, m, group, args.dry_run, args.out)
    print("Validated inputs" if args.dry_run else "Processed fits", len(cases))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
