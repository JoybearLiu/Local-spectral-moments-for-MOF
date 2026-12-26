"""Regression protocol for the eight gas-property tasks and the SI comparisons."""

import csv
from functools import lru_cache

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import MODELS, PRIMARY, REFERENCE, TASKS, VARIANTS

GBT = dict(
    n_estimators=10000,
    learning_rate=0.005,
    subsample=0.5,
    max_depth=7,
    max_features="sqrt",
    loss="squared_error",
    min_samples_split=2,
    min_samples_leaf=1,
)
SPLITS = range(23, 33)
SEEDS = range(13, 23)


def partitions(size, seed):
    train, hold = train_test_split(np.arange(size), test_size=0.2, random_state=seed)
    valid, test = train_test_split(hold, test_size=0.5, random_state=seed)
    return train, valid, test


def scores(y, pred):
    residual = pred - y
    return dict(
        r2=1 - (residual**2).sum() / ((y - y.mean()) ** 2).sum(),
        mae=np.abs(residual).mean(),
        rmse=np.sqrt((residual**2).mean()),
    )


def fit(x, y, parts, model_seed):
    """Fit on the training partition only. Return test predictions in physical units."""
    train, valid, test = parts
    xs = StandardScaler(copy=False)
    xt = np.asfortranarray(xs.fit_transform(x[train]))
    xh = xs.transform(x[np.r_[valid, test]])
    ys = StandardScaler()
    yt = ys.fit_transform(y[train, None]).ravel()
    model = GradientBoostingRegressor(random_state=model_seed, **GBT).fit(xt, yt)
    if model.n_estimators_ != GBT["n_estimators"]:
        raise RuntimeError("Unexpected number of trees")
    predicted = ys.inverse_transform(model.predict(xh)[:, None]).ravel()
    return predicted[-len(test) :]


@lru_cache(maxsize=1)
def design():
    if not (MODELS / "design.npz").is_file():
        raise FileNotFoundError(
            "No local design. Run prepare.py --targets DIR --cifs ASR.zip first."
        )
    with np.load(MODELS / "design.npz") as z:
        return dict(z)


@lru_cache(maxsize=1)
def alternative(method):
    file = MODELS / "variants.npz"
    if not file.exists():
        raise ValueError("Build the local feature matrices with prepare.py first.")
    with np.load(file) as z:
        if method not in z:
            raise ValueError(
                "Run prepare.py with --all-variants to include gaps and cutoff controls."
            )
        positions = np.full(len(design()["ids"]), -1, dtype=int)
        positions[z["rows"]] = np.arange(len(z["rows"]))
        return z[method], positions


def model_input(task, method):
    d = design()
    rows = d[task + "_rows"]
    x = d["erph"][rows]
    if method != "erph":
        if method == "lsm":
            block = d["local"][rows]
        else:
            v, mapping = alternative(method)
            selected = mapping[rows]
            if np.any(selected < 0):
                raise ValueError("Missing rows in the selected feature block")
            block = v[selected]
        x = np.column_stack((x, block))
    return x, d[task + "_labels"]


@lru_cache(maxsize=1)
def stored_scores():
    with (REFERENCE / "fits.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    scores_by_key = {
        (r["code"], r["method"], int(r["split"]), int(r["seed"])): {
            key: float(r[key]) for key in ("r2", "mae", "rmse")
        }
        for r in rows
    }
    expected = {(t, m, s, u) for t in TASKS for m in PRIMARY for s in SPLITS for u in SEEDS}
    expected.update((t, m, s, 13) for t in TASKS[:2] for m in VARIANTS for s in SPLITS)
    if set(scores_by_key) != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate reference fits")
    return scores_by_key


def matrix_digest(x, y):
    """Tie cached refits to the locally constructed feature and target arrays."""
    from hashlib import sha256

    digest = sha256(np.ascontiguousarray(x).data)
    digest.update(np.ascontiguousarray(y).data)
    return digest.hexdigest()
