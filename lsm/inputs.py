"""Read the original 2STD workbooks in source order, or equivalent local text pairs."""

import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import REFERENCE, TASKS

# A single checksum for all CIFs, ordered by the sorted union of refcodes.
CIF_CHECK = "6228d98ce33bcc3d1661a42ffb66a9f865afc31c53ec1dc8dda5ff09873a22b6"


def task_info():
    with (REFERENCE / "tasks.csv").open(encoding="utf8", newline="") as f:
        info = {row["task"]: row for row in csv.DictReader(f)}
    if tuple(info) != TASKS:
        raise ValueError("Unexpected task order in reference/tasks.csv")
    return info


def read_assay(folder, stem):
    book = folder / (stem + ".xlsx")
    if book.is_file():
        from openpyxl import load_workbook

        wb = load_workbook(book, read_only=True, data_only=True)
        try:
            rows = wb.active.values
            header = next(rows)
            i, j = header.index("MOFRefcodes"), header.index(stem)
            records = [(r[i], r[j]) for r in rows if any(x is not None for x in r)]
            if any(not isinstance(k, str) or not k.strip() or y is None for k, y in records):
                raise ValueError(f"Missing refcode or target in {book}")
            names, values = zip(*records)
            return np.asarray(names), np.asarray(values, dtype=np.float64)
        finally:
            wb.close()
    ids, labels = (folder / (stem + suffix) for suffix in (".id", ".label"))
    if not (ids.is_file() and labels.is_file()):
        raise FileNotFoundError(f"Supply {book} or the matching .id and .label pair. See DATA.md.")
    return (
        np.loadtxt(ids, dtype=str, encoding="utf-8-sig", ndmin=1),
        np.loadtxt(labels, dtype=np.float64, encoding="utf-8-sig", ndmin=1),
    )


def load_targets(folder):
    data = {}
    for code, info in task_info().items():
        names, y = read_assay(Path(folder), info["property"])
        if (
            names.shape != y.shape
            or y.shape != (int(info["n"]),)
            or len(np.unique(names)) != len(names)
            or not np.isfinite(y).all()
        ):
            raise ValueError(
                f"{code}: missing, duplicate or invalid data. Use the 2STD snapshot in DATA.md."
            )
        digest = sha256(
            ("\n".join(names) + "\n").encode("utf8") + y.astype("<f8").tobytes()
        ).hexdigest()
        if digest != info["sha256"]:
            raise ValueError(
                f"{code}: labels or row order differ from the study. Check the source version, task and units."
            )
        data[code + "_ids"] = names
        data[code + "_labels"] = y
        print(code, len(y), "rows, order and values verified", flush=True)
    ids = np.unique(np.concatenate([data[t + "_ids"] for t in TASKS]))
    for code in TASKS:
        data[code + "_rows"] = np.searchsorted(ids, data[code + "_ids"])
    data["ids"] = ids
    return data


def cifs(path, names):
    """Yield bytes from an ASR ZIP or a directory of CIF files without extracting the ZIP."""
    path = Path(path)

    def index(files):
        result = {}
        for name in files:
            f = Path(name)
            if f.suffix.lower() != ".cif" or f.name.startswith("._") or "__MACOSX" in f.parts:
                continue
            if f.stem in result:
                raise ValueError(f"Duplicate CIF stem {f.stem}")
            result[f.stem] = name
        missing = set(names) - result.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} CIFs, beginning with {sorted(missing)[0]}")
        return result

    if path.is_dir():
        files = index(f for f in path.rglob("*") if f.is_file())
        for key in names:
            yield key, files[key].read_bytes()
    elif path.suffix.lower() == ".cif":
        if list(names) != [path.stem]:
            raise ValueError("Supply the full ASR collection for more than one structure")
        yield path.stem, path.read_bytes()
    else:
        with ZipFile(path) as src:
            files = index(src.namelist())
            for key in names:
                yield key, src.read(files[key])


def check_cifs(path, ids):
    hashes = [sha256(raw).hexdigest() for _, raw in cifs(path, ids)]
    if sha256("".join(hashes).encode("ascii")).hexdigest() != CIF_CHECK:
        raise ValueError("The CIFs differ from the study. Use the unedited April 2019 ASR release.")
    print("Verified", len(ids), "CIFs in the task union.", flush=True)
    return np.asarray(hashes)
