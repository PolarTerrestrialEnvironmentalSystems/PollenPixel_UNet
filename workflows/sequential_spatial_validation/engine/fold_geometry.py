"""Geometry, fixed-run I/O and summary helpers. No label-coverage thresholds."""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def geometry(manifest):
    return sorted((tuple(t["window"]), t["split"]) for t in manifest["tiles"])


def geometry_id(manifest):
    return identity(geometry(manifest))


def intersects(a, b, margin=0):
    x, y, w, h = a; X, Y, W, H = b
    return x < X + W + margin and x + w > X - margin and y < Y + H + margin and y + h > Y - margin


def validate_geometry(manifest):
    """Check pixel registration and partition separation, never label coverage."""
    seen = set(); groups = {key: [] for key in ("train", "validation", "test", "buffer")}
    tile = manifest["tile_size"]
    for row in manifest["tiles"]:
        x, y, w, h = row["window"]
        if (min(x, y) < 0 or x >= manifest["width"] or y >= manifest["height"]
                or x % tile or y % tile or w != min(tile, manifest["width"] - x)
                or h != min(tile, manifest["height"] - y) or (x, y) in seen
                or row["split"] not in groups):
            raise ValueError("Invalid, duplicate or unregistered spatial tile")
        seen.add((x, y)); groups[row["split"]].append(row["window"])
    if not groups["train"]:
        raise ValueError("No training tiles in the layout")
    # Bucket search keeps this check cheap for the complete geography.
    cell = tile + manifest["buffer_pixels"]
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        buckets = {}
        for window in groups[b]:
            x, y, w, h = window
            for bx in range(x // cell, (x + w - 1) // cell + 1):
                for by in range(y // cell, (y + h - 1) // cell + 1):
                    buckets.setdefault((bx, by), []).append(window)
        margin = manifest["buffer_pixels"]
        for window in groups[a]:
            x, y, w, h = window
            for bx in range((x - margin) // cell, (x + w + margin - 1) // cell + 1):
                for by in range((y - margin) // cell, (y + h + margin - 1) // cell + 1):
                    if any(intersects(window, other, margin) for other in buckets.get((bx, by), ())):
                        raise ValueError("Spatial evaluation buffer violated")


def full_layout(fold):
    result = deepcopy(fold)
    test = [t["window"] for t in result["tiles"] if t["split"] == "test"]
    for tile in result["tiles"]:
        if tile["split"] == "test":
            continue
        tile["split"] = "buffer" if any(intersects(tile["window"], t, result["buffer_pixels"]) for t in test) else "train"
    validate_geometry(result)
    return result


def mapping(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    bands = {}; mask = None
    for row in rows:
        code = row["class_code"].strip()
        band = int(row["band_index"])
        if code.lower() == "mask":
            if mask is not None: raise ValueError("Duplicate observation mask")
            mask = band
        else:
            value = float(code)
            if not value.is_integer() or str(int(value)) in bands:
                raise ValueError("Invalid or duplicated class mapping")
            bands[str(int(value))] = band
    if mask is None or sorted([*bands.values(), mask]) != list(range(1, len(rows) + 1)):
        raise ValueError("Invalid class/mask band indexes")
    return bands, mask


def label_paths(data, age):
    folder = Path(data) / "paleo" / f"LCov_{age}"
    def pick(names):
        for name in names:
            path = folder / name
            if path.is_file(): return path
        raise FileNotFoundError(f"Missing label or mapping in {folder}")
    return pick(("vote_counts_new.tif", "vote_counts.tif")), pick(("band_classes_new.csv", "band_classes.csv"))


def discover_ages(data):
    ages = []
    for folder in (Path(data) / "paleo").glob("LCov_*"):
        try: age = int(folder.name[5:])
        except ValueError: continue
        if age >= 1000:
            label_paths(data, age)
            ages.append(age)
    ages = sorted(set(ages))
    if not ages or ages[0] != 1000:
        raise ValueError("The complete chain must start at 1000 BP")
    return ages


def receipt(path, content_hash=True):
    path = Path(path).resolve(strict=True); stat = path.stat()
    value = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if content_hash: value["sha256"] = digest(path)
    return value


def verify_receipts(records):
    # Inputs are bound by preparation hashes; detect mutation cheaply each slice.
    for row in records:
        path = Path(row["path"]); stat = path.stat()
        if stat.st_size != row["size"] or stat.st_mtime_ns != row["mtime_ns"]:
            raise ValueError(f"Prepared input changed: {path}")


def adapt_training_copy(root):
    import ast
    path = Path(root) / "timeslice_training/trainer.py"
    before = path.read_text(encoding="utf-8-sig")
    old = "    if evaluation['n_valid'] < min_eval_pixels or evaluation['macro_f1'] is None:\n        raise ValueError('Insufficient valid evaluation observations')"
    new = "    if evaluation['n_valid'] == 0:\n        evaluation['metric_note'] = 'NA: no eligible evaluation pixels; chain continues'"
    if before.count(old) != 1:
        raise ValueError("Evaluation-guard adapter does not match the pinned trainer")
    after = before.replace(old, new)
    ast.parse(after)
    path.write_text(after, encoding="utf-8", newline="\n")
    return {"file": "timeslice_training/trainer.py", "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
            "after_sha256": hashlib.sha256(after.encode()).hexdigest(),
            "change": "Remove evaluation pixel-count rejection; keep undefined metrics as null/NA"}


def write_table(path, fields, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: "NA" if v is None else v for k, v in row.items()} for row in rows)
    temporary.replace(path)


def refresh_tables(suite):
    """Atomic, locked consolidation after each completed timeslice."""
    import fcntl
    suite = Path(suite)
    with (suite / "tables.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        validation = []; full = []; training = []; classes = []
        for path in sorted((suite / "chains").glob("*/completed/*.json")):
            row = read(path); scores = row["scores"]
            summary = {"age_bp": row["age_bp"], "chain": row["chain"], "fold": row["fold"],
                       "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"],
                       "rare_f1": scores["rare_f1"], "balanced_accuracy": scores["balanced_accuracy"],
                       "n_valid": scores["n_valid"], "steps": row["steps"], "epochs": row["epochs"],
                       "metric_note": scores.get("metric_note", "")}
            if row["chain"] == "full":
                full.append({**summary, "test_accuracy": summary["accuracy"]})
            else:
                validation.append({**summary, "validation_accuracy": summary["accuracy"]})
            training.append({"age_bp": row["age_bp"], "chain": row["chain"], **row["training_scores"]})
            classes.extend({"age_bp": row["age_bp"], "chain": row["chain"], "class_code": code, **values}
                           for code, values in scores["per_class"].items())
        validation.sort(key=lambda r: (r["age_bp"], r["fold"]))
        full.sort(key=lambda r: r["age_bp"])
        common = ["macro_f1", "rare_f1", "balanced_accuracy", "n_valid", "steps", "epochs", "metric_note"]
        write_table(suite / "validation_by_age_fold.csv", ["age_bp", "fold", "validation_accuracy", *common], validation)
        write_table(suite / "full_model_test_by_age.csv", ["age_bp", "test_accuracy", *common], full)
        write_table(suite / "training_by_age_chain.csv", ["age_bp", "chain", "accuracy", "macro_f1", "rare_f1", "n_valid"], training)
        write_table(suite / "per_class_metrics.csv", ["age_bp", "chain", "class_code", "precision", "recall", "f1", "n_true", "n_pred"], classes)
