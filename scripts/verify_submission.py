"""Check the public figures and optional submission attachments without loading any model."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE / "docs/paper"
REPORT = "bcb07357ec5e90a21ec4a8b48d88e7c15087979de3bcbf8130d13a64fc010296"
PROTOCOL = "7253ab471dd4c20f59699dbcb1b52494ab4c01cce2518031b836138cc3f396c1"


def check(ok: bool, name: str) -> None:
    if not ok:
        raise ValueError("Mismatch in " + name)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_tables() -> None:
    path = PAPER / "small_summary.json"
    check(digest(path) == REPORT, path.name)
    doc = json.loads(path.read_bytes())
    seeds = doc["seed_order"]
    check(doc["protocol_hash"] == PROTOCOL and seeds == [42, 73, 101], "replay")
    effects = doc["primary"]["effects"]
    with (PAPER / "small_metrics.csv").open(encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file))
    check(len(rows) == len(doc["metrics"]) == 84, "row count")
    for row, m in zip(rows, doc["metrics"], strict=True):
        name = m["model"] + "/" + m["metric"]
        check((row["model"], row["metric"], int(row["n"])) == (m["model"], m["metric"], m["n"]), name)
        for key, source in (
            ("mean", "value"),
            ("ci95_low", "lower_ci"),
            ("ci95_high", "upper_ci"),
            ("sample_sd", "seed_std"),
        ):
            check(float(row[key]) == m[source], name)
        by_seed = [float(row[f"seed_{s}"]) for s in seeds]
        check(by_seed == m["by_seed"], name)
        check(math.isclose(fmean(by_seed), m["value"], abs_tol=1e-12), name)
        check(math.isclose(stdev(by_seed), m["seed_std"], abs_tol=1e-12), name)
        key = m["metric"].removeprefix("delta_")
        if m["model"] == "E7" and m["metric"].startswith("delta_") and key in effects:
            check(float(row["primary_ci975_low"]) == effects[key]["lower_ci"], name)
            check(float(row["primary_ci975_high"]) == effects[key]["upper_ci"], name)
        else:
            check(not row["primary_ci975_low"] and not row["primary_ci975_high"], name)
    print("Verified 84 aggregate rows, seed means, dispersions and confidence intervals.")


def verify_bundle() -> None:
    index = BASE / "SHA256SUMS.txt"
    if not index.exists():
        print("Source checkout. Optional teaching archive checks skipped.")
        return
    for line in index.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        path = (BASE / name).resolve()
        check(path.is_relative_to(BASE) and path.is_file() and digest(path) == expected, name)
    manifest = BASE / "artifacts/exports/full-ablations/manifest.json"
    weights = json.loads(manifest.read_bytes())["checkpoints"]
    check(len(weights) == 15, "model count")
    for model in ("E2", "E3", "E6", "E7", "E8"):
        for seed in (42, 73, 101):
            name = f"colab-full-{model}-{seed}"
            directory = BASE / "artifacts/runs" / name
            meta = json.loads((directory / "manifest.json").read_bytes())
            check(meta["model"] == model and meta["seed"] == seed and meta["run_id"] == name, name)
            check(digest(directory / "checkpoint_best.pt") == meta["best_sha256"] == weights[name], name)
    check(digest(BASE / "artifacts/replays/small-v04/aggregate.json") == REPORT, "archive aggregate")
    print("Verified the archive inventory and all 15 best checkpoint digests.")


if __name__ == "__main__":
    verify_tables()
    verify_bundle()
