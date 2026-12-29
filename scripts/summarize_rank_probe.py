"""Paired Big ranking diagnostic using the original per-event E2/E7 traces as controls."""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.context_summary import paired
from ai_engine.rec_lab.evaluation.validation import KS
from scripts import big_rank_probe as probe
from scripts.context_rollout_probe import contrast

POLICIES = ("E2", "E7", "probe")
ESTIMATES = (*POLICIES, "vs_E2", "vs_E7", "E7_vs_E2")


def read_ranks(lines, data: dict, seed: int, model: str) -> np.ndarray:
    """Check the exact target identity before pairing two ranks."""
    n = len(data["user"])
    run = f"colab-full-{model}-{seed}"

    def rows():
        for _ in range(n):
            row = json.loads(next(lines))
            if row["seed"] != seed or row["run_id"] != run or not 1 <= row["rank"] <= 128:
                raise ValueError("Trace de référence incompatible")
            yield row["user"], row["index"], row["item"], row["rank"]

    observed = np.fromiter(rows(), dtype=np.dtype((np.int64, 4)), count=n)
    for pos, key in enumerate(("user", "index", "item")):
        if not np.array_equal(observed[:, pos], data[key]):
            raise ValueError("Événements Big non appariés")
    if model == "E2" and not np.array_equal(observed[:, 3], data[f"E2_{seed}"]):
        raise ValueError("Classement E2 différent")
    return observed[:, 3]


def profile_measures(users: np.ndarray, ranks: np.ndarray, mask: np.ndarray, ks: tuple) -> dict:
    """One row per profile including missing strata. Ranks are 1-based, stored as bytes."""
    _, inverse = np.unique(users, return_inverse=True)
    counts = np.bincount(inverse, weights=mask.astype(float))
    rank = ranks.astype(np.int64)
    if np.any((rank < 1) | (rank > 128)):
        raise ValueError("Rang hors panneau")
    out = {}

    def average(values):
        totals = np.bincount(inverse, weights=values)
        return np.divide(totals, counts, out=np.full(len(counts), np.nan), where=counts > 0)

    for k in ks:
        hit = mask & (rank <= k)
        out[f"HR@{k}"] = average(hit)
        out[f"NDCG@{k}"] = average(hit / np.log2(1 + rank))
    return out


def collect(source: Path, files: list[Path], expected: str) -> tuple:
    checksum = hashlib.sha256()
    series = defaultdict(list)
    ids, sizes = [], defaultdict(int)
    changed = {}
    with (source / "traces.jsonl").open("rb") as stream:

        def records():
            for line in stream:
                checksum.update(line)
                yield line

        lines = records()
        for seed in probe.SEEDS:
            diff = 0
            for file in files:
                with np.load(file, allow_pickle=False) as f:
                    data = dict(f)
                users = data["user"]
                ranks = {key: read_ranks(lines, data, seed, key) for key in ("E2", "E7")}
                ranks["probe"] = data[f"probe_{seed}"]
                diff += int(np.sum(ranks["probe"] != ranks["E7"]))
                # The source then stores Popularity and Greedy. Their bytes are covered by the hash.
                for _ in range(2 * len(users)):
                    next(lines)
                masks = dict(
                    all=np.ones(len(users), bool),
                    seen=~data["new_item"],
                    new=data["new_item"],
                    recent=data["recent"],
                    other=~data["recent"],
                )
                if seed == probe.SEEDS[0]:
                    ids.append(np.unique(users))
                    for group, mask in masks.items():
                        sizes[group] += int(mask.sum())
                for group, mask in masks.items():
                    for key, rank in ranks.items():
                        measures = profile_measures(users, rank, mask, KS if group == "all" else (10,))
                        for name, values in measures.items():
                            series[(group, name, key, seed)].append(values)
            changed[seed] = diff
            print(seed, "E2 conforme, rangs modifiés face à E7", diff, flush=True)
        if next(lines, None) is not None or checksum.hexdigest() != expected:
            raise ValueError("Traces de référence incomplètes ou altérées")
    users = np.concatenate(ids)
    order = users.argsort()
    if len(np.unique(users)) != len(users):
        raise ValueError("Profils fragmentés")
    values = {}
    for group, metric, key in sorted({k[:3] for k in series}):
        values[group, metric, key] = np.stack(
            [np.concatenate(series[group, metric, key, s])[order] for s in probe.SEEDS]
        )
    return users[order], values, dict(sizes), changed


def summarize(path: Path) -> None:
    dest = path / "summary"
    if dest.exists():
        raise FileExistsError(dest)
    start = time.perf_counter()
    m = read(path / "manifest.json")
    protocol = read(path / "protocol.json")
    source = folder(protocol["source"], "exports")
    original = probe.reference(source)
    p = original["protocol"]
    files = sorted(path.glob("part-*.npz"))
    if (
        protocol["script"] != digest(Path(probe.__file__))
        or protocol["scorer"] != digest(Path(probe.context_rollout_probe.__file__))
        or protocol["source_hash"] != digest(source / "manifest.json")
        or protocol["protocol_hash"] != original["protocol_hash"]
        or protocol["checkpoints"] != original["checkpoints"]
        or protocol["split"] != "val"
        or tuple(protocol["seeds"]) != probe.SEEDS
        or any(m[k] != p[k] for k in ("panel_sha256", "sample_sha256"))
        or len(files) != len(protocol["partitions"])
        or set(m["checksums"]) != {"protocol.json", *(f.name for f in files)}
        or any(digest(path / k) != v for k, v in m["checksums"].items())
        or digest(source / "aggregate.json") != original["checksums"]["aggregate.json"]
    ):
        raise ValueError("Export incompatible")
    users, values, sizes, changed = collect(source, files, original["checksums"]["traces.jsonl"])
    if len(users) != original["users"] or sizes["all"] != p["val_n"]:
        raise ValueError("Effectifs incompatibles")
    stats = {(r["model"], r["metric"]): r for r in read(source / "aggregate.json")}
    rows = []
    repeats = p["bootstrap"]
    for group, metric in sorted({k[:2] for k in values}):
        e2, e7, alt = (values[group, metric, key] for key in POLICIES)
        row = dict(
            group=group,
            metric=metric,
            events=sizes[group],
            **{key: paired(values[group, metric, key], repeats) for key in POLICIES},
            vs_E2=contrast(alt, e2, repeats),
            vs_E7=contrast(alt, e7, repeats),
            E7_vs_E2=contrast(e7, e2, repeats),
        )
        if group == "all":
            for key in ("E2", "E7"):
                for field in ("value", "lower_ci", "upper_ci", "seed_std", "n"):
                    if not np.isclose(row[key][field], stats[key, metric][field], rtol=0, atol=1e-12):
                        raise ValueError(f"Impossible de reproduire {key} {metric} {field}")
        rows.append(row)
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest / "profiles.npz", users=users, **{"-".join(k): v for k, v in values.items()})
    save(
        dest / "aggregate.json",
        dict(
            **protocol,
            metrics=rows,
            changed=changed,
            counts=sizes,
            bootstrap=repeats,
            bootstrap_seed=p["panel_seed"],
            reference_ranks_matched=sizes["all"] * len(probe.SEEDS),
        ),
    )
    with (dest / "results.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        fields = ("value", "lower_ci", "upper_ci", "n", "seed_std")
        writer.writerow(["group", "metric", "events", "estimate", *fields, *probe.SEEDS])
        for row in rows:
            for key in ESTIMATES:
                x = row[key]
                writer.writerow(
                    [
                        row["group"],
                        row["metric"],
                        row["events"],
                        key,
                        *(x[f] for f in fields),
                        *x["by_seed"],
                    ]
                )
    save(
        dest / "manifest.json",
        dict(
            script=digest(Path(__file__)),
            source=digest(path / "manifest.json"),
            seconds=time.perf_counter() - start,
            checksums={f.name: digest(f) for f in sorted(dest.iterdir())},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    summarize(folder(parser.parse_args().output, "ranking_probes"))
