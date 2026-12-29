"""Recompute paired Big statistics from the profile export. No training or test data access."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import fingerprint, folder, read
from ai_engine.rec_lab.data.acquire import digest


def paired_interval(x: np.ndarray, repetitions: int, seed: int) -> tuple:
    """Independent check with one bootstrap draw at a time."""
    rng = np.random.default_rng(seed)
    values = x.mean(axis=0)
    samples = [rng.choice(values, len(values), replace=True).mean() for _ in range(repetitions)]
    return values.mean(), *np.percentile(samples, [2.5, 97.5]), x.mean(axis=1).std(ddof=1)


def verify(path: Path) -> None:
    m = read(path / "manifest.json")
    p = m["protocol"]
    seeds = [42, 73, 101]
    models = {"E2", "E7", "Popularity", "Greedy"}
    code = Path(__file__).resolve().parents[1] / "ai_engine/rec_lab/evaluation"
    if (
        (m["mode"], m["split"], m["simulator"], m["reference"]) != ("real", "val", "next_item", "E2")
        or fingerprint(p) != m["protocol_hash"]
        or p["evaluator"] != digest(code / "validation.py")
        or p["metrics"] != digest(code / "metrics.py")
        or p["seeds"] != seeds
        or set(p["models"]) != models
        or (p["train_n"], p["val_n"], m["users"]) != (9_248_492, 1_156_061, 6884)
        or (p["candidates"], p["bootstrap"], p["panel_seed"]) != (128, 1000, 2026)
    ):
        raise ValueError("Protocole inattendu")
    for name in ("users.json", "validation.json", "results.csv", "results.json", "aggregate.json"):
        if digest(path / name) != m["checksums"][name]:
            raise ValueError(name)
    total = 0
    checksum = hashlib.sha256()
    with (path / "traces.jsonl").open("rb") as stream:
        while chunk := stream.read(2**20):
            checksum.update(chunk)
            total += chunk.count(b"\n")
    if (
        total != len(seeds) * len(models) * p["val_n"]
        or checksum.hexdigest() != m["checksums"]["traces.jsonl"]
    ):
        raise ValueError("Traces incomplètes ou altérées")
    expected = {}
    for seed in seeds:
        for model in ("E2", "E7"):
            rid = f"colab-full-{model}-{seed}"
            expected[rid] = digest(folder(rid) / "checkpoint_best.pt")
    if m["checkpoints"] != expected:
        raise ValueError("Poids différents de la campagne Colab")
    profiles = read(path / "users.json")
    ids = sorted(profiles["42"]["E2"], key=int)
    if (
        len(ids) != m["users"]
        or set(profiles) != set(map(str, seeds))
        or any(
            set(group) != models or any(sorted(rows, key=int) != ids for rows in group.values())
            for group in profiles.values()
        )
    ):
        raise ValueError("Profils non appariés")
    rows = read(path / "results.json")
    by_seed = {(r["seed"], r["model"], r["metric"]): r for r in rows}
    summary = read(path / "aggregate.json")
    stats = {(r["model"], r["metric"]): r for r in summary}
    ranking = {f"{key}@{k}" for key in ("HR", "Recall", "NDCG") for k in (5, 10, 20)}
    measures = {
        (model, prefix + key)
        for model in models
        for prefix in (("",) if model == "E2" else ("", "delta_"))
        for key in (ranking if model == "Popularity" else ranking | {"MAE", "RMSE", "bias"})
    }
    if (
        len(rows) != len(by_seed)
        or len(summary) != len(stats)
        or stats.keys() != measures
        or by_seed.keys() != {(s, *pair) for s in seeds for pair in measures}
    ):
        raise ValueError("Mesures manquantes ou dupliquées")
    for (model, metric), row in stats.items():
        key = metric.removeprefix("delta_")
        values = np.array(
            [
                [group[model][uid][key] - (group["E2"][uid][key] if key != metric else 0) for uid in ids]
                for group in (profiles[str(seed)] for seed in seeds)
            ]
        )
        if row["n"] != len(ids) or row["protocol_hash"] != m["protocol_hash"] or row["seeds"] != seeds:
            raise ValueError("Métadonnées incompatibles")
        for seed, avg in zip(seeds, values.mean(axis=1), strict=True):
            r = by_seed[seed, model, metric]
            expected_run = {"Popularity": "popularity", "Greedy": f"greedy:colab-full-E2-{seed}"}.get(
                model, f"colab-full-{model}-{seed}"
            )
            if (
                r["n"] != len(ids)
                or r["run_id"] != expected_run
                or r["protocol_hash"] != m["protocol_hash"]
                or not np.isclose(avg, r["value"], atol=1e-12, rtol=0)
            ):
                raise ValueError((seed, model, metric))
        calculated = paired_interval(values, p["bootstrap"], p["panel_seed"])
        published = [row[k] for k in ("value", "lower_ci", "upper_ci", "seed_std")]
        np.testing.assert_allclose(calculated, published, atol=1e-12, rtol=0)
        if key in {"MAE", "RMSE", "NDCG@10", "HR@10"}:
            print(
                model, metric, *(f"{v:.7f}" for v in calculated), "graines", *values.mean(axis=1).round(7)
            )
    print(json.dumps(dict(traces=total, profiles=len(ids), rows=len(rows), aggregates=len(summary))))


if __name__ == "__main__":
    verify(folder("full-main", "exports"))
