"""Summarize contextual trajectories only. Keep them separate from Big ranking and Small replay."""

import csv
from pathlib import Path

import numpy as np

from ..bridge import catalogue
from ..common import folder, read, root, save
from ..data.acquire import digest
from . import contextual
from .context_contract import protocol_hash
from .contextual import FIELDS, POLICIES, SCENARIOS
from .validation import summarize


def average(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    n = valid.sum(1)
    return np.divide(np.where(valid, values, 0).sum(1), n, out=np.full(len(n), np.nan), where=n > 0)


def session_metrics(nodes: np.ndarray, roots: np.ndarray, traces: dict) -> dict:
    """One row per trajectory. Unknown categories are excluded from the relevant comparisons."""
    video = traces["video_id"] + 1
    scores = {}
    steps = video.shape[1]
    for level in range(3):
        labels = nodes[video, level]
        valid = labels.any(-1)
        adjacent = valid[:, :-1] & valid[:, 1:]
        left, right = labels[:, :-1, :, None], labels[:, 1:, None, :]
        same = ((left == right) & (left != 0)).any(axis=(2, 3))
        scores[f"repeat_level_{level + 1}"] = average(same, adjacent)
        scores[f"support_level_{level + 1}"] = adjacent.sum(1)
    # Jaccard similarity between all known root sets within each generated session.
    r = roots[video].astype(np.float32)
    counts = r.sum(2)
    i, j = np.triu_indices(steps, 1)
    intersection = (r @ r.transpose(0, 2, 1))[:, i, j]
    union = counts[:, i] + counts[:, j] - intersection
    known = (counts[:, i] > 0) & (counts[:, j] > 0)
    scores["ILD"] = average(1 - intersection.astype(float) / np.maximum(1, union), known)
    scores["known_pairs"] = known.sum(1)
    hist = r.sum(1).astype(float)
    p = hist / np.maximum(1, hist.sum(1, keepdims=True))
    scores["entropy_bits"] = -(p * np.log2(np.where(p > 0, p, 1))).sum(1)
    scores["entropy_bits"][hist.sum(1) == 0] = np.nan
    scores["known_items"] = (counts > 0).sum(1)
    recent = traces["recent_root"]
    scores["recent_root"] = average(recent, recent >= 0)
    scores["known_recent"] = (recent >= 0).sum(1)
    scores["ahsa_f"] = traces["ahsa_f"].mean(1, dtype=float)
    scores["watch_normalized"] = traces["normalized"].mean(1, dtype=float)
    scores["seconds_per_step"] = traces["elapsed_seconds"].mean(1)
    scores["item_repeat"] = (np.diff(np.sort(video, axis=1), axis=1) == 0).sum(1) / steps
    return scores


def check_trace(
    traces: dict, panel: np.ndarray, history: np.ndarray, duration: np.ndarray, gap: float
) -> None:
    video = traces["video_id"]
    if (
        any(traces[k].shape != video.shape or not np.isfinite(traces[k]).all() for k in FIELDS)
        or not np.isin(traces["recent_root"], [-1, 0, 1]).all()
        or any(np.any((traces[k] < 0) | (traces[k] > 1)) for k in ("normalized", "ahsa_f"))
        or np.any(np.diff(np.sort(video, axis=1), axis=1) == 0)
        or not np.all((video[:, :, None] == panel[:, None, :]).any(2))
        or np.any(video[:, :, None] + 1 == history[:, None, -20:])
        or not np.allclose(
            traces["elapsed_seconds"], duration[video] * traces["normalized"] + gap, rtol=0, atol=1e-8
        )
    ):
        raise ValueError("Trace hors support, répétée ou invalide")


def paired(values: np.ndarray, bootstrap: int) -> dict:
    """Use the same users for all seeds and both sides of a difference."""
    valid = np.isfinite(values).all(0)
    if not valid.any():
        return dict(n=0, value=None, lower_ci=None, upper_ci=None, seed_std=None, by_seed=[])
    return dict(**summarize(values[:, valid], bootstrap), by_seed=values[:, valid].mean(1).tolist())


def aggregate(path: Path) -> None:
    dest = path / "summary"
    if dest.exists():
        raise FileExistsError(dest)
    m = read(path / "manifest.json")
    p = read(path / "protocol.json")
    seeds = p["seeds"]
    n, h = p["users"], p["horizon"]
    if (
        m["protocol_hash"] != protocol_hash(p)
        or p["mode"] != "real"
        or p["simulator"] != "contextual"
        or p["feedback"] != "predicted"
        or seeds != [42, 73, 101]
        or h != 20
        or p["catalogue"] != 128
        or tuple(p["policies"]) != POLICIES
        or tuple(p["scenarios"]) != SCENARIOS
        or m["decisions"] != n * h * len(seeds) * len(POLICIES) * len(SCENARIOS)
        or p["feature_hash"] != digest(root(True) / "feature_manifest.json")
        or p["split_hash"] != digest(root(True) / "split_manifest.json")
        or p["code"]["contextual.py"] != digest(Path(contextual.__file__))
    ):
        raise ValueError("Protocole contextuel incompatible")
    expected = {"protocol.json", "profiles.npz"} | {
        f"{s}-{a}-{k}.npz" for s in seeds for a in SCENARIOS for k in POLICIES
    }
    if set(m["checksums"]) != expected or any(digest(path / f) != m["checksums"][f] for f in expected):
        raise ValueError("Traces modifiées ou absentes")
    for s in seeds:
        group = p["pairs"][str(s)]
        for k in ("E2", "E7"):
            rid = group[k]
            meta = read(folder(rid) / "manifest.json")
            if (
                meta["seed"] != s
                or meta["model"] != k
                or meta["run_id"] != rid
                or meta["best_sha256"] != p["checkpoints"][rid]
                or p["checkpoints"][rid] != digest(folder(rid) / "checkpoint_best.pt")
            ):
                raise ValueError("Poids incompatibles")
    cat = catalogue(True)
    duration = np.array([(x["duration_ms"] or 0) / 1000 for x in cat.items])
    available = cat.available.numpy() - 1
    with np.load(path / "profiles.npz", allow_pickle=False) as x:
        users, history = x["users"], x["hist"]
    if len(users) != n or not np.all(np.diff(users) > 0) or len(available) != p["train_catalogue"]:
        raise ValueError("Profils ou catalogue invalides")
    records = {}
    coverage = {}
    for seed in seeds:
        panel = None
        for scenario in SCENARIOS:
            for policy in POLICIES:
                with np.load(path / f"{seed}-{scenario}-{policy}.npz", allow_pickle=False) as x:
                    current = x["panels"]
                    trace = {k: x[k] for k in FIELDS}
                if panel is None:
                    panel = current
                    if (
                        panel.shape != (n, p["catalogue"])
                        or not np.isin(panel, available).all()
                        or (np.diff(np.sort(panel, axis=1), axis=1) == 0).any()
                    ):
                        raise ValueError("Panneau invalide")
                if not np.array_equal(panel, current) or trace["video_id"].shape != (n, h):
                    raise ValueError("Candidats non appariés ou horizon incompatible")
                check_trace(
                    trace,
                    panel,
                    history if scenario == "warm" else np.zeros_like(history),
                    duration,
                    p["gap_seconds"],
                )
                scores = session_metrics(cat.nodes.numpy(), cat.roots.numpy(), trace)
                records[scenario, policy, seed] = scores
                coverage.setdefault((scenario, policy), []).append(
                    len(np.unique(trace["video_id"])) / len(available)
                )
        print("Traces vérifiées", seed, flush=True)
    rows = []
    series = {}
    for scenario in SCENARIOS:
        for policy in POLICIES:
            for key in scores:
                values = np.stack([records[scenario, policy, s][key] for s in seeds])
                series[f"{scenario}-{policy}-{key}"] = values
                if key.startswith(("known_", "support_")) or key == "item_repeat":
                    continue
                stats = paired(values, p["bootstrap"])
                if policy != "E2":
                    stats["delta"] = paired(values - series[f"{scenario}-E2-{key}"], p["bootstrap"])
                rows.append(dict(scenario=scenario, model=policy, metric=key, **stats))
    report = dict(
        mode=p["mode"],
        simulator=p["simulator"],
        feedback=p["feedback"],
        seeds=seeds,
        protocol_hash=m["protocol_hash"],
        users=n,
        horizon=h,
        catalogue=p["catalogue"],
        train_catalogue=len(available),
        bootstrap=p["bootstrap"],
        decisions=m["decisions"],
        window_seconds=p["window_seconds"],
        seconds=m["seconds"],
        metrics=rows,
        coverage=[
            dict(scenario=a, model=k, by_seed=v, mean=float(np.mean(v))) for (a, k), v in coverage.items()
        ],
        support={
            key: x.sum(axis=1).tolist()
            for key, x in series.items()
            if "-known_" in key or "-support_" in key
        },
        history_mean=float((history > 0).sum(1).mean()),
    )
    dest.mkdir()
    np.savez_compressed(dest / "profiles.npz", users=users, **series)
    save(dest / "aggregate.json", report)
    with (dest / "results.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario",
                "model",
                "metric",
                "reference",
                "n",
                "value",
                "lower_ci",
                "upper_ci",
                "seed_std",
                *seeds,
            ]
        )
        for r in rows:
            for ref, stats in [("", r)] + ([("E2", r["delta"])] if "delta" in r else []):
                writer.writerow(
                    [
                        r["scenario"],
                        r["model"],
                        r["metric"],
                        ref,
                        stats["n"],
                        stats["value"],
                        stats["lower_ci"],
                        stats["upper_ci"],
                        stats["seed_std"],
                        *stats["by_seed"],
                    ]
                )
    save(
        dest / "manifest.json",
        dict(
            source=digest(path / "manifest.json"),
            script=digest(Path(__file__)),
            checksums={k: digest(dest / k) for k in ("results.csv", "aggregate.json", "profiles.npz")},
        ),
    )
    print(dest, len(rows), "mesures", flush=True)
