"""Read-only audit of the three completed final exports. No policy execution or feedback query."""

import json
import math
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, root
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import protocol, replay_summary

LOCK = "7253ab471dd4c20f59699dbcb1b52494ab4c01cce2518031b836138cc3f396c1"
NAME = "small-v04"


def session_checks(rows: list[dict], allowed: tuple, h: int, known: dict) -> dict:
    if len(rows) != h:
        raise ValueError("Session incomplète")
    remaining = set(allowed)
    topics = []
    for i, r in enumerate(rows):
        video = r["video_id"]
        feedback = (r["watch_ratio"], r["normalized"])
        if (
            r["source"] != "observed"
            or r["judge_run"] is not None
            or r["step"] != i + 1
            or video not in remaining
            or r["candidates"] != len(remaining)
            or not all(math.isfinite(x) for x in feedback)
            or feedback[0] < 0
            or not 0 <= feedback[1] <= 1
            or known.setdefault(video, feedback) != feedback
        ):
            raise ValueError("Décision incompatible avec le masque ou retour incohérent")
        remaining.remove(video)
        topics.append({p[0] for p in r["category_paths"] if p})
    distances = [len(a ^ b) / len(a | b) for a, b in combinations(topics, 2) if a and b]
    adjacent = [bool(a & b) for a, b in zip(topics, topics[1:]) if a and b]
    return dict(
        watch_raw=fmean(r["watch_ratio"] for r in rows),
        ILD=fmean(distances) if distances else None,
        repeat_level_1=fmean(adjacent) if adjacent else None,
    )


def verify() -> dict:
    if digest(root(True) / "frozen.json") != LOCK:
        raise ValueError("Empreinte du gel différente")
    plan = protocol.review_plan()
    lock, mask = protocol.checked()
    if plan["checkpoints"] != lock["checkpoints"]:
        raise ValueError("Poids différents")
    seeds = lock["evaluation"]["seeds"]
    h = lock["evaluation"]["horizon"]
    paths = [folder(f"{NAME}-{s}", "exports") for s in seeds]
    final = folder(NAME, "replays")
    meta = read(final / "manifest.json")
    if (
        meta["protocol_hash"] != LOCK
        or meta["aggregator"] != digest(Path(replay_summary.__file__))
        or meta["checksum"] != digest(final / "aggregate.json")
        or meta["source_hashes"] != {p.name: digest(p / "manifest.json") for p in paths}
    ):
        raise ValueError("Synthèse ou provenance modifiée")
    result = read(final / "aggregate.json")
    if result != replay_summary.aggregate(paths, lock, mask, LOCK, mode="real"):
        raise ValueError("La synthèse ne se reproduit pas")
    sessions = 0
    raw_by_user = {uid: {} for uid in mask}
    diffs = {k: {uid: [] for uid in mask} for k in ("watch_raw", "ILD")}
    for seed, path in zip(seeds, paths, strict=True):
        by_model = read(path / "users.json")
        group = lock["paired"][str(seed)]
        policies = [group["E2"], group["E7"], "popularity", "greedy:" + group["E2"]]
        items = {p: set() for p in policies}
        with (path / "traces.jsonl").open("rb") as stream:
            for uid in sorted(mask):
                stats = {}
                for p in policies:
                    trace = [json.loads(next(stream)) for _ in range(h)]
                    if any((r["user_id"], r["run_id"], r["seed"]) != (uid, p, seed) for r in trace):
                        raise ValueError("Trace non appariée")
                    stats[p] = session_checks(trace, mask[uid], h, raw_by_user[uid])
                    items[p].update(r["video_id"] for r in trace)
                    for key, expected in stats[p].items():
                        saved = by_model[p][str(uid)].get(key)
                        if expected is None and saved is None:
                            continue
                        if (
                            expected is None
                            or saved is None
                            or not math.isclose(expected, saved, abs_tol=1e-12)
                        ):
                            raise ValueError("Écart entre les traces et la mesure par profil")
                    sessions += 1
                for key, records in diffs.items():
                    a, b = (stats[p][key] for p in policies[:2])
                    if a is not None and b is not None:
                        records[uid].append(b - a)
            if stream.read(1):
                raise ValueError("Décisions supplémentaires")
        if {p: len(x) for p, x in items.items()} != read(path / "manifest.json")["unique_items"]:
            raise ValueError("Couverture incohérente")
        print(seed, "sessions", len(mask) * 4, flush=True)
    for key, records in diffs.items():
        means = np.array([fmean(x) for x in records.values() if len(x) == len(seeds)])
        effect = result["primary"]["effects"][key]
        if len(means) != effect["n"]:
            raise ValueError("Support des critères principaux différent")
        if len(means) < 2:
            if effect["direction"] != "insufficient":
                raise ValueError("Support insuffisant")
            continue
        rng = np.random.default_rng(2026)
        boot = [rng.choice(means, len(means), replace=True).mean() for _ in range(1000)]
        low, high = np.percentile(boot, [1.25, 98.75])
        np.testing.assert_allclose(
            [effect["value"], effect["lower_ci"], effect["upper_ci"]],
            [means.mean(), low, high],
            atol=1e-12,
            rtol=0,
        )
    return dict(
        profiles=len(mask),
        seeds=seeds,
        sessions=sessions,
        decisions=sessions * h,
        sha256=meta["checksum"],
        reading=result["primary"]["reading"],
    )


if __name__ == "__main__":
    print(json.dumps(verify()))
