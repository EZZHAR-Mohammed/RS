from collections import Counter
from itertools import combinations

import numpy as np


def session(rows: list) -> dict:
    raw = np.array([x["watch_ratio"] for x in rows], float)
    norm = np.array([x["normalized"] for x in rows])
    levels = [
        [{tuple(p[:k]) for p in x["category_paths"] if len(p) >= k} for x in rows] for k in range(1, 4)
    ]
    roots = levels[0]
    distances = [1 - len(a & b) / len(a | b) for a, b in combinations(roots, 2) if a and b]
    counts = Counter(r for labels in roots for r in labels)
    p = np.array(list(counts.values())) / max(sum(counts.values()), 1)
    lat = [x["latency_ms"] for x in rows]
    result = dict(
        watch_normalized=norm.mean(),
        horizon=len(rows),
        item_repeat=1 - len({x["video_id"] for x in rows}) / len(rows),
        latency_p50_ms=np.median(lat),
        latency_p95_ms=np.percentile(lat, 95),
        entropy_bits=-np.sum(p * np.log2(p)),
    )
    if distances:
        result["ILD"] = np.mean(distances)
    if np.isfinite(raw).all():
        result.update(
            watch_raw=raw.mean(),
            return_raw=raw.sum(),
            discounted_raw=raw @ (0.95 ** np.arange(len(rows))),
        )
    for k, nodes in enumerate(levels):
        matches = [int(bool(a & b)) for a, b in zip(nodes, nodes[1:]) if a and b]
        if matches:
            result[f"repeat_level_{k + 1}"] = np.mean(matches)
    return {k: float(v) for k, v in result.items()}


def ci(values: list, seed: int, n: int) -> tuple:
    x = np.asarray(values)
    rng = np.random.default_rng(seed)
    if not len(x) or n < 1:
        raise ValueError("Bootstrap sans données")
    means = np.concatenate(
        [x[rng.integers(0, len(x), size=(min(n - i, 32), len(x)))].mean(1) for i in range(0, n, 32)]
    )
    return float(x.mean()), *map(float, np.quantile(means, [0.025, 0.975]))
