"""Paired post-freeze replay summaries. Never open raw Small feedback here."""

import math
from pathlib import Path

import numpy as np

from ..common import fingerprint, folder, read, root, save
from ..data.acquire import digest
from .protocol import checked
from .validation import PANEL_SEED, summarize

FILES = {"traces.jsonl", "validation.json", "users.json", "results.json", "results.csv"}
PRIMARY = ("watch_raw", "ILD")
FAMILY_ALPHA = 0.05
METRICS = (
    "watch_raw",
    "watch_normalized",
    "ILD",
    "return_raw",
    "discounted_raw",
    "item_repeat",
    "entropy_bits",
    "repeat_level_1",
    "repeat_level_2",
    "repeat_level_3",
    "latency_p50_ms",
    "latency_p95_ms",
)


def primary_effect(values: np.ndarray, baseline: np.ndarray, bootstrap: int) -> dict:
    """E7 minus E2 on the same profiles, averaging the fixed seeds before resampling."""
    if values.shape != baseline.shape or values.ndim != 2 or values.shape[0] != 3:
        raise ValueError("Trois graines appariées requises")
    if not (np.isfinite(values).all() and np.isfinite(baseline).all()) or bootstrap < 1:
        raise ValueError("Mesures ou bootstrap invalides")
    delta = (values - baseline).mean(axis=0)
    n = len(delta)
    ref = float(baseline.mean()) if n else None
    mean = float(delta.mean()) if n else None
    result = dict(
        n=n,
        value=mean,
        e2=ref,
        e7=float(values.mean()) if n else None,
        relative_pct=100 * mean / ref if ref else None,
        lower_ci=None,
        upper_ci=None,
        direction="insufficient",
    )
    if n < 2:
        return result
    # Same profile draws as metrics.ci, with two-sided Bonferroni tails for the two endpoints.
    rng = np.random.default_rng(PANEL_SEED)
    samples = np.concatenate(
        [
            delta[rng.integers(0, n, size=(min(bootstrap - i, 32), n))].mean(1)
            for i in range(0, bootstrap, 32)
        ]
    )
    tail = FAMILY_ALPHA / (2 * len(PRIMARY))
    lo, hi = map(float, np.quantile(samples, [tail, 1 - tail]))
    direction = "higher" if lo > 0 else "lower" if hi < 0 else "uncertain"
    return dict(result, lower_ci=lo, upper_ci=hi, direction=direction)


def joint_reading(effects: dict) -> str:
    """An interval containing zero cannot establish equivalence or non-inferiority."""
    directions = {effects[k]["direction"] for k in PRIMARY}
    if "insufficient" in directions:
        return "insufficient"
    if "uncertain" in directions:
        return "inconclusive"
    if directions == {"higher", "lower"}:
        return "trade_off"
    return "both_higher" if directions == {"higher"} else "both_lower"


def aggregate(paths: list[Path], lock: dict, mask: dict, protocol_hash: str, *, mode: str) -> dict:
    cfg = lock["evaluation"]
    seeds = cfg["seeds"]
    support = lock["support"]
    if (
        seeds != [42, 73, 101]
        or len(paths) != len(seeds)
        or support["mask_sha256"] != fingerprint(mask)
        or support["profiles"] != len(mask)
        or support["rules"]["seeds"] != seeds
        or support["rules"]["horizon"] != cfg["horizon"]
        or not mask
        or min(map(len, mask.values())) < cfg["horizon"]
    ):
        raise ValueError("Contrat, graines ou masque de replay incompatibles")
    catalogue = len({item for ids in mask.values() for item in ids})
    uids = [str(u) for u in sorted(mask)]
    records, coverage = {}, {}
    for path in paths:
        m = read(path / "manifest.json")
        seed = m["seed"]
        if seed in records or seed not in seeds:
            raise ValueError("Graine manquante, dupliquée ou inattendue")
        pair = lock["paired"][str(seed)]
        base = pair["E2"]
        group = dict(E2=base, E7=pair["E7"], Greedy="greedy:" + base, Popularity="popularity")
        if (
            m["mode"] != mode
            or m["simulator"] != "static_replay"
            or m["protocol_hash"] != protocol_hash
            or m["reference"] != base
            or m["support"] != support
            or m["checkpoints"] != {r: lock["checkpoints"][r] for r in pair.values()}
            or any(sorted(m[k]) != sorted(mask) for k in ("users", "users_considered"))
            or set(m["checksums"]) != FILES
            or set(m["unique_items"]) != set(group.values())
            or any(digest(path / name) != m["checksums"][name] for name in FILES)
        ):
            raise ValueError("Rapport de replay incomplet, altéré ou hors protocole")
        data = read(path / "users.json")
        if set(data) != set(group.values()):
            raise ValueError("Politiques hors contrat")
        records[seed] = {}
        for policy, rid in group.items():
            if set(data[rid]) != set(uids):
                raise ValueError("Profils non appariés")
            for values in data[rid].values():
                if (
                    values.get("horizon") != cfg["horizon"]
                    or values.get("item_repeat") != 0
                    or not {"watch_raw", "watch_normalized"} <= values.keys()
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in values.values())
                    or values["watch_raw"] < 0
                    or not 0 <= values["watch_normalized"] <= 1
                    or not 0 <= values.get("ILD", 0) <= 1
                ):
                    raise ValueError("Observation manquante, horizon ou mesure invalide")
            records[seed][policy] = data[rid]
            n = m["unique_items"][rid]
            if type(n) is not int or not cfg["horizon"] <= n <= catalogue:
                raise ValueError("Couverture hors support")
            coverage.setdefault(policy, {})[str(seed)] = n / catalogue
    metrics, effects = [], {}
    for policy in records[seeds[0]]:
        for key in METRICS:
            for delta in (False, True) if policy != "E2" else (False,):
                required = (policy, "E2") if delta else (policy,)
                valid = [u for u in uids if all(key in records[s][p][u] for s in seeds for p in required)]
                values = np.array([[records[s][policy][u][key] for u in valid] for s in seeds], float)
                if delta:
                    baseline = np.array([[records[s]["E2"][u][key] for u in valid] for s in seeds], float)
                    if policy == "E7" and key in PRIMARY:
                        effects[key] = primary_effect(values, baseline, cfg["bootstrap"])
                    values -= baseline
                if valid:
                    stats = summarize(values, cfg["bootstrap"])
                else:
                    stats = dict(value=None, lower_ci=None, upper_ci=None, seed_std=None, n=0)
                stats["by_seed"] = values.mean(axis=1).tolist() if valid else [None] * len(seeds)
                metrics.append(dict(model=policy, metric=("delta_" if delta else "") + key, **stats))
    return dict(
        mode=mode,
        simulator="static_replay",
        split="small_eval",
        protocol_hash=protocol_hash,
        seed_order=seeds,
        horizon=cfg["horizon"],
        bootstrap=cfg["bootstrap"],
        users=len(mask),
        profiles_exhausting_catalogue=sum(len(items) == cfg["horizon"] for items in mask.values()),
        reference="E2",
        primary=dict(
            contrast="E7-E2",
            method="paired_profile_percentile_bonferroni",
            bootstrap_seed=PANEL_SEED,
            family_alpha=FAMILY_ALPHA,
            interval_level=1 - FAMILY_ALPHA / len(PRIMARY),
            effects=effects,
            reading=joint_reading(effects),
        ),
        catalogue=catalogue,
        coverage={k: dict(by_seed=v, mean=sum(v.values()) / len(seeds)) for k, v in coverage.items()},
        metrics=metrics,
    )


def export_replay(exports: list[str], output: str) -> None:
    lock, mask = checked()
    key = digest(root(True) / "frozen.json")
    paths = [folder(name, "exports") for name in exports]
    dest = folder(output, "replays")
    report = aggregate(paths, lock, mask, key, mode="real")
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "aggregate.json", report)
    save(
        dest / "manifest.json",
        dict(
            protocol_hash=key,
            source_hashes={p.name: digest(p / "manifest.json") for p in paths},
            checksum=digest(dest / "aggregate.json"),
            aggregator=digest(Path(__file__)),
        ),
    )
    print(dest, len(report["metrics"]), "mesures")
