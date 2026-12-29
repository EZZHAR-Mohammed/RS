"""Audit the frozen tau contrasts and bootstrap paired differences by Big validation profile."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from scripts import tau_sensitivity as probe


def bootstrap(sums: np.ndarray, counts: np.ndarray, seed: int, replicates: int):
    """Same draws for all contrasts, including cluster ratios and equal-user means."""
    if not len(counts) or (counts <= 0).any() or not np.isfinite(sums).all():
        raise ValueError("Profils invalides")
    rng = np.random.default_rng(seed)
    a = torch.from_numpy(sums)
    n = torch.from_numpy(counts)
    event, user = [], []
    for start in range(0, replicates, 32):
        size = min(32, replicates - start)
        w = torch.from_numpy(
            np.stack(
                [np.bincount(rng.integers(len(n), size=len(n)), minlength=len(n)) for _ in range(size)]
            )
        ).double()
        event.append(((w @ a) / (w @ n)[:, None]).numpy())
        user.append(((w @ (a / n[:, None])) / len(n)).numpy())
    return (
        np.vstack((sums.sum(0) / counts.sum(), np.concatenate(event))),
        np.vstack(((sums / counts[:, None]).mean(0), np.concatenate(user))),
    )


def differences(block: np.ndarray, labels: list, seed: int, n: int):
    valid = block[:, 0] > 0
    event, user = bootstrap(block[valid, 1:], block[valid, 0], seed, n)
    result = {}
    for base in (
        "v1",
        "fixed_15",
        "fixed_30",
        "fixed_60",
        "fixed_180",
        "category",
        "mean_profile",
        "no_user",
        "reference",
    ):
        j = labels.index(base)
        for i, name in enumerate(labels):
            if i == j:
                continue
            contrast = {}
            for metric, offset in (("mae", 0), ("mse", len(labels))):
                for weighting, array in (("event", event), ("user", user)):
                    v = array[:, i + offset] - array[:, j + offset]
                    contrast[weighting + "_" + metric] = [
                        float(v[0]),
                        *np.quantile(v[1:], [0.025, 0.975]).tolist(),
                    ]
            result[name + "-" + base] = contrast
    return result


def contributions(rows):
    a = rows.sum(0)
    n = int(a[0])
    result = {}
    for j, name in enumerate(probe.PARTS, 1):
        avg = a[j] / n
        var = max(0, a[j + len(probe.PARTS)] / n - avg**2)
        # The bias is shared exactly. Squaring float32 before summation introduces roundoff.
        if name == "bias":
            var = 0.0
        result[name] = dict(mean=avg, sd=math.sqrt(var))
    return dict(n=n, **result)


def bound_stats(h, counts):
    n = int(h.sum())
    low, high, live = map(int, counts)
    if low + high > n or n != 22626807:
        raise ValueError("Effectif de temps incompatible")
    q = []
    for p in (0.05, 0.5, 0.95):
        idx = np.searchsorted(np.cumsum(h), math.ceil(n * p))
        q.append(
            15.0
            if n * p <= low
            else 3600.0
            if n * p > n - high
            else 15 * 240 ** ((idx + 0.5) / probe.BINS)
        )
    return dict(n=n, low=low, high=high, reachable=live, quantiles_s=q)


def summarize(dest: Path):
    manifest = read(dest / "manifest.json")
    names = ["protocol.json", "train.json"] + [f"part-{i:02d}.npz" for i in range(1, 33)]
    if (
        manifest["checksums"] != {k: digest(dest / k) for k in names}
        or manifest["sample_sha256"] != probe.review.SAMPLE
    ):
        raise ValueError("Traces modifiées ou incomplètes")
    cfg = read(dest / "protocol.json")
    labels = cfg["arms"]
    if (
        labels != [*probe.ARMS, "reference"]
        or cfg["groups"] != list(probe.GROUPS)
        or cfg["script"] != digest(Path(probe.__file__))
        or cfg["export"] != probe.review.EXPORT_SHA
        or cfg["split"] != "val"
        or cfg["mode"] != "real"
        or manifest["users"] != 6884
    ):
        raise ValueError("Protocole incompatible")
    shards = []
    for k in names[2:]:
        with np.load(dest / k, allow_pickle=False) as data:
            shards.append(dict(data))

    def join(key):
        return np.concatenate([s[key] for s in shards])

    totals = join("totals")
    hist = sum(s["hist"] for s in shards)
    bounds = sum(s["bounds"] for s in shards)
    if (
        totals.shape != (6884, len(probe.GROUPS), 1 + 2 * len(labels))
        or not np.isfinite(totals).all()
        or not np.allclose(totals[:, 0], totals[:, 1:4].sum(1), rtol=1e-10, atol=1e-10)
    ):
        raise ValueError("Groupes incohérents")
    a = contributions(join("active"))
    m = contributions(join("moments"))
    summaries = {}
    contrasts = {}
    torch.set_num_threads(1)
    for g, group in enumerate(probe.GROUPS):
        total = totals[:, g].sum(0)
        n = total[0]
        summaries[group] = dict(
            n=int(n),
            profiles=int((totals[:, g, 0] > 0).sum()),
            metrics={
                label: dict(mae=total[1 + j] / n, mse=total[1 + len(labels) + j] / n)
                for j, label in enumerate(labels)
            },
        )
        if group != "unmatched":
            contrasts[group] = differences(totals[:, g], labels, **cfg["bootstrap"])
    times = {label: bound_stats(hist[j], bounds[j]) for j, label in enumerate(probe.ARMS)}
    for seconds in probe.FIXED:
        times[f"fixed_{seconds}"].update(reachable=None, quantiles_s=[seconds] * 3)
    sources = read(dest / "offset_sources.json")
    if (
        sources["protocol"] != digest(dest / "protocol.json")
        or sources["script"] != digest(Path(probe.__file__).with_name("tau_offset_sources.py"))
        or sources["train"]["sample_sha256"] != read(dest / "train.json")["sample_sha256"]
    ):
        raise ValueError("Origine des décalages non vérifiée")
    full = summaries["all"]["metrics"]
    if (
        m["n"] != 1051538
        or a["n"] != 22626807
        or times["v1"]["low"] != 22624603
        or times["no_user"]["low"] != 11
        or summaries["all"]["n"] != 1156061
        or summaries["rare"]["n"] != 5017
        or summaries["recent"]["n"] != 77240
        or abs(a["user"]["mean"] + 3.31594925) > 1e-5
    ):
        raise ValueError("Support différent du contrôle initial")
    for label, expected in dict(
        v1=0.18412441250,
        no_user=0.18411436446,
        reference=0.18409926682,
        fixed_15=0.18412441413,
        fixed_30=0.18411883789,
        fixed_60=0.18411477473,
        fixed_180=0.18410276793,
    ).items():
        if abs(full[label]["mae"] - expected) > 1e-8:
            raise ValueError("MAE différente du contrôle précédent " + label)
    if abs(full["v1"]["mse"] + cfg["reg"] - 0.05814319482) > 1e-8:
        raise ValueError("Perte différente du contrôle précédent")
    train = read(dest / "train.json")
    t = train["stats"]
    train["slope"] = {
        k: (t[k + "_plus_sse"] - t[k + "_minus_sse"]) / (2 * train["epsilon"] * t[k + "_n"])
        for k in ("all", "recent", "later")
    }
    return dict(
        source=digest(dest / "manifest.json"),
        decomposition_sha256=digest(dest / "offset_sources.json"),
        script=digest(Path(__file__)),
        times=times,
        train=train,
        groups=summaries,
        offset_by_state=m,
        offset_by_active_node=a,
        contrasts=contrasts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=folder(probe.ID, "tau_audits"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    target = args.dest / "report.json"
    report = summarize(args.dest)
    if args.verify:
        if read(target) != report:
            raise ValueError("Rapport différent")
    elif target.exists():
        raise FileExistsError(target)
    else:
        save(target, report)
    print("Big val", report["groups"]["all"]["n"], "événements", len(report["times"]), "variantes")
    print("SHA-256", digest(target))
