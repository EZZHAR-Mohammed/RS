"""Reproduce all paired V2 contrasts and the nested log-time decomposition from local traces."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from scripts import tau_v2_separation as study
from scripts.review_tau_sensitivity import bootstrap

PAIRS = (
    ("v2", "train_category"),
    ("base", "v2"),
    ("current", "base"),
    ("current", "reverse"),
    ("history", "base"),
    ("history", "other"),
    ("current", "v2"),
    ("history", "v2"),
)


def variance(moments, index):
    keep = moments[0] > 0
    n = moments[0, keep]
    s, q, cell = moments[index : index + 3, keep]
    total = q.sum() - s.sum() ** 2 / n.sum()
    components = np.array(
        [(s * s / n).sum() - s.sum() ** 2 / n.sum(), cell.sum() - (s * s / n).sum(), q.sum() - cell.sum()]
    )
    if total <= 0 or components.min() < -1e-6 or not np.isclose(total, components.sum()):
        raise ValueError("Décomposition invalide")
    return dict(
        variance=total / n.sum(),
        **dict(
            zip(
                ("categories", "profiles_in_category", "states_in_profile_category"),
                np.maximum(components, 0.0) / total,
                strict=True,
            )
        ),
    )


def aggregate(block):
    valid = block[:, 0] > 0
    values = block[valid]
    metrics = {}
    delta = {}
    event, user = bootstrap(values[:, 1:], values[:, 0], study.SEED, 1000)
    for j, name in enumerate(study.ARMS):
        metrics[name] = {
            k: float(a[0, j + offset])
            for k, a, offset in (
                ("mae", event, 0),
                ("mse", event, len(study.ARMS)),
                ("user_mae", user, 0),
                ("user_mse", user, len(study.ARMS)),
            )
        }
    for left, right in PAIRS:
        out = {}
        for aggregate_name, x in (("event", event), ("user", user)):
            for metric, start in (("mae", 0), ("mse", len(study.ARMS))):
                y = x[:, study.ARMS.index(left) + start] - x[:, study.ARMS.index(right) + start]
                out[aggregate_name + "_" + metric] = [
                    float(y[0]),
                    *np.quantile(y[1:], [0.025, 0.975]).tolist(),
                ]
        delta[left + "-" + right] = out
    return dict(
        events=int(values[:, 0].sum()), profiles=int(valid.sum()), metrics=metrics, contrasts=delta
    )


def summarize(dest):
    torch.set_num_threads(1)
    m = read(dest / "manifest.json")
    paths = [dest / f"part-{p:02d}.npz" for p in range(1, 33)]
    if m["checksums"] != {f.name: digest(f) for f in [dest / "protocol.json", *paths]}:
        raise ValueError("Traces incomplètes")
    p = read(dest / "protocol.json")
    prior = folder(study.rec.ID, "tau_audits")
    if (
        p["mode"] != "real"
        or p["split"] != "val"
        or p["script"] != digest(Path(study.__file__))
        or p["reference"] != digest(prior / "report.json")
        or m["sample_sha256"] != study.rec.prior.SAMPLE
        or p["arms"] != list(study.ARMS)
        or p["groups"] != list(study.GROUPS)
    ):
        raise ValueError("Campagne différente")
    parts = []
    moments = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            parts.append(z["profiles"])
            moments.append(z["moments"])
    rows = np.concatenate(parts)
    stats = np.sum(moments, axis=0)
    if (
        rows.shape != (6884, len(study.GROUPS), 1 + 2 * len(study.ARMS))
        or not np.isfinite(rows).all()
        or not np.allclose(rows[:, 0], rows[:, 1:4].sum(1), rtol=1e-11, atol=1e-10)
        or not np.allclose(rows[:, 0], rows[:, 3:6].sum(1), rtol=1e-11, atol=1e-10)
    ):
        raise ValueError("Groupes non réconciliés")
    result = {k: aggregate(rows[:, j, :]) for j, k in enumerate(study.GROUPS)}
    reference = read(prior / "report.json")["metrics"]["v2"]
    f = read(prior / "mean_profile_full.json")
    time = variance(stats, 3)
    if (
        stats[0].sum() != 22626807
        or abs(time["categories"] + f["log_variance"]["fraction"] - 1) > 1e-8
        or [result[k]["events"] for k in study.GROUPS[:4]] != [1156061, 77240, 546827, 531994]
        or any(
            abs(reference[k] - result["all"]["metrics"]["v2"][k]) > 1e-8
            for k in ("mae", "mse", "user_mse")
        )
        or result["absent"]["contrasts"]["history-base"]["event_mse"][0] != 0
    ):
        raise ValueError("Résultats V2 incompatibles avec le bilan original")
    return dict(
        manifest=digest(dest / "manifest.json"),
        script=digest(Path(__file__)),
        mode=p["mode"],
        split=p["split"],
        seed=42,
        bootstrap=1000,
        sampling_seed=study.SEED,
        groups=result,
        log_time=time,
        raw=variance(stats, 6),
        nodes=int((stats[0] > 0).sum()),
        cells=int(stats[1].sum()),
        singletons=int(stats[2].sum()),
        support=m["stats"],
        train=p["train"],
        seconds=m["seconds"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    dest = folder(study.ID, "tau_audits")
    report = summarize(dest)
    target = dest / "report.json"
    if args.verify:
        if read(target) != report:
            raise ValueError("Rapport différent")
    elif target.exists():
        raise FileExistsError(target)
    else:
        save(target, report)
    print(target, digest(target))
    print(report["log_time"], report["raw"])
