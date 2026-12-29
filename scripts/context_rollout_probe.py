"""Post-hoc E7 inference diagnostic with new trajectories and fixed Big candidate panels."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue, engine
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import context_summary, contextual
from ai_engine.rec_lab.evaluation.context_contract import protocol_hash
from ai_engine.rec_lab.evaluation.context_summary import check_trace, paired, session_metrics
from ai_engine.rec_lab.evaluation.contextual import FIELDS, SCENARIOS, initial, rollout

METRICS = (
    "ILD",
    "repeat_level_1",
    "repeat_level_2",
    "repeat_level_3",
    "recent_root",
    "ahsa_f",
    "watch_normalized",
    "seconds_per_step",
    "entropy_bits",
)


class NoDirectExposure:
    """Keep E7's actual encoder, learned critic and AHSA diagnostics without mutating them."""

    def __init__(self, net):
        self.encoder, self.ahsa, self._q = net.encoder, net.ahsa, net.critic

    def critic(self, z, e, exposure):
        return self._q(z, e, torch.zeros_like(exposure))


def contrast(values: np.ndarray, reference: np.ndarray, bootstrap: int) -> dict:
    delta = values - reference
    valid = np.isfinite(delta).all(0)
    avg = delta[:, valid].mean(0)
    return dict(
        **paired(delta, bootstrap), higher=int((avg > 1e-10).sum()), lower=int((avg < -1e-10).sum())
    )


def check_inputs(source: Path) -> dict:
    m = read(source / "manifest.json")
    p = read(source / "protocol.json")
    base = read(source / "summary/manifest.json")
    if (
        p["mode"] != "real"
        or p["simulator"] != "contextual"
        or p["feedback"] != "predicted"
        or p["seeds"] != [42, 73, 101]
        or tuple(p["scenarios"]) != SCENARIOS
        or p["horizon"] != 20
        or p["catalogue"] != 128
        or p["window_seconds"] != 60
        or protocol_hash(p) != m["protocol_hash"]
        or m["checksums"]["protocol.json"] != digest(source / "protocol.json")
        or m["checksums"]["profiles.npz"] != digest(source / "profiles.npz")
        or p["code"]["contextual.py"] != digest(Path(contextual.__file__))
        or base["script"] != digest(Path(context_summary.__file__))
        or base["source"] != digest(source / "manifest.json")
        or base["checksums"]["profiles.npz"] != digest(source / "summary/profiles.npz")
    ):
        raise ValueError("Source contextuelle incompatible")
    for seed in p["seeds"]:
        for scenario in SCENARIOS:
            for label in ("E2", "E7"):
                name = f"{seed}-{scenario}-{label}.npz"
                if m["checksums"][name] != digest(source / name):
                    raise ValueError("Trace de référence incompatible")
    return p


@torch.inference_mode()
def run(source: Path, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    p = check_inputs(source)
    cat = catalogue(True)
    torch.set_num_threads(p["threads"])
    duration = np.array([(item["duration_ms"] or 0) / 1000 for item in cat.items])
    with np.load(source / "profiles.npz", allow_pickle=False) as f:
        warm = dict(f)
    users = warm.pop("users")
    with np.load(source / "summary/profiles.npz", allow_pickle=False) as f:
        if not np.array_equal(users, f["users"]) or len(users) != p["users"]:
            raise ValueError("Profils incompatibles")
        original = {k: f[k] for k in f.files if k.startswith(("cold-E", "warm-E"))}
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(
        mode="real",
        simulator="contextual",
        feedback="predicted",
        diagnostic="E7_no_direct_Q_exposure",
        post_hoc=True,
        source=source.name,
        protocol_hash=protocol_hash(p),
        source_hash=digest(source / "manifest.json"),
        summary_hash=digest(source / "summary/manifest.json"),
        script=digest(Path(__file__)),
        checkpoints=p["checkpoints"],
        seeds=p["seeds"],
        horizon=p["horizon"],
        bootstrap=p["bootstrap"],
        users=len(users),
    )
    save(dest / "protocol.json", info)
    traces = {}
    coverage = []
    for seed in p["seeds"]:
        group = p["pairs"][str(seed)]
        nets = {}
        for key in ("E2", "E7"):
            rid = group[key]
            net, m = engine(True, rid)
            if m["seed"] != seed or m["model"] != key or m["best_sha256"] != p["checkpoints"][rid]:
                raise ValueError("Poids incompatibles")
            nets[key] = net
        scoring = NoDirectExposure(nets["E7"])
        for scenario in SCENARIOS:
            start = initial(warm, scenario)
            with np.load(source / f"{seed}-{scenario}-E7.npz", allow_pickle=False) as f:
                panels = f["panels"]
                first = f["video_id"][:, 0]
            with np.load(source / f"{seed}-{scenario}-E2.npz", allow_pickle=False) as f:
                if not np.array_equal(panels, f["panels"]):
                    raise ValueError("Panneaux différents")
            chunks = []
            for i in range(0, len(users), p["batch"]):
                if (dest / "cancel.flag").exists():
                    raise SystemExit(2)
                part = slice(i, i + p["batch"])
                chunks.append(
                    rollout(
                        cat,
                        nets["E2"],
                        scoring,
                        "E7",
                        torch.tensor(panels[part] + 1),
                        {k: v[part] for k, v in start.items()},
                        p["horizon"],
                        p["gap_seconds"],
                    )
                )
            trace = {k: np.concatenate([x[k] for x in chunks]) for k in FIELDS}
            check_trace(trace, panels, start["hist"].numpy(), duration, p["gap_seconds"])
            if scenario == "cold" and not np.array_equal(trace["video_id"][:, 0], first):
                raise ValueError("Le premier choix à vide doit rester identique")
            file = dest / f"{seed}-{scenario}.npz"
            np.savez_compressed(file, **trace)
            scores = session_metrics(cat.nodes.numpy(), cat.roots.numpy(), trace)
            for key, values in scores.items():
                traces.setdefault(f"{scenario}-{key}", []).append(values)
            coverage.append(
                dict(
                    seed=seed,
                    scenario=scenario,
                    value=len(np.unique(trace["video_id"])) / len(cat.available),
                )
            )
            print(seed, scenario, len(users), round(time.perf_counter() - started, 1), "s", flush=True)
    np.savez_compressed(dest / "profiles.npz", users=users, **traces)
    results = []
    for scenario in SCENARIOS:
        for metric in METRICS:
            values = np.stack(traces[f"{scenario}-{metric}"])
            e2, e7 = (original[f"{scenario}-{k}-{metric}"] for k in ("E2", "E7"))
            results.append(
                dict(
                    scenario=scenario,
                    metric=metric,
                    probe=paired(values, p["bootstrap"]),
                    E2=paired(e2, p["bootstrap"]),
                    E7=paired(e7, p["bootstrap"]),
                    vs_E2=contrast(values, e2, p["bootstrap"]),
                    vs_E7=contrast(values, e7, p["bootstrap"]),
                    E7_vs_E2=contrast(e7, e2, p["bootstrap"]),
                )
            )
    save(dest / "aggregate.json", dict(**info, metrics=results, coverage=coverage))
    with (dest / "results.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario",
                "metric",
                "estimate",
                "value",
                "lower_ci",
                "upper_ci",
                "n",
                "seed_std",
                *p["seeds"],
            ]
        )
        for row in results:
            for k in ("E2", "E7", "probe", "vs_E2", "vs_E7", "E7_vs_E2"):
                x = row[k]
                writer.writerow(
                    [
                        row["scenario"],
                        row["metric"],
                        k,
                        x["value"],
                        x["lower_ci"],
                        x["upper_ci"],
                        x["n"],
                        x["seed_std"],
                        *x["by_seed"],
                    ]
                )
    save(
        dest / "manifest.json",
        dict(
            seconds=time.perf_counter() - started,
            decisions=len(users) * len(coverage) * p["horizon"],
            checksums={f.name: digest(f) for f in sorted(dest.iterdir()) if f.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    run(folder(args.source, "contextual"), folder(args.output, "contextual_probes"))
