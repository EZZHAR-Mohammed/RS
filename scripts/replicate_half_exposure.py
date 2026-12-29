"""Replicate E7's half-exposure diagnostic on a disjoint subset of Big validation."""

import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from scripts import evaluate_tau_pilot as p

ID = "half-confirm-768-v1"
MODELS = ("E2", "E3", "E7", "E7_half")
PAIRS = (("E7_half", "E7"), ("E7_half", "E2"), ("E7_half", "E3"))
RANK = ("NDCG@10", "HR@10")
SEED = 2027
N = 768


def select(users, prior):
    excluded = p.select(users)
    if not np.array_equal(users[excluded], prior):
        raise ValueError("Mauvais pilote")
    possible = np.setdiff1d(np.arange(len(users)), excluded)
    chosen = np.sort(np.random.default_rng(SEED).choice(possible, N, replace=False))
    if np.intersect1d(users[chosen], prior).size:
        raise ValueError("Sous-ensembles partagés")
    return chosen


def ranking(dest, nets, users, source, old):
    cat = p.catalogue(True)
    val = p.val.validation_split(
        True, [read(folder(f"colab-full-E7-{s}") / "manifest.json") for s in p.SEEDS]
    )
    rng, ties = p.val.panel_generators()
    sample, panels = hashlib.sha256(), hashlib.sha256()
    traces = defaultdict(list)
    for part, ds in enumerate(p.val.partitioned(val), 1):
        if (dest / "cancel.flag").exists():
            raise SystemExit(2)
        sample.update(ds.x.numpy().tobytes())
        original = p.ablation_report.load_npz(source / f"part-{part:02d}.npz")
        keep = torch.from_numpy(np.isin(ds.x[:, 0].long().numpy(), users))
        idx0 = torch.where(keep)[0]
        candidates, priorities = [], []
        for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
            ids = p.candidates(cat.available, ds.x[idx, 1].long(), 128, rng)
            panels.update(ids.numpy().tobytes())
            priority = torch.rand(ids.shape, generator=ties)
            candidates.append(ids[keep[idx]])
            priorities.append(priority[keep[idx]])
        cand, tie = torch.cat(candidates), torch.cat(priorities)
        for subset in torch.arange(len(idx0)).split(ds.cfg["batch"]):
            if not len(subset):
                continue
            idx = idx0[subset]
            s = ds.state(idx)
            for k, col in (("user", 0), ("index", 2), ("item", 1)):
                value = ds.x[idx, col].long().numpy() - int(k == "item")
                np.testing.assert_array_equal(value, original[k][idx.numpy()])
                traces[k].append(value)
            for seed, group in nets.items():
                enc = group["E7"].encoder
                ids = cand[subset]
                z = enc.state(s)[0]
                e = enc.items(ids)
                pre = p.ablation_ranks.exposure(group["E7"].ahsa, s, ids, z)
                empty = torch.zeros_like(pre)
                for model in MODELS:
                    x = pre * 0.5 if model == "E7_half" else pre if model == "E7" else empty
                    q = group[model.removesuffix("_half")].critic(z, e, x)
                    rank = p.big_rank_probe.rank(q, tie[subset]).numpy().astype(np.uint8)
                    key = f"{seed}-{model}"
                    if model != "E7_half":
                        np.testing.assert_array_equal(rank, original[key][idx.numpy()])
                    traces[key].append(rank)
        if part % 8 == 0:
            print("Classement", part, "/32", flush=True)
    if sample.hexdigest() != old["sample_sha256"] or panels.hexdigest() != old["panel_sha256"]:
        raise ValueError("Validation ou candidats différents")
    data = {k: np.concatenate(v) for k, v in traces.items()}
    np.testing.assert_array_equal(np.unique(data["user"]), users)
    np.savez_compressed(dest / "ranks.npz", **data)
    return data


def simulation(dest, nets, source, profiles, pick):
    cat = p.catalogue(True)
    start = p.initial({k: profiles[k][pick] for k in ("hist", "feedback", "elapsed")}, "warm")
    duration = np.array([(item["duration_ms"] or 0) / 1000 for item in cat.items])
    for seed, group in nets.items():
        panels = None
        for name in MODELS:
            if name != "E7_half":
                with np.load(source / f"{seed}-warm-{name}.npz", allow_pickle=False) as f:
                    if panels is None:
                        panels = f["panels"][pick]
                    else:
                        np.testing.assert_array_equal(f["panels"][pick], panels)
                    log = {k: f[k][pick] for k in p.FIELDS}
            else:
                policy = p.Policy(group["E7"], group["E7"], True)
                chunks = []
                for i in range(0, len(pick), 96):
                    if (dest / "cancel.flag").exists():
                        raise SystemExit(2)
                    ix = slice(i, i + 96)
                    chunks.append(
                        p.rollout(
                            cat,
                            group["E2"],
                            policy,
                            "E7",
                            torch.tensor(panels[ix] + 1),
                            {k: v[ix] for k, v in start.items()},
                            20,
                            2.0,
                        )
                    )
                log = {k: np.concatenate([chunk[k] for chunk in chunks]) for k in p.FIELDS}
            p.check_trace(log, panels, start["hist"].numpy(), duration, 2.0)
            np.savez_compressed(dest / f"{seed}-{name}.npz", **log)
        print("Trajectoires avec historique", seed, flush=True)


def summarize(dest, data):
    users = data["user"]
    series = defaultdict(list)
    cat = p.catalogue(True)
    for seed in p.SEEDS:
        for model in MODELS:
            ranks = p.profile_measures(users, data[f"{seed}-{model}"], np.ones(len(users), bool), (10,))
            log = p.ablation_report.load_npz(dest / f"{seed}-{model}.npz")
            stats = p.session_metrics(cat.nodes.numpy(), cat.roots.numpy(), log)
            stats["lag_2"] = p.lagged(cat.roots.numpy(), log["video_id"], 2)
            for k in p.SIM:
                series[model + "-" + k].append(stats[k])
            for k in RANK:
                series[model + "-" + k].append(ranks[k])
    arrays = {k: np.stack(v) for k, v in series.items()}
    if any(v.shape != (3, N) for v in arrays.values()):
        raise ValueError("Profils non alignés")
    return dict(
        events=len(users),
        profiles=N,
        per_policy_decisions=N * 20 * 3,
        metrics=p.summarize(arrays, (*RANK, *p.SIM), MODELS, PAIRS),
    )


@torch.inference_mode()
def run(dest):
    start = time.perf_counter()
    ranks = folder("full-ablations-v1", "ablation_ranks")
    sim = folder("full-ablations", "contextual")
    previous = folder("tau-decay-v1", "tau_evaluations")
    old, params = p.ablation_report.verified(ranks, False)
    _, context = p.ablation_report.verified(sim, True)
    if (
        params["split"] != "val"
        or context["feedback"] != "predicted"
        or context["batch"] != 96
        or context["gap_seconds"] != 2.0
        or context["catalogue"] != 128
        or context["horizon"] != 20
    ):
        raise ValueError("Simulation incompatible")
    _, _, nets = p.ablation_ranks.load_pairs()
    torch.set_num_threads(2)
    profiles = p.ablation_report.load_npz(sim / "profiles.npz")
    if digest(previous / "profiles.npz") != read(previous / "manifest.json")["checksums"]["profiles.npz"]:
        raise ValueError("Pilote différent")
    with np.load(previous / "profiles.npz", allow_pickle=False) as z:
        pick = select(profiles["users"], z["users"])
    users = profiles["users"][pick]
    dest.mkdir(exist_ok=False, parents=True)
    save(
        dest / "protocol.json",
        dict(
            post_hoc=True,
            mode="real",
            split="val",
            models=MODELS,
            seeds=p.SEEDS,
            score_scale=0.5,
            profiles=N,
            selection=SEED,
            excluded_pilot=384,
            scenario="warm",
            horizon=20,
            candidates=128,
            feedback="predicted",
            bootstrap=1000,
            source_ranks=digest(ranks / "manifest.json"),
            source_sim=digest(sim / "manifest.json"),
            prior=digest(previous / "manifest.json"),
            weights=params["checkpoints"],
            script=digest(Path(__file__)),
            implementation=digest(Path(p.__file__)),
            torch=str(torch.__version__),
        ),
    )
    np.savez_compressed(dest / "users.npz", users=users)
    data = ranking(dest, nets, users, ranks, old)
    simulation(dest, nets, sim, profiles, pick)
    report = summarize(dest, data)
    save(dest / "report.json", report)
    save(
        dest / "manifest.json",
        dict(
            seconds=time.perf_counter() - start,
            checksums={f.name: digest(f) for f in sorted(dest.iterdir()) if f.is_file()},
        ),
    )
    print("Profils", N, "événements", report["events"], flush=True)


if __name__ == "__main__":
    run(folder(ID, "tau_evaluations"))
