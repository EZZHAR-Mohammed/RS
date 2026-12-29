"""Paired, exploratory validation of the small tau pilot and separate score-only interventions."""

import argparse
import copy
import hashlib
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import fingerprint, folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import candidates
from ai_engine.rec_lab.evaluation import validation as val
from ai_engine.rec_lab.evaluation.context_summary import check_trace, paired, session_metrics
from ai_engine.rec_lab.evaluation.contextual import FIELDS, initial, rollout
from scripts import ablation_ranks, ablation_report, big_rank_probe, tau_pilot
from scripts.ablation_ranks import SEEDS
from scripts.context_rollout_probe import check_inputs
from scripts.exposure_lags import lagged
from scripts.exposure_tau import active_nodes
from scripts.summarize_rank_probe import profile_measures

POLICIES = ("E2", "E7", "E7_half", "A", "A_half", "B", "B_half")
CONTRASTS = (
    ("B", "A"),
    ("B_half", "B"),
    ("A_half", "A"),
    ("B_half", "A_half"),
    ("E7_half", "E7"),
    ("E7_half", "E2"),
    ("E7", "E2"),
)
RECOVERY = ("E7", "reset_base", "A", "B")
SIM = ("repeat_level_1", "lag_2", "recent_root", "ILD", "watch_normalized", "ahsa_f")


class Policy:
    """Scale exposure only for Q, using the original E7 as the common F diagnostic."""

    def __init__(self, net, ref, half: bool):
        self.net, self.ref, self.half = net, ref, half
        self.encoder = net.encoder

    def ahsa(self, s, ids, z, e, h):
        f = self.ref.ahsa(s, ids, z, e, h)[1]
        x = ablation_ranks.exposure(self.net.ahsa, s, ids, z)
        return None, f, x

    def critic(self, z, e, pre):
        return self.net.critic(z, e, pre * 0.5 if self.half else pre)


def load_runs(source: Path):
    p, nets = tau_pilot.pilot_sources()
    manifest = read(source / "manifest.json")
    if manifest["protocol"] != fingerprint(p) or fingerprint(
        read(source / "protocol.json")
    ) != fingerprint(p):
        raise ValueError("Provenance du pilote invalide")
    cat = catalogue(True)
    for seed, group in nets.items():
        for arm in tau_pilot.ARMS:
            d = source / f"{arm}-{seed}"
            if digest(d / "manifest.json") != manifest["runs"][d.name]:
                raise ValueError("Essai incompatible")
            m = read(d / "manifest.json")
            if m["arm"] != arm or m["seed"] != seed or m["protocol"] != fingerprint(p):
                raise ValueError("Essai mal identifié")
            for f, h in m["checksums"].items():
                if Path(f).name != f or digest(d / f) != h:
                    raise ValueError("Sortie altérée")
            net = tau_pilot.fresh(cat, group["E7"], seed, p["config"])
            if tau_pilot.module_hash(net) != m["initial"]:
                raise ValueError("Initialisation différente")
            net.load_state_dict(
                torch.load(d / "checkpoint_best.pt", map_location="cpu", weights_only=True)
            )
            if not all(ablation_ranks.same_weights(net[k], group["E7"][k]) for k in p["reused"]):
                raise ValueError("Encodeur ou juge incompatible")
            group[arm] = net
        head = copy.deepcopy(group["E7"].ahsa, {id(cat): cat})
        with torch.no_grad():
            head.global_log.fill_(math.log(180.0))
        group["reset_base"] = head
    return nets


def summarize(data: dict, keys: tuple, models: tuple, pairs: tuple):
    result = {}
    for k in keys:
        rows = {a: data[f"{a}-{k}"] for a in models}
        for a, b in pairs:
            rows[f"{a}_minus_{b}"] = rows[a] - rows[b]
        result[k] = {s: paired(x, 1000) for s, x in rows.items()}
    return result


def select(users: np.ndarray) -> np.ndarray:
    if len(users) != 6884 or not (np.diff(users) > 0).all():
        raise ValueError("Profils incompatibles")
    return np.sort(np.random.default_rng(2026).choice(len(users), 384, replace=False))


def validation_batch(group, s, ids, ties, mask, values):
    ref = group["E7"]
    z, e, _, logits, _ = ref.encoder(s, ids)
    ranks = {}
    for label in RECOVERY:
        head = group[label] if label == "reset_base" else group[label].ahsa
        tau = head.taus(z)
        values[label].append(tau[mask].numpy())
        pred = head(s, ids[:, :1], z, e[:, :1], logits[:, :1])[0][:, 0]
        ranks[label + "-error"] = (pred - s["y"]).numpy()
        if label == "reset_base":
            continue
        pre = ablation_ranks.exposure(head, s, ids, z)
        for half in (False, True):
            scores = Policy(group[label], ref, half).critic(z, e, pre)
            key = label + ("_half" if half else "")
            ranks[key] = big_rank_probe.rank(scores, ties).numpy().astype(np.uint8)
        if label == "E7":
            q = group["E2"].critic(z, e, torch.zeros_like(pre))
            ranks["E2"] = big_rank_probe.rank(q, ties).numpy().astype(np.uint8)
    return ranks


def ranking(nets, users, dest):
    ref = folder("full-ablations-v1", "ablation_ranks")
    original, protocol = ablation_report.verified(ref, False)
    manifests = [read(folder(f"colab-full-E7-{s}") / "manifest.json") for s in SEEDS]
    dsval = val.validation_split(True, manifests)
    cat = catalogue(True)
    rng, ties = val.panel_generators()
    samples, panels = hashlib.sha256(), hashlib.sha256()
    series = defaultdict(list)
    values = {seed: defaultdict(list) for seed in SEEDS}
    traces = defaultdict(list)
    started = time.perf_counter()
    for i, ds in enumerate(val.partitioned(dsval), 1):
        if (dest / "cancel.flag").exists():
            raise SystemExit(2)
        samples.update(ds.x.numpy().tobytes())
        data = ablation_report.load_npz(ref / f"part-{i:02d}.npz")
        keep = torch.from_numpy(np.isin(ds.x[:, 0].long().numpy(), users))
        kept = torch.where(keep)[0]
        all_ids, priorities = [], []
        for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
            ids = candidates(cat.available, ds.x[idx, 1].long(), 128, rng)
            panels.update(ids.numpy().tobytes())
            t = torch.rand(ids.shape, generator=ties)
            if keep[idx].any():
                all_ids.append(ids[keep[idx]])
                priorities.append(t[keep[idx]])
        if not len(kept):
            continue
        small, priority = torch.cat(all_ids), torch.cat(priorities)
        for batch in torch.arange(len(kept)).split(ds.cfg["batch"]):
            idx = kept[batch]
            s = ds.state(idx)
            mask = active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names))
            nodes = cat.nodes[s["action"]].flatten(1)
            support = cat.support[nodes].masked_fill(nodes == 0, torch.inf).amin(1)
            traces["user"].append(ds.x[idx, 0].long().numpy())
            traces["index"].append(ds.x[idx, 2].long().numpy())
            traces["rare"].append((support <= 100).numpy())
            traces["recent"].append(data["recent"][idx.numpy()])
            for seed, group in nets.items():
                results = validation_batch(group, s, small[batch], priority[batch], mask, values[seed])
                for label, v in results.items():
                    key = f"{seed}-{label}"
                    if label in ("E7", "E2"):
                        np.testing.assert_array_equal(v, data[key][idx.numpy()])
                    traces[key].append(v)
        if i % 8 == 0:
            print("val", i, round(time.perf_counter() - started, 1), flush=True)
    if (
        samples.hexdigest() != original["sample_sha256"]
        or panels.hexdigest() != original["panel_sha256"]
        or protocol["split"] != "val"
    ):
        raise ValueError("Candidats ou validation différents")
    result = {k: np.concatenate(v) for k, v in traces.items()}
    np.savez_compressed(dest / "ranks.npz", **result)
    uid = result["user"]
    unique, inv = np.unique(uid, return_inverse=True)
    np.testing.assert_array_equal(unique, users)
    for seed in SEEDS:
        for model in POLICIES:
            rank = result[f"{seed}-{model}"]
            for k, v in profile_measures(uid, rank, np.ones(len(uid), bool), (10,)).items():
                series[f"{model}-{k}"].append(v)
        for model in RECOVERY:
            error = result[f"{seed}-{model}-error"].astype(float)
            for k, x in (
                ("mae", abs(error)),
                ("bias", error),
                ("rare_mae", abs(error)),
                ("recent_mae", abs(error)),
            ):
                valid = (
                    result["rare"]
                    if k == "rare_mae"
                    else result["recent"]
                    if k == "recent_mae"
                    else np.ones(len(x), bool)
                )
                n = np.bincount(inv, weights=valid)
                series[f"{model}-{k}"].append(
                    np.bincount(inv, weights=x * valid) / np.where(n, n, np.nan)
                )
    stats = {
        str(seed): {k: tau_pilot.tau_summary(np.concatenate(v)) for k, v in row.items()}
        for seed, row in values.items()
    }
    return dict(
        events=len(uid),
        rare=int(result["rare"].sum()),
        recent=int(result["recent"].sum()),
        tau=stats,
        sample=samples.hexdigest(),
        panels=panels.hexdigest(),
    ), series


def simulations(nets, source, profiles, pick, dest, series):
    cat = catalogue(True)
    duration = np.array([(item["duration_ms"] or 0) / 1000 for item in cat.items])
    start = initial({k: profiles[k][pick] for k in ("hist", "feedback", "elapsed")}, "warm")
    for seed, group in nets.items():
        trace = ablation_report.load_npz(source / f"{seed}-warm-E7.npz")
        panels = trace["panels"][pick]
        for name in POLICIES:
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            if name in ("E2", "E7"):
                ref = ablation_report.load_npz(source / f"{seed}-warm-{name}.npz")
                np.testing.assert_array_equal(ref["panels"][pick], panels)
                log = {k: ref[k][pick] for k in FIELDS}
            else:
                policy = Policy(group[name.removesuffix("_half")], group["E7"], name.endswith("_half"))
                chunks = []
                for i in range(0, len(pick), 96):
                    idx = slice(i, i + 96)
                    chunks.append(
                        rollout(
                            cat,
                            group["E2"],
                            policy,
                            "E7",
                            torch.tensor(panels[idx] + 1),
                            {k: x[idx] for k, x in start.items()},
                            20,
                            2.0,
                        )
                    )
                log = {k: np.concatenate([x[k] for x in chunks]) for k in FIELDS}
                np.savez_compressed(dest / f"{seed}-{name}.npz", **log)
            check_trace(log, panels, start["hist"].numpy(), duration, 2.0)
            stats = session_metrics(cat.nodes.numpy(), cat.roots.numpy(), log)
            stats["lag_2"] = lagged(cat.roots.numpy(), log["video_id"], 2)
            for k in SIM:
                series[f"{name}-{k}"].append(stats[k])
        print("warm", seed, flush=True)


@torch.inference_mode()
def run(fit: Path, dest: Path):
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    nets = load_runs(fit)
    source = folder("colab-v1", "contextual")
    base = check_inputs(source)
    if base["gap_seconds"] != 2 or base["batch"] != 96:
        raise ValueError("Simulation non compatible")
    profiles = ablation_report.load_npz(source / "profiles.npz")
    pick = select(profiles["users"])
    users = profiles["users"][pick]
    torch.set_num_threads(2)
    dest.mkdir(exist_ok=False, parents=True)
    save(
        dest / "protocol.json",
        dict(
            mode="real",
            scope="tau_pilot",
            split="val",
            feedback="predicted",
            seeds=SEEDS,
            users=len(users),
            draw_seed=2026,
            bootstrap=1000,
            policies=POLICIES,
            scores=[1, 0.5],
            contrasts=CONTRASTS,
            reset_base=180,
            train_id=fit.name,
            train=digest(fit / "manifest.json"),
            context=digest(source / "manifest.json"),
            ranking=digest(folder("full-ablations-v1", "ablation_ranks") / "manifest.json"),
            code=digest(Path(__file__)),
            torch=str(torch.__version__),
            numpy=np.__version__,
        ),
    )
    info, series = ranking(nets, users, dest)
    simulations(nets, source, profiles, pick, dest, series)
    arrays = {k: np.stack(v) for k, v in series.items()}
    if any(x.shape != (3, 384) for x in arrays.values()):
        raise ValueError("Séries non alignées")
    np.savez_compressed(dest / "profiles.npz", users=users, **arrays)
    save(
        dest / "aggregate.json",
        dict(
            **info,
            ranking=summarize(arrays, ("NDCG@10", "HR@10"), POLICIES, CONTRASTS),
            prediction=summarize(
                arrays,
                ("mae", "bias", "rare_mae", "recent_mae"),
                RECOVERY,
                (("B", "A"), ("reset_base", "E7")),
            ),
            simulation=summarize(arrays, SIM, POLICIES, CONTRASTS),
        ),
    )
    save(
        dest / "manifest.json",
        dict(
            seconds=time.perf_counter() - started,
            checksums={f.name: digest(f) for f in sorted(dest.iterdir()) if f.is_file()},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit")
    cli.add_argument("output")
    args = cli.parse_args()
    run(folder(args.fit, "tau_pilots"), folder(args.output, "tau_evaluations"))
