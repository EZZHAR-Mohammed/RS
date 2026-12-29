"""Recheck the paired tau pilot, using existing outputs only. No training and no test reads."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.contextual import initial
from scripts import evaluate_tau_pilot as study
from scripts.ablation_report import load_npz
from scripts.review_ablations import check_interval


def check_logs(fit: Path, nets: dict) -> None:
    for seed, group in nets.items():
        signatures = []
        for arm in ("A", "B"):
            d = fit / f"{arm}-{seed}"
            signature = [read(d / "manifest.json")["initial"]]
            for stage, key in (("ahsa", "ahsa"), ("cql", "critic")):
                data = read(d / f"{stage}.json")
                rows = data["epochs"]
                best = int(np.argmin([r["val"]["value"] for r in rows])) + 1
                last = torch.load(d / f"{stage}_last.pt", map_location="cpu", weights_only=True)
                groups = last["optimizer"]["param_groups"]
                expected = [0.0, 0.01] if arm == "B" and stage == "ahsa" else [0.01]
                if (
                    len(rows) != 2
                    or best != data["best_epoch"]
                    or best != last["best_epoch"]
                    or [g["weight_decay"] for g in groups] != expected
                    or any(int(v["step"]) != 106 for v in last["optimizer"]["state"].values())
                    or (len(groups) > 1 and len(groups[0]["params"]) != 1)
                ):
                    raise ValueError("Budget ou optimiseur différent")
                sig = [r[k]["sampling"] for r in rows for k in ("train", "val")]
                signature.extend(sig)
                weights = torch.load(d / f"{stage}_best_{best}.pt", map_location="cpu", weights_only=True)
                for name, v in group[arm][key].state_dict().items():
                    torch.testing.assert_close(weights[name], v, rtol=0, atol=0)
            signatures.append(signature)
        if signatures[0] != signatures[1]:
            raise ValueError("Comparaison non appariée")


def verify_scores(path: Path, stats: dict, scores: dict) -> None:
    ranks = load_npz(path / "ranks.npz")
    users = scores["users"]
    if len(ranks["user"]) != stats["events"] or len(users) != 384:
        raise ValueError("Effectifs différents")
    unique, inv, n = np.unique(ranks["user"], return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(unique, users)
    for i, seed in enumerate(study.SEEDS):
        for label in study.POLICIES:
            r = ranks[f"{seed}-{label}"].astype(float)
            if not np.all((r >= 1) & (r <= 128)):
                raise ValueError("Rangs non conformes")
            for name, x in (("NDCG@10", (r <= 10) / np.log2(1 + r)), ("HR@10", r <= 10)):
                np.testing.assert_allclose(
                    np.bincount(inv, weights=x.astype(float)) / n,
                    scores[f"{label}-{name}"][i],
                    atol=1e-12,
                    rtol=0,
                )
        for label in study.RECOVERY:
            err = ranks[f"{seed}-{label}-error"]
            np.testing.assert_allclose(
                np.bincount(inv, weights=abs(err)) / n, scores[label + "-mae"][i], atol=1e-12, rtol=0
            )
    count = 0
    for section in ("ranking", "simulation", "prediction"):
        for metric, parts in stats[section].items():
            for label, row in parts.items():
                if not row["n"]:
                    if row["value"] is not None:
                        raise ValueError("Mesure sans support")
                    continue
                labels = label.split("_minus_")
                x = scores[labels[0] + "-" + metric]
                if len(labels) == 2:
                    x = x - scores[labels[1] + "-" + metric]
                check_interval(x, row)
                count += 1
    print("Profils", len(users), "événements", len(inv), "intervalles", count, flush=True)


@torch.inference_mode()
def verify_rollouts(path: Path, ctx: Path, nets: dict, scores: dict) -> None:
    warm = load_npz(ctx / "profiles.npz")
    pick = study.select(warm["users"])
    np.testing.assert_array_equal(scores["users"], warm["users"][pick])
    # Independent full AHSA forward, stable sorting, and history updated from the saved response.
    sample = np.sort(np.random.default_rng(120).choice(384, 12, replace=False))
    start = initial({k: warm[k][pick[sample]] for k in ("hist", "feedback", "elapsed")}, "warm")
    checked = 0
    for seed, group in nets.items():
        trace = load_npz(ctx / f"{seed}-warm-E7.npz")
        panels = torch.from_numpy(trace["panels"][pick[sample]] + 1)
        for label in study.POLICIES[2:]:
            data = load_npz(path / f"{seed}-{label}.npz")
            net = group[label.removesuffix("_half")]
            hist, fb, dt = (start[k] for k in ("hist", "feedback", "elapsed"))
            used = (panels[:, :, None] == hist[:, None, -20:]).any(-1)
            for t in range(20):
                state = dict(
                    hist=hist, feedback=fb, elapsed=dt.float(), step=torch.full((len(sample),), float(t))
                )
                z, e, _, logits, _ = net.encoder(state, panels)
                x = net.ahsa(state, panels, z, e, logits)[2]
                q = net.critic(z, e, x / 2 if label.endswith("_half") else x)
                idx = torch.argsort(q.masked_fill(used, -torch.inf), descending=True, stable=True)[:, :1]
                video = panels.gather(1, idx)
                np.testing.assert_array_equal(video[:, 0].numpy() - 1, data["video_id"][sample, t])
                used |= panels == video
                judge = group["E2"].judge(state, video)
                np.testing.assert_allclose(
                    judge[:, 0].numpy(), data["normalized"][sample, t], atol=1e-5, rtol=0
                )
                f = group["E7"].ahsa(state, panels, z, e, logits)[1].gather(1, idx)
                np.testing.assert_allclose(f[:, 0].numpy(), data["ahsa_f"][sample, t], atol=1e-5, rtol=0)
                hist = torch.cat((hist[:, 1:], video), 1)
                fb = torch.cat((fb[:, 1:], torch.tensor(data["normalized"][sample, t, None])), 1)
                gap = torch.tensor(data["elapsed_seconds"][sample, t, None])
                dt = torch.cat((dt[:, 1:] + gap, gap), 1) * (hist > 0)
                checked += len(sample)
    print(checked, "décisions, prédictions et pénalités vérifiées")


def review(path: Path) -> None:
    manifest = read(path / "manifest.json")
    for key, h in manifest["checksums"].items():
        if Path(key).name != key or digest(path / key) != h:
            raise ValueError("Sortie modifiée")
    p = read(path / "protocol.json")
    fit = folder(p["train_id"], "tau_pilots")
    ctx = folder("colab-v1", "contextual")
    if (
        p["split"] != "val"
        or p["code"] != digest(Path(study.__file__))
        or p["train"] != digest(fit / "manifest.json")
        or p["context"] != digest(ctx / "manifest.json")
    ):
        raise ValueError("Protocole différent")
    nets = study.load_runs(fit)
    study.check_inputs(ctx)
    check_logs(fit, nets)
    stats = read(path / "aggregate.json")
    scores = load_npz(path / "profiles.npz")
    verify_scores(path, stats, scores)
    verify_rollouts(path, ctx, nets, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    review(folder(parser.parse_args().output, "tau_evaluations"))
