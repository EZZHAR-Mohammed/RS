"""Reproduce the Big validation panels and rank E7 with only its direct exposure term removed."""

import argparse
import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue, engine
from ai_engine.rec_lab.common import fingerprint, folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import candidates
from ai_engine.rec_lab.evaluation import metrics, validation
from scripts import context_rollout_probe

SEEDS = (42, 73, 101)


def reference(source: Path) -> dict:
    m = read(source / "manifest.json")
    p = m["protocol"]
    if (
        (m["mode"], m["split"], m["simulator"], m["reference"]) != ("real", "val", "next_item", "E2")
        or (p["mode"], p["split"], p["simulator"]) != ("real", "val", "next_item")
        or fingerprint(p) != m["protocol_hash"]
        or p["evaluator"] != digest(Path(validation.__file__))
        or p["metrics"] != digest(Path(metrics.__file__))
        or tuple(p["seeds"]) != SEEDS
        or set(p["models"]) != {"E2", "E7", "Greedy", "Popularity"}
        or (p["candidates"], p["bootstrap"], p["torch_threads"]) != (128, 1000, 2)
        or (p["panel_seed"], p["tie_seed"]) != (validation.PANEL_SEED, validation.PANEL_SEED + 1)
        or (p["train_n"], p["val_n"], m["users"]) != (9_248_492, 1_156_061, 6884)
    ):
        raise ValueError("Protocole Big incompatible")
    return m


def rank(scores: torch.Tensor, priority: torch.Tensor) -> torch.Tensor:
    """Logged item in column zero, with independent common priorities for exact ties."""
    if scores.shape != priority.shape or not scores.isfinite().all():
        raise ValueError("Scores de validation invalides")
    higher = scores > scores[:, :1]
    wins_tie = (scores == scores[:, :1]) & (priority > priority[:, :1])
    return (higher | wins_tie).sum(1) + 1


def score_pair(state: dict, ids: torch.Tensor, priority: torch.Tensor, baseline, probe) -> tuple:
    # Both frozen encoders have been checked for equality. The watch head does not enter Q.
    z = probe.encoder.state(state)[0]
    e = probe.encoder.items(ids)
    zeros = z.new_zeros((*ids.shape, 3))
    base = rank(baseline.critic(z, e, zeros), priority)
    alternative = rank(probe.critic(z, e, zeros), priority)
    return base, alternative


def models(m: dict) -> tuple:
    p = m["protocol"]
    entries = {rid: engine(True, rid) for rid in m["checkpoints"]}
    manifests = [meta for net, meta in entries.values()]
    groups = validation.plan(manifests)
    if tuple(groups) != SEEDS or len(entries) != 6:
        raise ValueError("Paires E2/E7 manquantes")
    pairs = {}
    for seed, group in groups.items():
        for label in ("E2", "E7"):
            rid = group[label]
            net, meta = entries[rid]
            if (
                rid != f"colab-full-{label}-{seed}"
                or net.training
                or m["checkpoints"][rid] != meta["best_sha256"]
                or p["config_hashes"][label] != meta["config_hash"]
                or any(
                    p[k] != meta[k]
                    for k in ("train_n", "val_n", "feature_hash", "split_hash", "code_hash")
                )
            ):
                raise ValueError("Poids ou configuration incompatibles")
        baseline = validation.shared_encoder(True, group)
        if baseline is None:
            raise ValueError("Encodeurs différents")
        pairs[seed] = baseline, context_rollout_probe.NoDirectExposure(entries[group["E7"]][0])
    return pairs, validation.validation_split(True, manifests)


@torch.inference_mode()
def run(source: Path, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    m = reference(source)
    p = m["protocol"]
    cat = catalogue(True)
    pairs, val = models(m)
    torch.set_num_threads(p["torch_threads"])
    rng, ties = validation.panel_generators()
    panels, sample = hashlib.sha256(), hashlib.sha256()
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(
        mode="real",
        split="val",
        simulator="next_item",
        post_hoc=True,
        diagnostic="E7_no_direct_Q_exposure",
        source=source.name,
        source_hash=digest(source / "manifest.json"),
        protocol_hash=m["protocol_hash"],
        script=digest(Path(__file__)),
        scorer=digest(Path(context_rollout_probe.__file__)),
        checkpoints=m["checkpoints"],
        seeds=SEEDS,
        users=m["users"],
        events=val.n,
        batch=val.cfg["batch"],
        partitions=val.hashes,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        device="cpu",
    )
    save(dest / "protocol.json", info)
    count, users = 0, set()
    files = {}
    for i, ds in enumerate(validation.partitioned(val), 1):
        sample.update(ds.x.numpy().tobytes())
        shard_users = set(ds.x[:, 0].long().unique().tolist())
        if shard_users & users:
            raise ValueError("Historique fragmenté")
        users.update(shard_users)
        log = defaultdict(list)
        for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            s = ds.state(idx)
            action = s["action"]
            ids = candidates(cat.available, action, p["candidates"], rng)
            panels.update(ids.numpy().tobytes())
            priority = torch.rand(ids.shape, generator=ties)
            for seed, (base, probe) in pairs.items():
                e2, alt = score_pair(s, ids, priority, base, probe)
                log[f"E2_{seed}"].append(e2.numpy().astype(np.uint8))
                log[f"probe_{seed}"].append(alt.numpy().astype(np.uint8))
            # Descriptive strata only, after ranking. Same 20-event root window as AHSA.
            overlap = (cat.roots[action][:, None, :] * cat.roots[s["hist"][:, -20:]]).sum(-1) > 0
            log["recent"].append((overlap & (s["elapsed"][:, -20:] <= 60)).any(1).numpy())
            log["new_item"].append((cat.pop[action] == 0).numpy())
        trace = {k: np.concatenate(v) for k, v in log.items()}
        trace.update(
            user=ds.x[:, 0].long().numpy(),
            index=ds.x[:, 2].long().numpy(),
            item=ds.x[:, 1].long().numpy() - 1,
        )
        file = dest / f"part-{i:02d}.npz"
        np.savez_compressed(file, **trace)
        files[file.name] = digest(file)
        count += ds.n
        print(i, "/", len(val.files), count, round(time.perf_counter() - started, 1), "s", flush=True)
    if (count, len(users), panels.hexdigest(), sample.hexdigest()) != (
        p["val_n"],
        m["users"],
        p["panel_sha256"],
        p["sample_sha256"],
    ):
        raise ValueError("Événements, profils ou candidats différents de la validation de référence")
    save(
        dest / "manifest.json",
        dict(
            seconds=time.perf_counter() - started,
            events=count,
            users=len(users),
            panel_sha256=panels.hexdigest(),
            sample_sha256=sample.hexdigest(),
            checksums={"protocol.json": digest(dest / "protocol.json"), **files},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    run(folder(args.source, "exports"), folder(args.output, "ranking_probes"))
