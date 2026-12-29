"""Compute Big validation ranks on exactly the original panels, without opening either test."""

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
from ai_engine.rec_lab.common import folder, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import candidates
from ai_engine.rec_lab.evaluation import validation as v
from scripts import big_rank_probe, import_ablations, import_colab

SEEDS = (42, 73, 101)
MODELS = ("E2", "E3", "E6", "E7", "E8")
CONTRASTS = (("E3", "E2"), ("E8", "E3"), ("E7", "E8"), ("E7", "E6"), ("E7", "E2"))


def same_weights(a, b):
    x, y = a.state_dict(), b.state_dict()
    return x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)


def load_pairs():
    source = folder("full-main", "exports")
    old = big_rank_probe.reference(source)
    entries = {}
    metas = []
    for seed in SEEDS:
        group = {}
        for model in MODELS:
            rid = f"colab-full-{model}-{seed}"
            net, m = engine(True, rid)
            origin = m["origin"]
            original = folder(rid) / "manifest.colab.json"
            expected = import_colab.RELEASE if model in ("E2", "E7") else import_ablations.RELEASE
            if (
                m["seed"] != seed
                or m["model"] != model
                or m["mode"] != "real"
                or origin["archive_sha256"] != expected
                or digest(original) != origin["original_manifest_sha256"]
                or any(
                    m[k] != old["protocol"][k]
                    for k in ("train_n", "val_n", "code_hash", "split_hash", "feature_hash")
                )
                or m["config_hash"] != old["protocol"]["config_hashes"]["E7"]
                or (model in ("E2", "E7") and old["checkpoints"][rid] != m["best_sha256"])
            ):
                raise ValueError("Provenance incompatible pour " + rid)
            group[model] = net
            metas.append(m)
        for net in group.values():
            if not same_weights(net.encoder, group["E2"].encoder) or not same_weights(
                net.judge, group["E2"].judge
            ):
                raise ValueError("Encodeur ou juge différent")
        if not same_weights(group["E7"].ahsa, group["E8"].ahsa):
            raise ValueError("Têtes E7 et E8 différentes")
        entries[seed] = group
    v.plan(metas)
    return old, metas, entries


def exposure(head, state: dict, ids: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """AHSA.forward up to pre, without the unused time summaries and feedback head."""
    cat = head.cat
    k = head.cfg["short"]
    past = state["hist"][:, -k:]
    tau = head.taus(z)
    nodes = cat.nodes[past].flatten(1)
    w = cat.weights[past]
    decay = torch.exp(-state["elapsed"][:, -k:, None, None] / tau.gather(1, nodes).view_as(w))
    counts = torch.zeros_like(tau).scatter_add(1, nodes, (decay * w).flatten(1))
    w = cat.weights[ids]
    return ((-torch.expm1(-counts)).gather(1, cat.nodes[ids].flatten(1)).view_as(w) * w).sum(-1)


def batch_ranks(
    group: dict, s: dict, ids: torch.Tensor, priority: torch.Tensor, verify: bool = False
) -> dict:
    enc = group["E2"].encoder
    z = enc.state(s)[0]
    e = enc.items(ids)
    pre = {k: exposure(group[k].ahsa, s, ids, z) for k in ("E6", "E7")}
    pre["E8"] = pre["E7"]
    empty = torch.zeros_like(pre["E7"])
    output = {}
    for model, net in group.items():
        x = pre.get(model, empty)
        q = net.critic(z, e, x)
        r = big_rank_probe.rank(q, priority)
        if verify:
            z0, e0, _, logits, _ = net.encoder(s, ids)
            actual = net.ahsa(s, ids, z0, e0, logits)[2] if model in pre else empty
            if not torch.equal(x, actual) or not torch.equal(q, net.critic(z0, e0, actual)):
                raise ValueError("Désaccord avec le calcul complet de Q")
        output[model] = r.numpy().astype(np.uint8)
    return output


@torch.inference_mode()
def run(dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    old, metas, nets = load_pairs()
    p = old["protocol"]
    val = v.validation_split(True, metas)
    cat = catalogue(True)
    torch.set_num_threads(p["torch_threads"])
    if val.name != "val" or val.users != old["users"] or len(val.files) != 32:
        raise ValueError("Validation Big complète requise")
    sample, panels = hashlib.sha256(), hashlib.sha256()
    rng, ties = v.panel_generators()
    files = {}
    dest.mkdir(exist_ok=False, parents=True)
    info = dict(
        mode="real",
        split="val",
        simulator="next_item",
        models=MODELS,
        seeds=SEEDS,
        parent=old["protocol_hash"],
        source=digest(folder("full-main", "exports") / "manifest.json"),
        script=digest(Path(__file__)),
        ranker=digest(Path(big_rank_probe.__file__)),
        checkpoints={m["run_id"]: m["best_sha256"] for m in metas},
        torch=str(torch.__version__),
        users=val.users,
        events=val.n,
        partitions=val.hashes,
    )
    save(dest / "protocol.json", info)
    total, checked = 0, 0
    for i, ds in enumerate(v.partitioned(val), 1):
        sample.update(ds.x.numpy().tobytes())
        parts = defaultdict(list)
        for j, idx in enumerate(torch.arange(ds.n).split(ds.cfg["batch"])):
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            state = ds.state(idx)
            ids = candidates(cat.available, state["action"], p["candidates"], rng)
            panels.update(ids.numpy().tobytes())
            priority = torch.rand(ids.shape, generator=ties)
            for seed, group in nets.items():
                ranks = batch_ranks(group, state, ids, priority, verify=j == 0)
                for model, r in ranks.items():
                    parts[f"{seed}-{model}"].append(r)
            if j == 0:
                checked += len(idx) * len(MODELS) * len(SEEDS)
            shared = (cat.roots[state["action"]][:, None] * cat.roots[state["hist"][:, -20:]]).sum(-1) > 0
            parts["recent"].append((shared & (state["elapsed"][:, -20:] <= 60)).any(1).numpy())
            parts["new"].append((cat.pop[state["action"]] == 0).numpy())
        file = dest / f"part-{i:02d}.npz"
        np.savez_compressed(
            file,
            user=ds.x[:, 0].long().numpy(),
            index=ds.x[:, 2].long().numpy(),
            item=ds.x[:, 1].long().numpy() - 1,
            **{k: np.concatenate(vs) for k, vs in parts.items()},
        )
        files[file.name] = digest(file)
        total += ds.n
        print(i, "/ 32", total, round(time.perf_counter() - started, 1), "s", flush=True)
    if (
        total != val.n
        or sample.hexdigest() != p["sample_sha256"]
        or panels.hexdigest() != p["panel_sha256"]
    ):
        raise ValueError("Candidats ou événements incompatibles avec full-main")
    save(
        dest / "manifest.json",
        dict(
            events=total,
            seconds=time.perf_counter() - started,
            checked=checked,
            sample_sha256=sample.hexdigest(),
            panel_sha256=panels.hexdigest(),
            checksums={"protocol.json": digest(dest / "protocol.json"), **files},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(folder(parser.parse_args().output, "ablation_ranks"))
