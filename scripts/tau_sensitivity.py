"""Post hoc, frozen-weight tests of the shared recovery offset on Big. Never loads test data."""

import argparse
import hashlib
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import fingerprint, folder, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import Transitions
from ai_engine.rec_lab.evaluation.validation import partitioned, validation_split
from scripts import review_colab_tau as review

ID = "tau-sensitivity-42-v1"
SAMPLE_PER_SHARD = 3072
SEED = 2026
FIXED = (15, 30, 60, 180)
BINS = 2048
EPS = 0.05
ARMS = (
    "v1",
    "half",
    "quarter",
    "soft",
    "no_bias",
    "no_budget",
    "center",
    "no_user",
    "category",
    "mean_profile",
    *(f"fixed_{n}" for n in FIXED),
)
GROUPS = ("all", "recent", "later", "unmatched", "rare")
PARTS = ("bias", "position", "short", "long", "user")
LOW, HIGH = math.log(15), math.log(3600)


def load():
    audit = folder(review.tau.RUN, "tau_audits")
    source = audit / "source"
    sig = review.signature()
    archive = review.unpack(review.ARCHIVE)
    if any((source / k).read_bytes() != v for k, v in archive.items()):
        raise ValueError("Sorties différentes de l’archive de référence")
    net, head, _ = review.load_heads(source, sig)
    tr = review.tau.Split(root(True), "train", sig["config"])
    val = validation_split(True, [sig])
    for ds in (tr, val):
        if (
            ds.hashes != sig["partitions"][ds.name]
            or len(ds.files) != 32
            or ds.n != sig[ds.name + "_n"]
            or ds.users != sig[ds.name + "_users"]
        ):
            raise ValueError("Partitions incompatibles")
    return sig, net, head, tr, val


def encode(encoder, head, s):
    # Observe the exact GRU/pooling inputs before the frozen gate mixes them.
    captured = []
    handle = encoder.fuse.register_forward_hook(lambda m, x, y: captured.append((x[0], y.sigmoid())))
    try:
        ids = s["action"][:, None]
        z, e, _, logits, _ = encoder(s, ids)
    finally:
        handle.remove()
    ((x, g),) = captured
    d = z.shape[1]
    user = head.user
    bias = user(encoder.budget.bias).expand(len(z), 1)
    position = user(encoder.budget.weight.T) * x[:, -1:]
    short = user(g * x[:, :d])
    long = user((1 - g) * x[:, d : 2 * d])
    parts = torch.cat([bias, position, short, long, user(z)], 1)
    warm = (s["hist"][:, -20:] != 0).any(1)
    if not torch.allclose(parts[warm, :4].sum(1), parts[warm, 4], atol=5e-6, rtol=1e-5):
        raise ValueError("Décomposition du décalage incorrecte")
    return (s, ids, z, e, logits), parts


def variants(head, z, parts, i, j, anchor):
    """Log times for each active state/node. Only alter the temporal channel."""
    a = head.global_log
    effects = head.delta.weight[:, 0][head.cat.parents].sum(-1)
    category = a + effects[j]
    cross = (head.profile(z) @ head.node.weight.T)[i, j]
    u = parts[i, 4]
    raw = a + u + effects[j] + cross
    no_user = category + cross
    if anchor is None:
        return torch.stack([raw, no_user, no_user - EPS, no_user + EPS], 1)
    m = math.log(2)
    logs = [
        raw,
        no_user + 0.5 * u,
        no_user + 0.25 * u,
        no_user + m * torch.tanh(u / m),
        no_user + (u - parts[i, 0]),
        no_user + (u - parts[i, 0] - parts[i, 1]),
        no_user + (u - head.user(anchor).item()),
        no_user,
        category,
        category + (head.profile(anchor) @ head.node.weight.T)[j],
    ]
    return torch.stack(logs + [torch.full_like(raw, math.log(t)) for t in FIXED], 1)


def evaluate(head, args, parts, anchor):
    """Sparse equivalent of AHSA for the observed item, checked against forward every batch."""
    s, ids, z, e, logits = args
    cat = head.cat
    past = s["hist"][:, -20:]
    active = review.active_nodes(cat.nodes, past, len(cat.names))
    i, j = active.nonzero(as_tuple=True)
    logs = variants(head, z, parts, i, j, anchor)
    times = logs.clamp(LOW, HIGH).exp().clamp(15, 3600)
    if anchor is not None:
        times[:, -len(FIXED) :] = times.new_tensor(FIXED)
    regular = head(*args)
    if not torch.allclose(times[:, 0], head.taus(z)[i, j], rtol=1e-6, atol=0):
        raise ValueError("Temps différents de v1")
    # Each matching candidate node receives its own sum over matching past occurrences.
    n, k = len(z), times.size(1)
    lookup = torch.full(active.shape, -1, dtype=torch.long)
    lookup[i, j] = torch.arange(len(i))
    candidate = cat.nodes[s["action"]]
    rows = lookup.gather(1, candidate.flatten(1)).view_as(candidate)
    b, level, col = (rows >= 0).nonzero(as_tuple=True)
    pos = rows[b, level, col]
    match = cat.nodes[past[b], level[:, None]] == j[pos, None, None]
    w = (cat.weights[past[b], level[:, None]] * match).sum(-1)
    elapsed = s["elapsed"][b, -20:]
    decay = torch.exp(-elapsed[:, :, None] / times[pos, None, :])
    counts = (decay * w[:, :, None]).sum(1)
    term = -torch.expm1(-counts) * cat.weights[s["action"][b], level, col, None]
    pre = z.new_zeros((n * 3, k)).index_add_(0, b * 3 + level, term).view(n, 3, k)
    predictions = (logits - (pre * regular[4][:, 0, :, None]).sum(1)).sigmoid()
    if not torch.isfinite(predictions).all() or not torch.allclose(
        predictions[:, 0], regular[0][:, 0], atol=2e-7, rtol=0
    ):
        raise ValueError("Prédiction différente de la tête intacte")
    delay = z.new_full((n,), torch.inf)
    delay.scatter_reduce_(0, b, elapsed.masked_fill(w == 0, torch.inf).amin(1), "amin")
    rare = cat.support[candidate].masked_fill(candidate == 0, torch.inf).flatten(1).amin(1) <= 100
    groups = torch.stack(
        [torch.ones_like(rare), delay <= 60, (delay > 60) & delay.isfinite(), ~delay.isfinite(), rare], 1
    )
    if (predictions[~delay.isfinite()] != predictions[~delay.isfinite(), :1]).any():
        raise ValueError("Effet sans catégorie commune")
    # The clamp derivative vanishes outside its bounds. This is an upper bound on
    # the number of actions whose prediction can give a nonzero local gradient.
    reachable = torch.zeros((n, k), dtype=torch.bool)
    reachable.index_put_((b,), (logs[pos] >= LOW) & (logs[pos] <= HIGH), accumulate=True)
    return predictions - s["y"][:, None], groups, i, times, reachable


def sample_train(net, head, train, dest):
    total = torch.zeros(head.cfg["d"], dtype=torch.float64)
    seen = active_n = 0
    checksum = hashlib.sha256()
    stats = Counter()
    for p, path in enumerate(train.files):
        ds = Transitions(train.out, "train", train.cfg, 0, path)
        idx = (
            torch.randperm(ds.n, generator=torch.Generator().manual_seed(SEED + p))[:SAMPLE_PER_SHARD]
            .sort()
            .values
        )
        checksum.update(ds.x[idx].numpy().tobytes())
        for batch in idx.split(ds.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            args, parts = encode(net.encoder, head, ds.state(batch))
            errors, g, i, _, reachable = evaluate(head, args, parts, None)
            warm = i.unique()
            total += args[2][warm].double().sum(0)
            active_n += len(warm)
            seen += len(batch)
            loss = errors.double().square()
            for label, subset in (("all", g[:, 0]), ("recent", g[:, 1]), ("later", g[:, 2])):
                stats[label + "_n"] += int(subset.sum())
                stats[label + "_v1_reachable"] += int(reachable[subset, 0].sum())
                stats[label + "_neutral_reachable"] += int(reachable[subset, 1].sum())
                for a, name in enumerate(("v1", "no_user", "minus", "plus")):
                    stats[label + "_" + name + "_sse"] += float(loss[subset, a].sum())
        del ds
        if (p + 1) % 8 == 0:
            print("Train diagnostic", p + 1, "/32", flush=True)
    if seen != len(train.files) * SAMPLE_PER_SHARD or not active_n:
        raise ValueError("Échantillon incomplet")
    anchor = (total / active_n).float()
    return anchor, dict(
        stats=stats,
        active_states=active_n,
        events=seen,
        sample_sha256=checksum.hexdigest(),
        mean_offset=float(head.user(anchor)),
        epsilon=EPS,
    )


def shard(net, head, ds, anchor, dest):
    users, inverse = np.unique(ds.x[:, 0].numpy(), return_inverse=True)
    size = len(ARMS)
    totals = np.zeros((len(users), len(GROUPS), 1 + 2 * size + 2))
    bounds = np.zeros((size, 3), dtype=np.int64)
    hist = np.zeros((size, BINS), dtype=np.int64)
    moments = np.zeros((len(users), len(PARTS) * 2 + 1))
    active = np.zeros_like(moments)
    for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
        if (dest / "cancel.flag").exists():
            raise SystemExit(2)
        args, parts = encode(net.encoder, head, ds.state(idx))
        err, groups, i, times, reachable = evaluate(head, args, parts, anchor)
        ref = net.ahsa(*args)[0][:, 0] - args[0]["y"]
        errors = torch.cat([err, ref[:, None]], 1).double()
        values = torch.cat([torch.ones_like(errors[:, :1]), errors.abs(), errors.square()], 1).numpy()
        who = inverse[idx.numpy()]
        np.add.at(totals, who, groups.numpy()[:, :, None] * values[:, None, :])
        freq = torch.bincount(i, minlength=len(idx))
        data = torch.cat((torch.ones_like(parts[:, :1]), parts, parts.square()), 1).numpy().astype(float)
        np.add.at(moments, who, data * (freq.numpy() > 0)[:, None])
        np.add.at(active, who, data * freq.numpy()[:, None])
        bounds[:, 0] += (times <= 15 * (1 + 1e-6)).sum(0).numpy()
        bounds[:, 1] += (times >= 3600 * (1 - 1e-6)).sum(0).numpy()
        bounds[:, 2] += reachable.sum(0).numpy()
        bins = ((times.log() - LOW) * (BINS / (HIGH - LOW))).long().clamp_(0, BINS - 1)
        bins += torch.arange(size) * BINS
        hist += torch.bincount(bins.flatten(), minlength=size * BINS).reshape(size, BINS).numpy()
    return users, dict(totals=totals, bounds=bounds, hist=hist, moments=moments, active=active)


@torch.inference_mode()
def run(dest: Path):
    start = time.perf_counter()
    sig, net, head, tr, val = load()
    torch.set_num_threads(2)
    dest.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        mode="real",
        split="val",
        stage="ahsa",
        post_hoc=True,
        run_id=review.tau.RUN,
        seed=42,
        arms=[*ARMS, "reference"],
        groups=GROUPS,
        parts=PARTS,
        train_per_shard=SAMPLE_PER_SHARD,
        train_seed=SEED,
        signature=fingerprint(sig),
        partitions=sig["partitions"],
        export=review.EXPORT_SHA,
        parent=review.tau.PARENT_SHA,
        script=digest(Path(__file__)),
        reg=float(head.shrink()) * sig["config"]["shrinkage"],
        base_log=float(head.global_log),
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        device="cpu",
        bootstrap=dict(seed=SEED, n=1000),
    )
    save(dest / "protocol.json", protocol)
    anchor, train_stats = sample_train(net, head, tr, dest)
    save(dest / "train.json", train_stats)
    sample = hashlib.sha256()
    users = set()
    files = ["protocol.json", "train.json"]
    for p, ds in enumerate(partitioned(val), 1):
        sample.update(ds.x.numpy().tobytes())
        ids, result = shard(net, head, ds, anchor, dest)
        if users.intersection(ids):
            raise ValueError("Profil en double")
        users.update(ids)
        files.append(f"part-{p:02d}.npz")
        with (dest / files[-1]).open("xb") as f:
            np.savez_compressed(f, **result)
        print(
            "Big validation",
            p,
            "/32",
            len(users),
            "profils",
            round(time.perf_counter() - start, 1),
            "s",
            flush=True,
        )
    if len(users) != val.users or sample.hexdigest() != review.SAMPLE:
        raise ValueError("Population incorrecte")
    save(
        dest / "manifest.json",
        dict(
            users=len(users),
            sample_sha256=sample.hexdigest(),
            seconds=time.perf_counter() - start,
            checksums={k: digest(dest / k) for k in files},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=folder(ID, "tau_audits"))
    run(parser.parse_args().dest)
