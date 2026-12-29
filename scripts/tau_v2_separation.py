"""Frozen decomposition of temporal effects. Train-only centering, Big validation, no gradients."""

import hashlib
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import probe_tau_v2_profile as old
from scripts import receive_tau_v2 as rec

ID = "tau-separation-42-v3"
ARMS = ("v2", "train_category", "base", "current", "reverse", "history", "other")
GROUPS = ("all", "recent", "later", "unmatched", "known", "absent")
L = math.log(2.0)
N_USERS = 7176
SEED = 2026


def raw(head, z):
    """Unclipped log time, including the original shared capped term."""
    category = head.delta.weight[:, 0][head.cat.parents].sum(-1)
    user = L * torch.tanh(head.user(z) / L)
    return head.global_log + user + category + head.profile(z) @ head.node.weight.T


def derange(mask, rng):
    """Rotate a seeded permutation within each category. Never use another split's statistics."""
    perm = np.arange(mask.shape[0])[:, None].repeat(mask.shape[1], axis=1)
    for j in range(mask.shape[1]):
        ids = rng.permutation(np.flatnonzero(mask[:, j]))
        if len(ids) > 1:
            perm[ids, j] = np.roll(ids, 1)
    return perm


def offsets(count, sums):
    """Sample means over train states with that node active. No outcome labels."""
    total = count.sum(0)
    valid = (count > 0) & ((count > 0).sum(0) > 1)
    mu = sums.sum(0) / total.clamp_min(1)
    subject = sums / count.clamp_min(1)
    shift = (L * torch.tanh((subject - mu) / L)).masked_fill(~valid, 0.0).float()
    donors = derange(valid.numpy(), np.random.default_rng(SEED))
    placebo = shift.gather(0, torch.from_numpy(donors).long())
    return mu.float(), total, valid, shift, placebo


def train_stats(net, head, ds, dest):
    size = len(head.cat.names)
    counts = torch.zeros((N_USERS, size), dtype=torch.int32)
    sums = torch.zeros((N_USERS, size), dtype=torch.float64)
    anchor = torch.zeros(head.cfg["d"], dtype=torch.float64)
    n = 0
    source = rec.read(rec.folder(rec.ID, "tau_audits") / "mean_profile.json")
    for users, s in old.batches(ds, dest, source["samples"]["train"]):
        z = net.encoder.state(s)[0]
        mask = rec.prior.active_nodes(head.cat.nodes, s["hist"][:, -20:], size)
        i, j = mask.nonzero(as_tuple=True)
        active = mask.any(1)
        n += int(active.sum())
        anchor += z[active].double().sum(0)
        key = users.long()[i] * size + j
        sums.view(-1).index_add_(0, key, raw(head, z)[i, j].double())
        counts.view(-1).index_add_(0, key, torch.ones_like(key, dtype=torch.int32))
    if n != source["train_active"]:
        raise ValueError("Support train différent")
    mu, total, valid, shift, placebo = offsets(counts, sums)
    fallback = raw(head, (anchor / n).float()[None])[0]
    mu = torch.where(total > 0, mu, fallback)
    return (mu, valid, shift, placebo), dict(
        n=n,
        total_pairs=int(total.sum()),
        nodes=int((total > 0).sum()),
        eligible_cells=int(valid.sum()),
        sample=source["samples"]["train"],
        events=98304,
    )


def aligned(x, fn):
    # Apply the same CPU vectorization to every arm, including partial final batches.
    return torch.stack([fn(col.contiguous()) for col in x.unbind(-1)], -1)


def arms(x, mu, personal, placebo):
    """Only change the times. Leave a factor of two to both bounds for matched contrasts."""
    lower, upper = math.log(15), math.log(3600)
    baseline = mu.clamp(math.log(30), math.log(1800))
    dynamic = L * torch.tanh((x - mu) / L)
    logs = [
        x,
        mu,
        baseline,
        baseline + dynamic,
        baseline - dynamic,
        baseline + personal,
        baseline + placebo,
    ]
    return aligned(torch.stack(logs, 1).clamp(lower, upper), torch.exp).clamp(15, 3600)


def predict(head, args, mask, times):
    """Compute exposure only on nodes shared by the observed action and past."""
    s, ids, z, e, h = args
    cat = head.cat
    past = s["hist"][:, -20:]
    actual = head(*args)
    i, j = mask.nonzero(as_tuple=True)
    lookup = torch.full(mask.shape, -1, dtype=torch.long)
    lookup[i, j] = torch.arange(len(i))
    current = cat.nodes[s["action"]]
    hit = lookup.gather(1, current.flatten(1)).view_as(current)
    b, level, col = (hit >= 0).nonzero(as_tuple=True)
    pos = hit[b, level, col]
    match = cat.nodes[past[b], level[:, None]] == j[pos, None, None]
    weights = (cat.weights[past[b], level[:, None]] * match).sum(-1)
    elapsed = s["elapsed"][b, -20:]
    candidate_weight = cat.weights[s["action"][b], level, col]

    def by_time(t):
        decay = torch.exp(-elapsed / t[pos, None])
        counts = (decay * weights).sum(1)
        term = -torch.expm1(-counts) * candidate_weight
        pre = z.new_zeros((len(z) * 3,)).index_add_(0, b * 3 + level, term).view(len(z), 3)
        return (h[:, 0] - (pre * actual[4][:, 0, :]).sum(1)).sigmoid()

    preds = aligned(times, by_time)
    if not torch.allclose(preds[:, 0], actual[0][:, 0], atol=2e-7, rtol=0) or not preds.isfinite().all():
        raise ValueError("La tête V2 n’est pas reproduite")
    delay = z.new_full((len(z),), torch.inf)
    delay.scatter_reduce_(0, b, elapsed.masked_fill(weights == 0, torch.inf).amin(1), "amin")
    return preds - s["y"][:, None], delay, b, pos


def batch(net, head, s, users, centers, slots, moments, info):
    mu, valid, offset, other = centers
    cat = head.cat
    ids = s["action"][:, None]
    z, e, _, h, _ = net.encoder(s, ids)
    mask = rec.prior.active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names))
    i, j = mask.nonzero(as_tuple=True)
    keys = users[i], j
    known = valid[keys]
    x = raw(head, z)[i, j]
    times = arms(x, mu[j], offset[keys], other[keys])
    if (times[~known, 5:] != times[~known, 2:3]).any():
        raise ValueError("Historique imputé à une paire absente")
    err, delay, b, pos = predict(head, (s, ids, z, e, h), mask, times)
    available = torch.zeros(len(z), dtype=torch.bool)
    available[b[known[pos]]] = True
    groups = torch.stack(
        [
            torch.ones_like(available),
            delay <= 60,
            (delay > 60) & delay.isfinite(),
            ~delay.isfinite(),
            available,
            delay.isfinite() & ~available,
        ],
        1,
    )
    if (err[~available, 5:] != err[~available, 2:3]).any():
        raise ValueError(
            f"Effet attribué à une paire absente, écart {float((err[~available, 5:] - err[~available, 2:3]).abs().max())}"
        )
    # Totals within each profile and category, before and after clipping.
    y = times[:, 0].double().log()
    a = x.double()
    values = torch.stack([torch.ones_like(y), y, y.square(), a, a.square()], 1)
    moments.view(-1, 5).index_add_(0, slots[i] * len(cat.names) + j, values)
    info.update(
        active=len(i),
        known=int(known.sum()),
        exposed=len(pos),
        exposed_known=int(known[pos].sum()),
        retrievable=int(((times[pos, 0] > 15.000015) & (times[pos, 0] < 3599.9964)).sum()),
    )
    for k, name in enumerate(ARMS):
        t = times[:, k]
        info[name + "_low"] += int((t <= 15.000015).sum())
        info[name + "_high"] += int((t >= 3599.9964).sum())
    return err.double(), groups


def collapse(m):
    """Sum by category. Distinguish between profiles and different dates for the same profile."""
    n = m[:, :, 0]
    out = [n.sum(0), (n > 0).sum(0), (n == 1).sum(0)]
    for a in (1, 3):
        s, q = m[:, :, a], m[:, :, a + 1]
        out.extend((s.sum(0), q.sum(0), (s.square() / n.clamp_min(1)).sum(0)))
    return torch.stack(out).numpy()


@torch.inference_mode()
def run(dest):
    start = time.perf_counter()
    ref = rec.reference()
    source = rec.folder(rec.ID, "tau_audits")
    local = source / "source/v2"
    if rec.unpack(rec.ARCHIVE)["v2/ahsa_best.pt"] != (local / "ahsa_best.pt").read_bytes():
        raise ValueError("V2 différente de la campagne")
    rec.trial.verify(local, rec.trial.signature(ref, "v2", True))
    net, _ = rec.engine(True, rec.core.PARENT)
    torch.set_num_threads(2)
    head = rec.trial.Trial(net.ahsa, "v2").eval().requires_grad_(False)
    head.load_state_dict(rec.core.safe_load(local / "ahsa_best.pt"), strict=True)
    train = rec.core.Split(rec.root(True), "train", ref["config"])
    val = rec.validation_split(True, [ref])
    dest.mkdir(parents=True, exist_ok=False)
    centers, stats = train_stats(net, head, train, dest)
    print("Train", stats, flush=True)
    rec.save(
        dest / "protocol.json",
        dict(
            arms=ARMS,
            groups=GROUPS,
            split="val",
            mode="real",
            seed=42,
            post_hoc=True,
            cap=L,
            train=stats,
            permutation=SEED,
            source=rec.digest(local / "ahsa_best.pt"),
            script=rec.digest(Path(__file__)),
            torch=str(torch.__version__),
            numpy=np.__version__,
            reference=rec.digest(source / "report.json"),
            partitions=ref["partitions"],
        ),
    )
    info = Counter()
    observed = set()
    checksum = hashlib.sha256()
    parts = []
    for p, ds in enumerate(rec.partitioned(val), 1):
        checksum.update(ds.x.numpy().tobytes())
        uid = ds.x[:, 0].long()
        users, slot = uid.unique_consecutive(return_inverse=True)
        if observed.intersection(users.tolist()) or len(users) != len(users.unique()):
            raise ValueError("Profil partagé ou non contigu")
        observed.update(users.tolist())
        m = torch.zeros((len(users), len(head.cat.names), 5), dtype=torch.float64)
        rows = torch.zeros((len(users), len(GROUPS), 1 + 2 * len(ARMS)), dtype=torch.float64)
        for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit("Pause demandée")
            err, g = batch(net, head, ds.state(idx), uid[idx], centers, slot[idx], m, info)
            vals = torch.cat([torch.ones_like(err[:, :1]), err.abs(), err.square()], 1)
            rows.index_add_(0, slot[idx], vals[:, None, :] * g[:, :, None])
        name = f"part-{p:02d}.npz"
        parts.append(name)
        with (dest / name).open("xb") as f:
            np.savez_compressed(f, profiles=rows.numpy(), moments=collapse(m))
        if p % 4 == 0:
            print(
                p, "/32", len(observed), "profils", round(time.perf_counter() - start, 1), "s", flush=True
            )
    if (
        checksum.hexdigest() != rec.prior.SAMPLE
        or len(observed) != val.users
        or info["active"] != 22626807
    ):
        raise ValueError("Échantillon incorrect")
    rec.save(
        dest / "manifest.json",
        dict(
            sample_sha256=checksum.hexdigest(),
            users=len(observed),
            stats=info,
            seconds=time.perf_counter() - start,
            checksums={k: rec.digest(dest / k) for k in ["protocol.json", *parts]},
        ),
    )


if __name__ == "__main__":
    run(rec.folder(ID, "tau_audits"))
