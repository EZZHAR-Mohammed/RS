"""Full Big validation follow-up. Estimate the within-category share of log-time variance."""

import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import probe_tau_v2_profile as sample
from scripts import receive_tau_v2 as rec
from scripts.review_tau_v2 import metrics


def variance(moments):
    n, s, q = moments[:, moments[0] > 0]
    if n.numel() == 0:
        raise ValueError("Aucune catégorie active")
    total = float(q.sum() - s.sum().square() / n.sum())
    within = float((q - s.square() / n).clamp_min(0).sum())
    return dict(
        nodes=len(n),
        pairs=int(n.sum()),
        total=total / float(n.sum()),
        within=within / float(n.sum()),
        fraction=within / total if total > 1e-9 else None,
    )


@torch.inference_mode()
def run(dest):
    target = dest / "mean_profile_full.json"
    if target.exists():
        raise FileExistsError(target)
    prev = rec.read(dest / "mean_profile.json")
    ref = rec.reference()
    local = dest / "source/v2"
    if rec.digest(local / "ahsa_best.pt") != prev["checkpoint"] or prev["script"] != rec.digest(
        Path(sample.__file__)
    ):
        raise ValueError("Échantillon incompatible")
    rec.trial.verify(local, rec.trial.signature(ref, "v2", True))
    net, _ = rec.engine(True, rec.core.PARENT)
    torch.set_num_threads(2)
    head = rec.trial.Trial(net.ahsa, "v2").eval().requires_grad_(False)
    head.load_state_dict(rec.core.safe_load(local / "ahsa_best.pt"), strict=True)
    cat = head.cat
    train = rec.core.Split(rec.root(True), "train", ref["config"])
    val = rec.validation_split(True, [ref])
    anchor = torch.zeros(ref["config"]["d"], dtype=torch.float64)
    n = 0
    for _, s in sample.batches(train, dest, prev["samples"]["train"]):
        valid = rec.prior.active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names)).any(1)
        anchor += net.encoder.state(s)[0][valid].double().sum(0)
        n += int(valid.sum())
    if n != prev["train_active"]:
        raise ValueError("Mauvais profil moyen")
    mean = sample.MeanTime(head, (anchor / n).float())
    checksum = hashlib.sha256()
    sums = torch.zeros((3, len(cat.names)), dtype=torch.float64)
    changed = 0
    prof = [rec.trial.ProfileErrors({}, val.users) for _ in range(2)]
    for part, ds in enumerate(rec.partitioned(val)):
        checksum.update(ds.x.numpy().tobytes())
        for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            s = ds.state(idx)
            ids = s["action"][:, None]
            z, e, _, logits, _ = net.encoder(s, ids)
            mask = rec.prior.active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names))
            i, j = mask.nonzero(as_tuple=True)
            actual, control = (h.taus(z)[i, j] for h in (head, mean))
            changed += int(((actual >= control * 2) | (control >= actual * 2)).sum())
            x = actual.double().log()
            sums.index_add_(1, j, torch.stack([torch.ones_like(x), x, x.square()]))
            for p, h in zip(prof, (head, mean), strict=True):
                error = h(s, ids, z, e, logits)[0][:, 0] - s["y"]
                p.record(ds, idx, part, error.double())
        if (part + 1) % 8 == 0:
            print("Big val", part + 1, "/32", flush=True)
    rows = [p.values for p in prof]
    stats = variance(sums)
    reference = rec.read(dest / "report.json")["metrics"]["v2"]["mse"]
    if (
        checksum.hexdigest() != rec.prior.SAMPLE
        or stats["pairs"] != 22626807
        or abs(metrics(rows[0])["mse"] - reference) > 1e-10
        or any(rec.fingerprint(p.parts) != rec.trial.SHARD_FINGERPRINT for p in prof)
    ):
        raise ValueError("Passage V2 non reproduit")
    summary = dict(
        mode="real",
        split="val",
        seed=42,
        post_hoc=True,
        users=val.users,
        train_active=n,
        script=rec.digest(Path(__file__)),
        sample=rec.digest(dest / "mean_profile.json"),
        validation=checksum.hexdigest(),
        log_variance=stats,
        factor_two=changed,
        v2=metrics(rows[0]),
        mean_profile=metrics(rows[1]),
        v2_minus_mean=rec.trial.paired(*rows),
        bootstrap=rec.trial.BOOTSTRAP,
    )
    rec.save(target, summary)
    print(summary)


if __name__ == "__main__":
    run(rec.folder(rec.ID, "tau_audits"))
