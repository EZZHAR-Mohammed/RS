"""Exploratory control on the same Big samples as the v1 diagnostics, never on test."""

import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import Transitions
from scripts import receive_tau_v2 as rec
from scripts import tau_sensitivity as probe
from scripts.review_tau_v2 import metrics


class MeanTime(rec.trial.Trial):
    """Only replace z for recovery times. Keep the true state for exposure sensitivity."""

    def __init__(self, original, anchor):
        super().__init__(original, "v2")
        self.register_buffer("fixed", original.taus(anchor[None]).detach().clone())
        self.requires_grad_(False)

    def taus(self, z):
        return self.fixed.expand(len(z), -1)


def batches(ds, dest, expected):
    checksum = hashlib.sha256()
    for p, path in enumerate(ds.files):
        data = Transitions(ds.out, ds.name, ds.cfg, 0, path)
        idx = (
            torch.randperm(data.n, generator=torch.Generator().manual_seed(probe.SEED + p))[
                : probe.SAMPLE_PER_SHARD
            ]
            .sort()
            .values
        )
        checksum.update(data.x[idx].numpy().tobytes())
        for batch in idx.split(ds.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            yield data.x[batch, 0], data.state(batch)
        del data
    if checksum.hexdigest() != expected:
        raise ValueError("Échantillon différent du diagnostic initial")


@torch.inference_mode()
def run(dest):
    target = dest / "mean_profile.json"
    if target.exists():
        raise FileExistsError(target)
    inputs = read(folder(probe.ID, "tau_audits") / "offset_sources.json")
    ref = rec.reference()
    local = dest / "source/v2"
    if rec.unpack(rec.ARCHIVE)["v2/ahsa_best.pt"] != (local / "ahsa_best.pt").read_bytes():
        raise ValueError("Mauvais poids V2")
    rec.trial.verify(local, rec.trial.signature(ref, "v2", True))
    net, _ = rec.engine(True, rec.core.PARENT)
    torch.set_num_threads(2)
    cfg = ref["config"]
    head = rec.trial.Trial(net.ahsa, "v2").eval().requires_grad_(False)
    head.load_state_dict(rec.core.safe_load(local / "ahsa_best.pt"), strict=True)
    cat = head.cat
    train = rec.core.Split(root(True), "train", cfg)
    val = rec.validation_split(True, [ref])
    anchor = torch.zeros(cfg["d"], dtype=torch.float64)
    n = 0
    for _, s in batches(train, dest, inputs["train"]["sample_sha256"]):
        valid = rec.prior.active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names)).any(1)
        anchor += net.encoder.state(s)[0][valid].double().sum(0)
        n += int(valid.sum())
    if n != inputs["train"]["active_states"]:
        raise ValueError("Support train incompatible")
    print("États train actifs", n, flush=True)
    mean = MeanTime(head, (anchor / n).float())
    values = []
    active = total = changed = 0
    for users, s in batches(val, dest, inputs["val"]["sample_sha256"]):
        ids = s["action"][:, None]
        z, e, _, logits, _ = net.encoder(s, ids)
        mask = rec.prior.active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names))
        active += int(mask.any(1).sum())
        actual, control = (h.taus(z)[mask] for h in (head, mean))
        total += len(actual)
        changed += int(((actual >= control * 2) | (control >= actual * 2)).sum())
        errors = [(h(s, ids, z, e, logits)[0][:, 0] - s["y"]).double() for h in (head, mean)]
        values.append(torch.stack([users, *errors], 1))
    if active != inputs["val"]["active_states"]:
        raise ValueError("Support val incompatible")
    matrix = torch.cat(values)
    users, ix = matrix[:, 0].unique(return_inverse=True)
    rows = []
    for err in matrix[:, 1:].T:
        sums = matrix.new_zeros((len(users), 3))
        sums.index_add_(0, ix, torch.stack([torch.ones_like(err), err.abs(), err.square()], 1))
        rows.append(sums)
    summary = dict(
        mode="real",
        post_hoc=True,
        split="val",
        seed=42,
        sample_seed=probe.SEED,
        train_active=n,
        val_active=active,
        couples=total,
        factor_two=changed,
        users=len(users),
        samples={k: inputs[k]["sample_sha256"] for k in ("train", "val")},
        script=digest(Path(__file__)),
        checkpoint=digest(local / "ahsa_best.pt"),
        v2=metrics(rows[0]),
        mean_profile=metrics(rows[1]),
        v2_minus_mean=rec.trial.paired(*rows),
        bootstrap=rec.trial.BOOTSTRAP,
    )
    save(target, summary)
    print(summary)


if __name__ == "__main__":
    run(folder(rec.ID, "tau_audits"))
