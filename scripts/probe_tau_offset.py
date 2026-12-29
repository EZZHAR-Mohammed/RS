"""Post hoc sensitivity on Big val with only the shared scalar user(z) removed."""

import hashlib
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.metrics import ci
from ai_engine.rec_lab.evaluation.validation import partitioned, validation_split
from scripts import review_colab_tau as review


def without_offset(head):
    """Keep the profile/category interaction, taxonomy, base and sensitivity network."""
    result = deepcopy(head, {id(head.cat): head.cat})
    result.requires_grad_(False).eval()
    result.user.weight.zero_()
    return result


@torch.inference_mode()
def run(audit: Path, dest: Path) -> None:
    manifest = read(audit / "manifest.json")
    if any(digest(audit / k) != v for k, v in manifest["checksums"].items()):
        raise ValueError("Audit modifié")
    orig = read(audit / "report.json")
    sig = review.signature()
    if (
        orig["sample_sha256"] != review.SAMPLE
        or orig["export_sha256"] != review.EXPORT_SHA
        or orig["signature"] != review.fingerprint(sig)
    ):
        raise ValueError("Provenance de l’audit incompatible")
    net, head, _ = review.load_heads(audit / "source", sig)
    trial = without_offset(head)
    val = validation_split(True, [sig])
    cat = head.cat
    torch.set_num_threads(2)
    sample = hashlib.sha256()
    counter = review.tau.counter()
    changes = {}
    mse = 0.0
    dest.mkdir(parents=True, exist_ok=False)
    for p, ds in enumerate(partitioned(val), 1):
        sample.update(ds.x.numpy().tobytes())
        users, inverse = np.unique(ds.x[:, 0].numpy(), return_inverse=True)
        per_event = []
        for idx in torch.arange(ds.n).split(val.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit("Interruption demandée")
            s = ds.state(idx)
            ids = s["action"][:, None]
            z, e, _, logits, _ = net.encoder(s, ids)
            past = s["hist"][:, -20:]
            active = review.active_nodes(cat.nodes, past, len(cat.names))
            current = cat.nodes[s["action"]].flatten(1)
            rare = cat.support[current].masked_fill(current == 0, torch.inf).amin(1) <= 100
            recent = (
                ((cat.roots[s["action"]][:, None] * cat.roots[past]).sum(-1) > 0)
                & (s["elapsed"][:, -20:] <= 60)
            ).any(1)
            a, b = (h(s, ids, z, e, logits)[0][:, 0] - s["y"] for h in (head, trial))
            mse += float(b.double().square().sum())
            per_event.append((b.abs() - a.abs()).numpy())
            review.tau.add_stats(
                counter, trial.taus(z).numpy(), active.numpy(), b.numpy(), rare.numpy(), recent.numpy()
            )
        if any(u in changes for u in users):
            raise ValueError("Profil partagé")
        means = np.bincount(inverse, weights=np.concatenate(per_event)) / np.bincount(inverse)
        changes.update(zip(users, means, strict=True))
        if p % 8 == 0:
            print("Big val", p, "/", len(val.files), flush=True)
    stats = review.tau.finish(counter)
    if (
        len(changes) != val.users
        or sample.hexdigest() != review.SAMPLE
        or stats["n"] != orig["corrected"]["n"]
        or stats["errors"]["all"]["n"] != val.n
        or stats["lower"] != round(stats["n"] * orig["means_active"]["floor_without_user"])
    ):
        raise ValueError("Support ou décompte incompatible avec la décomposition")
    report = dict(
        mode="real",
        split="val",
        post_hoc=True,
        run_id=review.tau.RUN,
        remove="user(z)",
        seed=42,
        sample_sha256=sample.hexdigest(),
        parent_report=digest(audit / "report.json"),
        script=digest(Path(__file__)),
        torch=str(torch.__version__),
        stats=stats,
        loss=mse / val.n + float(trial.shrink()) * sig["config"]["shrinkage"],
        paired_user_delta_mae_vs_v1=dict(
            mean_low_high=ci(list(changes.values()), 2026, 1000), bootstrap=1000, seed=2026
        ),
    )
    save(dest / "report.json", report)
    print(report)


if __name__ == "__main__":
    run(folder(review.tau.RUN, "tau_audits"), folder(review.tau.RUN + "-offset", "tau_audits"))
