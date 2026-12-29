"""Check train/validation shifts in the frozen encoder on equal-size samples of Big."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from scripts import tau_sensitivity as probe


def long_terms(enc, head, s, gate):
    hist = s["hist"]
    mask = hist != 0
    w = mask * torch.exp(-s["elapsed"] / 1800)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-8)
    inputs = torch.stack(
        (s["feedback"], s["elapsed"].log1p() / 10, mask.cumsum(1).float() / enc.cfg["long"]), -1
    )
    avg = (inputs * w[:, :, None]).sum(1)
    coeff = head.user.weight * (1 - gate)
    values = (coeff @ enc.context.weight) * avg
    item = (enc.items(hist) * w[:, :, None]).sum(1)
    return dict(
        item=(coeff * item).sum(1),
        context_bias=(coeff * enc.context.bias).sum(1),
        feedback=values[:, 0],
        time=values[:, 1],
        order=values[:, 2],
    )


def sample(net, head, ds, dest):
    checksum = hashlib.sha256()
    arrays = []
    for p, path in enumerate(ds.files):
        data = probe.Transitions(ds.out, ds.name, ds.cfg, 0, path)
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
            s = data.state(batch)
            gates = []
            handle = net.encoder.fuse.register_forward_hook(lambda m, x, y: gates.append(y.sigmoid()))
            try:
                _, parts = probe.encode(net.encoder, head, s)
            finally:
                handle.remove()
            mask = probe.review.active_nodes(head.cat.nodes, s["hist"][:, -20:], len(head.cat.names)).any(
                1
            )
            terms = long_terms(net.encoder, head, s, gates[0])
            if not torch.allclose(sum(terms.values())[mask], parts[mask, 3], atol=1e-5, rtol=1e-5):
                raise ValueError("Long terme incohérent")
            features = dict(
                **dict(zip(probe.PARTS, parts.T, strict=True)),
                **terms,
                history_len=(s["hist"] != 0).sum(1).float(),
                elapsed_s=s["elapsed"][:, -1],
            )
            arrays.append(torch.stack(list(features.values()), 1)[mask].numpy())
        del data
    values = np.concatenate(arrays).astype(float)
    return dict(
        sample_sha256=checksum.hexdigest(),
        active_states=len(values),
        means=dict(zip(features, values.mean(0), strict=True)),
        user_q05_median_q95=np.quantile(values[:, 4], [0.05, 0.5, 0.95]).tolist(),
    )


@torch.inference_mode()
def run(dest: Path):
    cfg, net, head, tr, val = probe.load()
    torch.set_num_threads(2)
    target = dest / "offset_sources.json"
    if target.exists():
        raise FileExistsError(target)
    stats = read(dest / "train.json")
    if read(dest / "protocol.json")["signature"] != probe.fingerprint(cfg):
        raise ValueError("Mauvais protocole")
    result = {}
    for ds in (tr, val):
        result[ds.name] = sample(net, head, ds, dest)
        print(ds.name, result[ds.name], flush=True)
    t = result["train"]
    if (
        t["sample_sha256"] != stats["sample_sha256"]
        or t["active_states"] != stats["active_states"]
        or abs(t["means"]["user"] - stats["mean_offset"]) > 1e-5
    ):
        raise ValueError("Échantillon différent du train")
    save(target, dict(**result, protocol=digest(dest / "protocol.json"), script=digest(Path(__file__))))


if __name__ == "__main__":
    run(folder(probe.ID, "tau_audits"))
