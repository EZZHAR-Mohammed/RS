"""Evaluate the conservative term on Big train with frozen E7 weights. Never train a model."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import folder, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import Transitions, candidates
from ai_engine.rec_lab.training.stream import Split
from scripts import ablation_ranks as ranks
from scripts.exposure_levels import root_hits


def conservative(q: torch.Tensor, feature: torch.Tensor, alpha: float) -> tuple:
    """Value and derivative w.r.t. adding a scalar times feature to each Q."""
    cost = alpha * (q.logsumexp(1) - q[:, 0])
    slope = alpha * ((q.softmax(1) * feature).sum(1) - feature[:, 0])
    return cost, slope


def diagnostics(net, s, ids, cfg):
    z, e, _, logits, _ = net.encoder(s, ids)
    _, pen, pre, *_ = net.ahsa(s, ids, z, e, logits)
    q = net.critic(z, e, pre)
    direct = net.critic.exposure(pre).squeeze(-1)
    neutral = net.critic(z, e, torch.zeros_like(pre))
    torch.testing.assert_close(q, neutral + direct, rtol=0, atol=1e-6)
    out = {}
    for name, score in (("neutral", neutral), ("original", q)):
        cost, slope = conservative(score, direct, cfg["alpha"])
        out[name + "_cost"] = cost
        out[name + "_slope"] = slope
        out[name + "_root_slope"] = conservative(score, pre[..., 0], cfg["alpha"])[1]
    out["cost_difference"] = out["original_cost"] - out["neutral_cost"]
    for key, x in (("root", pre[:, :, 0]), ("direct", direct), ("reward_cost", cfg["beta"] * pen)):
        out[key + "_logged"] = x[:, 0]
        out[key + "_negative"] = x[:, 1:].mean(1)
    return torch.stack(list(out.values()), 1).double(), list(out)


@torch.inference_mode()
def run(dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    torch.set_num_threads(2)
    _, metas, nets = ranks.load_pairs()
    cfg = metas[0]["config"]
    training = Split(root(True), "train", cfg)
    if (
        training.n != 9248492
        or len(training.files) != 32
        or cfg["negatives"] != 31
        or any(m["partitions"]["train"] != training.hashes for m in metas)
    ):
        raise ValueError("Train incompatible")
    cat = catalogue(True)
    dest.mkdir(parents=True, exist_ok=False)
    save(
        dest / "protocol.json",
        dict(
            mode="real",
            split="train",
            scope="conservative_term_only",
            diagnostic="E7_fixed_parameters",
            sampling="Bernoulli 0.01 per row in file order",
            draw_seed=2026,
            candidate_seed=2027,
            alpha=cfg["alpha"],
            beta=cfg["beta"],
            seeds=ranks.SEEDS,
            partitions=training.hashes,
            script=digest(Path(__file__)),
            torch=str(torch.__version__),
            numpy=np.__version__,
            checkpoints={m["run_id"]: m["best_sha256"] for m in metas if m["model"] == "E7"},
        ),
    )
    rng = np.random.default_rng(2026)
    panels = torch.Generator().manual_seed(2027)
    h = hashlib.sha256()
    sums = {seed: 0 for seed in ranks.SEEDS}
    counts = np.zeros((2, 2), dtype=np.int64)
    total = sampled = 0
    for i, path in enumerate(training.files, 1):
        if (dest / "cancel.flag").exists():
            raise SystemExit(2)
        ds = Transitions(training.out, "train", cfg, 0, path)
        total += ds.n
        keep = torch.from_numpy(np.flatnonzero(rng.random(ds.n) < 0.01))
        h.update(keep.numpy().tobytes())
        for idx in keep.split(cfg["batch"]):
            s = ds.state(idx)
            ids = candidates(cat.available, s["action"], 32, panels)
            h.update(ids.numpy().tobytes())
            hit = root_hits(cat.roots, s["hist"][:, -1], ids)
            for k, part in enumerate([hit[:, :1], hit[:, 1:]]):
                counts[k] += [int((part == 1).sum()), int((part >= 0).sum())]
            for seed, group in nets.items():
                values, keys = diagnostics(group["E7"], s, ids, cfg)
                sums[seed] += values.sum(0)
            sampled += len(idx)
        if not i % 8:
            print(i, sampled, round(time.perf_counter() - started, 1), flush=True)
    if total != training.n or not counts[:, 1].all():
        raise ValueError("Train incomplet")
    stats = dict(
        events=sampled,
        total=total,
        panel_sha256=h.hexdigest(),
        root_repeat={
            k: dict(repeat=int(n), known=int(d), rate=float(n / d))
            for k, (n, d) in zip(("logged", "negative"), counts, strict=True)
        },
        means={
            str(seed): dict(zip(keys, (sums[seed] / sampled).tolist(), strict=True))
            for seed in ranks.SEEDS
        },
    )
    save(dest / "aggregate.json", stats)
    save(
        dest / "manifest.json",
        dict(
            seconds=time.perf_counter() - started,
            checksums={f.name: digest(f) for f in sorted(dest.iterdir()) if f.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(folder(parser.parse_args().output, "exposure_probes"))
