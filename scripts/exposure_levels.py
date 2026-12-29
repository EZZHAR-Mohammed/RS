"""Post-hoc attribution on the original warm E7 states. No updates, no new trajectories."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import folder, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.context_summary import paired
from ai_engine.rec_lab.evaluation.contextual import initial
from scripts import ablation_ranks as ranks
from scripts.context_rollout_probe import check_inputs

# Subsets 0..7 correspond to the bitmask of the three enabled levels of exposure.
SUBSETS = tuple(range(8))
NAMES = [f"levels_{i:03b}" for i in SUBSETS] + ["no_last", "E8"]


def without_last(head, state: dict, panels: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Remove only the newest event from exposure counts. Keep z, tau, age and masks fixed."""
    hist = state["hist"].clone()
    hist[:, -1] = 0
    return ranks.exposure(head, dict(state, hist=hist), panels, z)


def shapley(values: np.ndarray) -> np.ndarray:
    """Exact average marginal effect over the six possible orders. Last axis contains subsets."""
    if values.shape[-1] != 8:
        raise ValueError("Huit combinaisons requises")
    result = []
    for i in (1, 2, 4):
        terms = [
            (values[..., s | i] - values[..., s]) * (1 / 3 if s in (0, 7 ^ i) else 1 / 6)
            for s in SUBSETS
            if not s & i
        ]
        result.append(sum(terms))
    return np.stack(result, -1)


def root_hits(roots, previous, chosen):
    a = roots[previous][:, None]
    b = roots[chosen]
    known = a.any(-1) & b.any(-1)
    return torch.where(known, (a * b).sum(-1).gt(0).long(), -1)


def evaluate(net, e8, cat, panels, state, mask):
    z, e, _, logits, _ = net.encoder(state, panels)
    _, penalty, pre, *_ = net.ahsa(state, panels, z, e, logits)
    neutral = net.critic(z, e, torch.zeros_like(pre))
    effects = pre * net.critic.exposure.weight
    scores = [neutral]
    for s in range(1, 7):
        sub = pre.new_tensor([bool(s & i) for i in (1, 2, 4)])
        scores.append(neutral + (effects * sub).sum(-1))
    scores.append(net.critic(z, e, pre))
    scores.append(net.critic(z, e, without_last(net.ahsa, state, panels, z)))
    scores.append(e8.critic(z, e, pre))
    q = torch.stack(scores, 1)
    if not q.isfinite().all() or not mask.any(1).all():
        raise ValueError("Scores ou masques incompatibles")
    index = q.masked_fill(~mask[:, None], -torch.inf).argmax(-1)
    video = panels.gather(1, index)
    hit = root_hits(cat.roots, state["hist"][:, -1], video)

    # Contrast only the actual winner and the best candidate without the direct term.
    def delta(x):
        return x.gather(1, index[:, 7:8]).flatten() - x.gather(1, index[:, :1]).flatten()

    diffs = torch.stack(
        [delta(neutral), *(delta(x) for x in effects.unbind(-1)), delta(scores[7]), delta(penalty)], -1
    )
    return index, video, hit, diffs


def collect(cat, net, e8, init, trace, dest):
    ids, hits, margins = [], [], []
    for i in range(0, len(trace["panels"]), 96):
        if (dest / "cancel.flag").exists():
            raise SystemExit(2)
        part = slice(i, i + 96)
        panels = torch.from_numpy(trace["panels"][part] + 1)
        hist, fb, elapsed = (init[k][part] for k in ("hist", "feedback", "elapsed"))
        mask = (panels[:, :, None] != hist[:, None, -20:]).all(-1)
        n = len(hist)
        batch = []
        for t in range(20):
            s = dict(hist=hist, feedback=fb, elapsed=elapsed.float(), step=torch.full((n,), float(t)))
            index, video, hit, diff = evaluate(net, e8, cat, panels, s, mask)
            actual = video[:, 7:8]
            if not np.array_equal(actual[:, 0].numpy() - 1, trace["video_id"][part, t]):
                raise ValueError("Trajectoire E7 non reproduite")
            mask.scatter_(1, index[:, 7:8], False)
            batch.append((index.byte(), hit.to(torch.int8), diff))
            dt = torch.from_numpy(trace["elapsed_seconds"][part, t, None])
            watch = torch.from_numpy(trace["normalized"][part, t, None])
            hist = torch.cat((hist[:, 1:], actual), 1)
            fb = torch.cat((fb[:, 1:], watch), 1)
            elapsed = torch.cat((elapsed[:, 1:] + dt, dt), 1) * (hist > 0)
        for output, x in zip((ids, hits, margins), zip(*batch, strict=True), strict=True):
            output.append(torch.stack(x, 1).numpy())
    return {
        k: np.concatenate(x)
        for k, x in zip(("index", "hit", "margin"), (ids, hits, margins), strict=True)
    }


def report(records: list) -> dict:
    # Exclude first choice, whose predecessor belongs to the train prefix.
    index, hits, diffs = (np.stack([r[k] for r in records])[:, :, 1:] for k in ("index", "hit", "margin"))
    common = (hits >= 0).all(-1)
    n = common.sum(2)
    means = (hits * common[..., None]).sum(2) / np.where(n, n, np.nan)[..., None]
    phi = shapley(means[..., :8])
    np.testing.assert_allclose(phi.sum(-1), means[..., 7] - means[..., 0], atol=1e-12)
    valid = (hits[..., 7] >= 0) & (hits[..., 0] >= 0)
    added = valid & (hits[..., 7] > hits[..., 0])
    avoided = valid & (hits[..., 7] < hits[..., 0])
    margin = diffs[added].astype(float)
    if not len(margin) or (margin[:, 0] > 1e-6).any() or (margin[:, 4] < -1e-6).any():
        raise ValueError("Renversement de score incohérent")
    np.testing.assert_allclose(margin[:, :4].sum(-1), margin[:, 4], atol=2e-6)
    return dict(
        transitions=int(common.size),
        common=int(common.sum()),
        comparable=int(valid.sum()),
        added=int(added.sum()),
        avoided=int(avoided.sum()),
        changes={key: int((index[..., i] != index[..., 7]).sum()) for i, key in enumerate(NAMES)},
        avg_when_added=dict(
            zip(("neutral", "root", "second", "third", "final", "F"), margin.mean(0), strict=True)
        ),
        repeat={key: paired(means[..., i], 1000) for i, key in enumerate(NAMES)},
        attribution=[paired(x, 1000) for x in np.moveaxis(phi, -1, 0)],
        contrasts={
            key: paired(means[..., 7] - means[..., i], 1000)
            for i, key in enumerate(NAMES)
            if i in (0, 8, 9)
        },
        full_changed_including_first=[
            int((r["index"][..., 0] != r["index"][..., 7]).sum()) for r in records
        ],
    )


@torch.inference_mode()
def run(dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    source = folder("colab-v1", "contextual")
    p = check_inputs(source)
    torch.set_num_threads(p["threads"])
    old, metas, nets = ranks.load_pairs()
    if p["checkpoints"] != old["checkpoints"] or p["users"] != 6884 or p["batch"] != 96:
        raise ValueError("Référence Big incompatible")
    cat = catalogue(True)
    with np.load(source / "profiles.npz", allow_pickle=False) as f:
        init = initial({k: f[k] for k in ("hist", "feedback", "elapsed")}, "warm")
    dest.mkdir(exist_ok=False, parents=True)
    save(
        dest / "protocol.json",
        dict(
            mode="real",
            scope="warm_E7_fixed_states",
            feedback="predicted",
            source=digest(source / "manifest.json"),
            script=digest(Path(__file__)),
            scorer=digest(Path(ranks.__file__)),
            seeds=ranks.SEEDS,
            users=p["users"],
            bootstrap=1000,
            torch=str(torch.__version__),
            names=NAMES,
            checkpoints={m["run_id"]: m["best_sha256"] for m in metas if m["model"] in ("E7", "E8")},
        ),
    )
    records = []
    for seed, group in nets.items():
        with np.load(source / f"{seed}-warm-E7.npz", allow_pickle=False) as f:
            trace = dict(f)
        row = collect(cat, group["E7"], group["E8"], init, trace, dest)
        np.savez_compressed(dest / f"{seed}.npz", **row)
        records.append(row)
        print(seed, row["index"].shape, round(time.perf_counter() - started, 1), flush=True)
    stats = report(records)
    if sum(stats["full_changed_including_first"]) != 146268:
        raise ValueError("Le diagnostic initial ne concorde pas")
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
