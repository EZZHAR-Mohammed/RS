"""Cross-check the four post-hoc analyses on a local machine, without changing any outputs."""

import itertools
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue, engine
from ai_engine.rec_lab.common import folder, read, root
from ai_engine.rec_lab.data.acquire import digest
from scripts.context_rollout_probe import check_inputs
from scripts.review_ablations import check_interval


def verify(name: str, script: str) -> tuple:
    path = folder(name, "exposure_probes")
    m = read(path / "manifest.json")
    for k, h in m["checksums"].items():
        if Path(k).name != k or digest(path / k) != h:
            raise ValueError("Sortie incohérente")
    protocol = read(path / "protocol.json")
    if (
        protocol["script"] != digest(Path(__file__).with_name(script + ".py"))
        or protocol["seeds"] != [42, 73, 101]
        or protocol["mode"] != "real"
    ):
        raise ValueError("Diagnostic incompatible")
    for rid, h in protocol["checkpoints"].items():
        if digest(folder(rid) / "checkpoint_best.pt") != h:
            raise ValueError("Checkpoint différent")
    return path, protocol, read(path / "aggregate.json")


def arrays(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


@torch.inference_mode()
def verify_sessions() -> None:
    source = folder("colab-v1", "contextual")
    p = check_inputs(source)
    fixed, f, fr = verify("fixed-warm-v1", "exposure_levels")
    lag, g, gr = verify("lag-warm-v1", "exposure_lags")
    if (
        f["source"] != g["source"]
        or g["source"] != digest(source / "manifest.json")
        or g["intervention"] != f["script"]
    ):
        raise ValueError("Sources différentes")
    torch.set_num_threads(1)
    profiles = arrays(source / "profiles.npz")
    aggregate = arrays(lag / "profiles.npz")
    np.testing.assert_array_equal(profiles["users"], aggregate["users"])
    roots = catalogue(True).roots.numpy()
    ids = np.sort(np.random.default_rng(2026).choice(p["users"], 16, replace=False))
    fixed_rates = []
    for seed in p["seeds"]:
        net = engine(True, p["pairs"][str(seed)]["E7"])[0]
        judge = engine(True, p["pairs"][str(seed)]["E2"])[0].judge
        full = arrays(source / f"{seed}-warm-E7.npz")
        alternative = arrays(lag / f"{seed}.npz")
        decisions = arrays(fixed / f"{seed}.npz")
        choices = np.take_along_axis(full["panels"][:, None, :], decisions["index"].astype(int), axis=2)
        np.testing.assert_array_equal(choices[..., 7], full["video_id"])
        # Reconstruct consecutive root overlap from the original winner and all alternatives.
        prev = roots[1 + full["video_id"][:, :-1]]
        hits = decisions["hit"][:, 1:]
        for j in range(10):
            curr = roots[1 + choices[:, 1:, j]]
            valid = prev.any(-1) & curr.any(-1)
            np.testing.assert_array_equal(hits[..., j], np.where(valid, (curr * prev).any(-1), -1))
        ok = (hits >= 0).all(-1)
        fixed_rates.append(np.nanmean(np.where(ok[..., None], hits, np.nan), axis=1))
        # Directly call the original AHSA forward on a copied history with one masked position.
        panels = torch.tensor(full["panels"][ids] + 1)
        hist, fb, dt = (torch.tensor(profiles[k][ids]) for k in ("hist", "feedback", "elapsed"))
        # The prefix remains excluded even after it drops out of AHSA's 20-event window.
        blocked = (panels[:, :, None] == hist[:, None, -20:]).any(-1)
        for step in range(20):
            s = dict(
                hist=hist, feedback=fb, elapsed=dt.float(), step=torch.full((len(ids),), float(step))
            )
            z, e, _, h, _ = net.encoder(s, panels)
            copy = hist.clone()
            copy[:, -1] = 0
            pre = net.ahsa(dict(s, hist=copy), panels, z, e, h)[2]
            penalty = net.ahsa(s, panels, z, e, h)[1]
            q = net.critic(z, e, pre)
            idx = q.masked_fill(blocked, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :1]
            selected = panels.gather(1, idx)
            blocked |= panels == selected
            np.testing.assert_array_equal(selected[:, 0].numpy() - 1, alternative["video_id"][ids, step])
            np.testing.assert_allclose(
                penalty.gather(1, idx)[:, 0].numpy(), alternative["ahsa_f"][ids, step], atol=1e-5
            )
            np.testing.assert_allclose(
                judge(s, selected)[:, 0].numpy(), alternative["normalized"][ids, step], atol=1e-5
            )
            delay = torch.tensor(alternative["elapsed_seconds"][ids, step, None])
            hist = torch.cat((hist[:, 1:], selected), 1)
            fb = torch.cat((fb[:, 1:], torch.tensor(alternative["normalized"][ids, step, None])), 1)
            dt = torch.cat((dt[:, 1:] + delay, delay), 1) * (hist > 0)
    means = np.stack(fixed_rates)
    for i, key in enumerate(f["names"]):
        check_interval(means[..., i], fr["repeat"][key])
        if key in fr["contrasts"]:
            check_interval(means[..., 7] - means[..., i], fr["contrasts"][key])
    attribution = np.zeros((*means.shape[:2], 3))
    for order in itertools.permutations(range(3)):
        mask = 0
        for level in order:
            nxt = mask | (1 << level)
            attribution[..., level] += (means[..., nxt] - means[..., mask]) / 6
            mask = nxt
    for j, stats in enumerate(fr["attribution"]):
        check_interval(attribution[..., j], stats)
    for key, stats in gr.items():
        for col, x in stats.items():
            vals = (
                aggregate[col + "-" + key]
                if not col.startswith("vs_")
                else (aggregate["probe-" + key] - aggregate[col[3:] + "-" + key])
            )
            check_interval(vals, x)
    print(
        "Warm",
        len(ids) * 3 * 20,
        "actions vérifiées, 51 intervalles et tous les recouvrements à état fixé",
    )


def verify_bounds() -> None:
    _, p, r = verify("tau-val-v1", "exposure_tau")
    if (
        p["split"] != "val"
        or r["sample_sha256"]
        != read(folder("full-main", "exports") / "manifest.json")["protocol"]["sample_sha256"]
    ):
        raise ValueError("Validation non conforme")
    for seed in p["seeds"]:
        a, b = (r["counts"][f"{seed}-{key}"] for key in ("E6", "E7"))
        if a["entries"] != b["entries"] or a["states"] != b["states"]:
            raise ValueError("Masques de comparaison différents")
        for m in (a, b):
            if not (
                0 <= m["all_floor"] <= m["states"] <= r["events"]
                and m["floor"] + m["ceiling"] <= m["entries"]
                and m["all_floor"] <= m["floor"]
            ):
                raise ValueError("Décompte des bornes incohérent")
    _, p, r = verify("training-signal-v1", "exposure_train")
    if p["split"] != "train" or r["total"] != 9248492:
        raise ValueError("Train non conforme")
    for m in r["means"].values():
        np.testing.assert_allclose(
            m["cost_difference"], m["original_cost"] - m["neutral_cost"], atol=1e-12
        )
    print("Empreintes train et validation, décomptes et coûts vérifiés")


def decay_only(steps: int, start: float, lr: float, decay: float) -> list[float]:
    """Counterfactual scalar recurrence for AdamW without the data-dependent term."""
    value = math.log(start)
    result = []
    for rate in (lr, lr * 0.95):
        value *= (1 - rate * decay) ** steps
        result.append(math.exp(value))
    return result


def check_scale() -> None:
    """Report an illustrative decay-only trajectory. This is not a fitted AHSA history."""
    files = root(True) / "transitions" / "train" / "*.parquet"
    with duckdb.connect(config={"threads": 1}) as db:
        steps, rows = db.execute(
            "select sum(ceil(num_rows / 192)), sum(num_rows) from parquet_file_metadata(?)",
            [str(files)],
        ).fetchone()
    if (steps, rows) != (48186, 9248492):
        raise ValueError("Nombre de lots incohérent")
    scales = []
    for seed in (42, 73, 101):
        net, m = engine(True, f"colab-full-E7-{seed}")
        c = m["config"]
        if (c["tau"], c["batch"], c["lr"], c["epochs"]) != (180, 192, 0.001, 2):
            raise ValueError("Configuration AHSA différente")
        scales.append(math.exp(float(net.ahsa.global_log)))
    print(
        "Décroissance seule", decay_only(int(steps), 180, 0.001, 0.01), "bases E7 avant bornage", scales
    )


if __name__ == "__main__":
    verify_sessions()
    verify_bounds()
    check_scale()
