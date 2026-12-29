"""Warm simulation diagnostic. Does excluding only the last exposure shift repeats to lag two?"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue, engine
from ai_engine.rec_lab.common import folder, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.context_summary import average, check_trace, paired, session_metrics
from ai_engine.rec_lab.evaluation.contextual import FIELDS, initial, rollout
from scripts import exposure_levels
from scripts.context_rollout_probe import check_inputs

KEYS = ("repeat_level_1", "lag_2", "lag_3", "recent_root", "ILD", "watch_normalized", "ahsa_f")


class SkipLatest:
    """Only Q receives the alternative exposure. The diagnostic F stays unchanged."""

    def __init__(self, net):
        self.encoder = net.encoder
        self.critic = net.critic
        self.head = net.ahsa

    def ahsa(self, s, ids, z, e, logits):
        f = self.head(s, ids, z, e, logits)[1]
        return None, f, exposure_levels.without_last(self.head, s, ids, z)


def lagged(roots: np.ndarray, video: np.ndarray, k: int) -> np.ndarray:
    """Fraction of known root pairs with at least one overlap exactly k steps apart."""
    if not 0 < k < video.shape[1]:
        raise ValueError("Distance invalide")
    x = roots[video + 1]
    a, b = x[:, :-k], x[:, k:]
    return average((a * b).any(-1), a.any(-1) & b.any(-1))


@torch.inference_mode()
def run(dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    source = folder("colab-v1", "contextual")
    p = check_inputs(source)
    torch.set_num_threads(p["threads"])
    cat = catalogue(True)
    duration = np.array([(item["duration_ms"] or 0) / 1000 for item in cat.items])
    with np.load(source / "profiles.npz", allow_pickle=False) as f:
        users = f["users"]
        start = initial({k: f[k] for k in ("hist", "feedback", "elapsed")}, "warm")
    if p["users"] != 6884 or len(users) != p["users"] or p["gap_seconds"] != 2:
        raise ValueError("Référence Big incompatible")
    dest.mkdir(exist_ok=False, parents=True)
    save(
        dest / "protocol.json",
        dict(
            mode="real",
            scenario="warm",
            scope="E7_no_latest_exposure_in_Q",
            feedback="predicted",
            source=digest(source / "manifest.json"),
            script=digest(Path(__file__)),
            intervention=digest(Path(exposure_levels.__file__)),
            seeds=p["seeds"],
            users=p["users"],
            bootstrap=p["bootstrap"],
            torch=str(torch.__version__),
            checkpoints=p["checkpoints"],
        ),
    )
    measures = {}
    for seed in p["seeds"]:
        nets = {}
        original = {}
        panels = None
        for label in ("E2", "E7"):
            rid = p["pairs"][str(seed)][label]
            net, m = engine(True, rid)
            if m["model"] != label or m["seed"] != seed or p["checkpoints"][rid] != m["best_sha256"]:
                raise ValueError("Poids incompatibles")
            nets[label] = net
            with np.load(source / f"{seed}-warm-{label}.npz", allow_pickle=False) as f:
                if panels is not None and not np.array_equal(f["panels"], panels):
                    raise ValueError("Panneaux différents")
                panels = f["panels"]
                original[label] = {k: f[k] for k in FIELDS}
        chunks = []
        alt = SkipLatest(nets["E7"])
        for i in range(0, len(users), p["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            part = slice(i, i + p["batch"])
            chunks.append(
                rollout(
                    cat,
                    nets["E2"],
                    alt,
                    "E7",
                    torch.from_numpy(panels[part] + 1),
                    {k: v[part] for k, v in start.items()},
                    p["horizon"],
                    p["gap_seconds"],
                )
            )
        probe = {k: np.concatenate([x[k] for x in chunks]) for k in FIELDS}
        np.savez_compressed(dest / f"{seed}.npz", **probe)
        for label, trace in dict(original, probe=probe).items():
            check_trace(trace, panels, start["hist"].numpy(), duration, p["gap_seconds"])
            scores = session_metrics(cat.nodes.numpy(), cat.roots.numpy(), trace)
            for lag in (1, 2, 3):
                x = lagged(cat.roots.numpy(), trace["video_id"], lag)
                if lag == 1:
                    np.testing.assert_allclose(x, scores["repeat_level_1"], atol=1e-12)
                else:
                    scores[f"lag_{lag}"] = x
            for key in KEYS:
                measures.setdefault(f"{label}-{key}", []).append(scores[key])
        print(seed, round(time.perf_counter() - started, 1), flush=True)
    arrays = {k: np.stack(v) for k, v in measures.items()}
    np.savez_compressed(dest / "profiles.npz", users=users, **arrays)
    stats = {}
    for key in KEYS:
        a, b, x = (arrays[f"{label}-{key}"] for label in ("E2", "E7", "probe"))
        cases = dict(E2=a, E7=b, probe=x, vs_E2=x - a, vs_E7=x - b)
        stats[key] = {name: paired(values, p["bootstrap"]) for name, values in cases.items()}
    save(dest / "aggregate.json", stats)
    save(
        dest / "manifest.json",
        dict(
            seconds=time.perf_counter() - started,
            decisions=len(users) * 3 * 20,
            checksums={f.name: digest(f) for f in sorted(dest.iterdir()) if f.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(folder(parser.parse_args().output, "exposure_probes"))
