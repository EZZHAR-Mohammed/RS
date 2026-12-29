"""Count effective recovery-time bounds on past categories only, across all Big val events."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import folder, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import validation
from scripts import ablation_ranks as ranks


def active_nodes(nodes: torch.Tensor, history: torch.Tensor, size: int) -> torch.Tensor:
    """Unique previous categories per state, including parents, excluding padding."""
    x = nodes[history].flatten(1)
    active = torch.zeros((len(x), size), dtype=torch.bool).scatter_(1, x, True)
    active[:, 0] = False
    return active


def tally(tau: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    # Float32 exp(log(15)) is 15.00000095. Use a narrow relative tolerance.
    if not tau.isfinite().all() or (tau < 15).any() or (tau > 3600).any():
        raise ValueError("Temps de récupération invalide")
    low = tau.le(15 * (1 + 1e-6)) & mask
    high = tau.ge(3600 * (1 - 1e-6)) & mask
    n = mask.sum(1)
    k = low.sum(1)
    return np.array(
        [
            int(n.sum()),
            int(k.sum()),
            int(high.sum()),
            int((n > 0).sum()),
            int(((k == n) & (n > 0)).sum()),
        ],
        dtype=np.int64,
    )


@torch.inference_mode()
def run(dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    start = time.perf_counter()
    torch.set_num_threads(2)
    old, metas, nets = ranks.load_pairs()
    val = validation.validation_split(True, metas)
    cat = catalogue(True)
    cfg = val.cfg
    if (
        val.name != "val"
        or val.users != 6884
        or len(val.files) != 32
        or (cfg["short"], cfg["tau_min"], cfg["tau_max"]) != (20, 15, 3600)
    ):
        raise ValueError("Validation ou bornes inattendues")
    dest.mkdir(exist_ok=False, parents=True)
    save(
        dest / "protocol.json",
        dict(
            mode="real",
            split="val",
            users=val.users,
            events=val.n,
            scope="unique past nodes per state",
            window=20,
            rtol=1e-6,
            seeds=ranks.SEEDS,
            partitions=val.hashes,
            script=digest(Path(__file__)),
            torch=str(torch.__version__),
            source=old["protocol_hash"],
            checkpoints={m["run_id"]: m["best_sha256"] for m in metas if m["model"] in ("E6", "E7")},
        ),
    )
    total = 0
    h = hashlib.sha256()
    stats = {
        f"{seed}-{label}": np.zeros(5, dtype=np.int64) for seed in ranks.SEEDS for label in ("E6", "E7")
    }
    same = {seed: 0 for seed in ranks.SEEDS}
    for i, ds in enumerate(validation.partitioned(val), 1):
        h.update(ds.x.numpy().tobytes())
        for idx in torch.arange(ds.n).split(cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit(2)
            s = ds.state(idx)
            mask = active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names))
            for seed, group in nets.items():
                z = group["E7"].encoder.state(s)[0]
                values = [group[k].ahsa.taus(z) for k in ("E6", "E7")]
                for key, t in zip(("E6", "E7"), values, strict=True):
                    stats[f"{seed}-{key}"] += tally(t, mask)
                same[seed] += int((((values[0] == values[1]) | ~mask).all(1) & mask.any(1)).sum())
        total += ds.n
        if i % 4 == 0:
            print(i, total, round(time.perf_counter() - start, 1), flush=True)
    if total != val.n or h.hexdigest() != old["protocol"]["sample_sha256"]:
        raise ValueError("Événements non conformes")
    fields = ["entries", "floor", "ceiling", "states", "all_floor"]
    save(
        dest / "aggregate.json",
        dict(
            events=total,
            sample_sha256=h.hexdigest(),
            counts={k: dict(zip(fields, v.tolist(), strict=True)) for k, v in stats.items()},
            E6_E7_all_active_taus_identical=same,
        ),
    )
    save(
        dest / "manifest.json",
        dict(
            seconds=time.perf_counter() - start,
            checksums={f.name: digest(f) for f in sorted(dest.iterdir()) if f.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(folder(parser.parse_args().output, "exposure_probes"))
