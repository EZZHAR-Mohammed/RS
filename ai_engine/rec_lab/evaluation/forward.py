"""Measure an actual forward pass on Big validation without saving any user or item IDs."""

import time
from pathlib import Path

import numpy as np
import torch

from ..bridge import catalogue, engine
from ..common import config, folder, read, save
from ..data.acquire import digest
from ..data.batches import candidates
from .validation import partitioned, validation_split


@torch.inference_mode()
def inspect_run(real: bool, rid: str, repeats: int = 40) -> dict:
    start = time.perf_counter()
    net, m = engine(real, rid)
    load_ms = (time.perf_counter() - start) * 1000
    cat = catalogue(real)
    ds = next(partitioned(validation_split(real, [m])))
    idx = torch.tensor([min(1, ds.n - 1)])
    state = ds.state(idx)
    ids = candidates(
        cat.available,
        state["action"],
        config("evaluation")["catalogue"],
        torch.Generator().manual_seed(2026),
    )
    use_exposure = m["model"] in {"E4", "E5", "E6", "E7", "E8"}
    lat = []
    for _ in range(repeats + 1):
        start = time.perf_counter()
        z, e, gate, h, _ = net.encoder(state, ids)
        if use_exposure:
            p, f, pre, tau, _, effects = net.ahsa(state, ids, z, e, h)
        else:
            p = h.sigmoid()
            pre = torch.zeros((*ids.shape, 3))
        q = net.critic(z, e, pre)
        lat.append((time.perf_counter() - start) * 1000)
    tensors = {
        "history": state["hist"],
        "candidates": ids,
        "items": e,
        "state": z,
        "gate": gate,
        "watch": p,
        "q": q,
    }
    if use_exposure:
        tensors.update(exposure=pre, tau=tau, effects=effects, penalty=f)
    if not all(torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("Tenseur non fini")
    return dict(
        mode=m["mode"],
        split="val",
        run_id=rid,
        checkpoint=m["best_sha256"],
        split_hash=m["split_hash"],
        inspector=digest(Path(__file__)),
        checkpoint_bytes=(folder(rid) / "checkpoint_best.pt").stat().st_size,
        shapes={k: list(x.shape) for k, x in tensors.items()},
        repeats=repeats,
        load_or_cache_ms=load_ms,
        first_ms=lat[0],
        p50_ms=float(np.percentile(lat[1:], 50)),
        p95_ms=float(np.percentile(lat[1:], 95)),
    )


def record(real: bool, runs: list[str]) -> None:
    for rid in runs:
        path = folder(rid, "forwards") / "summary.json"
        if path.exists():
            old = read(path)
            m = engine(real, rid)[1]
            if (
                old["checkpoint"] != m["best_sha256"]
                or old["inspector"] != digest(Path(__file__))
                or old["split_hash"] != m["split_hash"]
            ):
                raise ValueError("Ancienne mesure incompatible, préserver la version précédente")
            continue
        summary = inspect_run(real, rid)
        save(path, summary)
        print(
            rid,
            summary["shapes"]["q"],
            "p50",
            round(summary["p50_ms"], 3),
            "p95",
            round(summary["p95_ms"], 3),
        )
