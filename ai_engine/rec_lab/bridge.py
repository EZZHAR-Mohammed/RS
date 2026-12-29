"""Research inference boundary. Candidate selection never receives reward labels."""

import os
import time
from functools import lru_cache

import duckdb
import numpy as np
import torch

from .common import config, folder, root
from .data.batches import Catalogue
from .evaluation.protocol import checked
from .models.saturation import diversity
from .training.engine import load


@lru_cache(maxsize=2)
def catalogue(real: bool):
    torch.set_num_threads(1)
    return Catalogue(root(real))


@lru_cache(maxsize=8)
def _engine(real: bool, run_id: str, version: tuple):
    return load(run_id, catalogue(real), real)


def engine(real: bool, run_id: str):
    path = folder(run_id).resolve()
    return _engine(
        real,
        run_id,
        (
            path,
            (path / "manifest.json").stat().st_mtime_ns,
            (path / "checkpoint_best.pt").stat().st_mtime_ns,
        ),
    )


def support(real: bool, user_id: int, mode: str, seed: int) -> tuple:
    if mode == "replay" and real:
        lock, mask = checked()
        if user_id not in mask or str(seed) not in lock["paired"]:
            raise ValueError("Profil ou graine hors protocole")
        rng = np.random.default_rng([seed, user_id])
        return tuple(map(int, rng.permutation(mask[user_id]) + 1))
    return _support(real, user_id, mode, seed)


@lru_cache(maxsize=64)
def _support(real: bool, user_id: int, mode: str, seed: int) -> tuple:
    cat = catalogue(real)
    if mode == "replay":
        with duckdb.connect(config={"threads": 1, "memory_limit": "96MB"}) as db:
            path = root(real) / "interactions/small_eval/part.parquet"
            ids = db.execute(
                "select video_id from read_parquet(?) where user_id=? order by 1", [str(path), user_id]
            ).fetchnumpy()["video_id"]
        available = np.intersect1d(ids + 1, cat.available.numpy())
    elif mode == "contextual":
        available = cat.available.numpy()
    else:
        raise ValueError("Simulateur inconnu")
    rng = np.random.default_rng([seed, user_id])
    return tuple(map(int, rng.permutation(available)[: config("evaluation")["catalogue"]]))


def observed(real: bool, user_id: int) -> dict:
    ids = checked()[1][user_id] if real else ()
    return _observed(real, user_id, ids)


@lru_cache(maxsize=32)
def _observed(real: bool, user_id: int, ids: tuple) -> dict:
    with duckdb.connect(config={"threads": 1, "memory_limit": "96MB"}) as db:
        path = root(real) / "interactions/small_eval/part.parquet"
        sql = "select video_id,watch_ratio,normalized from read_parquet(?) where user_id=?"
        params = [str(path), user_id]
        if real:
            sql += " and video_id in (select unnest(?))"
            params.append(list(ids))
        rows = db.execute(sql, params).fetchall()
    return {i: (raw, norm) for i, raw, norm in rows}


def state(history: list[dict]) -> dict:
    items = history[-100:]
    padding = [0] * (100 - len(items))
    elapsed = np.cumsum([x["elapsed_seconds"] for x in reversed(items)])[::-1].tolist()
    return dict(
        hist=torch.tensor([padding + [x["video_id"] + 1 for x in items]], dtype=torch.long),
        feedback=torch.tensor([padding + [x["normalized"] for x in items]], dtype=torch.float32),
        elapsed=torch.tensor([padding + elapsed], dtype=torch.float32),
        step=torch.tensor([float(len(history))]),
    )


@torch.inference_mode()
def decide(
    real: bool, run_id: str, user_id: int, history: list[dict], seed: int, mode: str,
    *, judge_run: str | None = None,
) -> dict | None:
    if len(history) >= 20:
        return None
    if real and mode == "replay":
        lock, _ = checked()
        group = lock["paired"].get(str(seed), {})
        if run_id != "popularity":
            rid = run_id.removeprefix("greedy:")
            if (
                rid not in group.values()
                or (run_id.startswith("greedy:") and rid != group["E2"])
                or engine(real, rid)[1]["best_sha256"] != lock["checkpoints"][rid]
            ):
                raise ValueError("Politique hors protocole")
    cat = catalogue(real)
    chosen = {x["video_id"] + 1 for x in history}
    valid = [i for i in support(real, user_id, mode, seed) if i not in chosen]
    if not valid:
        return None
    ids = torch.tensor([valid])
    s = state(history)
    start = time.perf_counter()
    pop = run_id == "popularity"
    greedy = run_id.startswith("greedy:")
    exposure = []
    full = False
    if pop:
        scores = cat.pop[ids].float()
    else:
        net, m = engine(real, run_id.removeprefix("greedy:"))
        z, e, gate, logits, _ = net.encoder(s, ids)
        p0 = logits.sigmoid()
        full = m["model"] in ("E4", "E5", "E6", "E7", "E8") and not greedy
        if full:
            pred, pen, pre, tau, b, contrib = net.ahsa(s, ids, z, e, logits)
        else:
            pred = p0
            pre = torch.zeros((*ids.shape, 3))
        scores = pred if greedy else net.critic(z, e, pre)
        bonus = diversity(cat, s, ids, p0)
    rank = scores[0].argsort(descending=True, stable=True).tolist()
    j = rank[0]
    i = valid[j]
    latency = 1000 * (time.perf_counter() - start)
    if full:
        for k in range(3):
            nodes = [cat.names[x][-1] for x in cat.nodes[i, k].tolist() if x]
            if nodes and (m["model"] != "E4" or k == 0):
                exposure.append(
                    dict(
                        level=k + 1,
                        category=" / ".join(nodes),
                        exposure=pre[0, j, k].item(),
                        tau_seconds=tau[0, j, k].item(),
                        coefficient=b[0, j, k].item(),
                        contribution=contrib[0, j, k].item(),
                    )
                )
    # Evaluate only after the policy has committed. No actual future timestamps.
    item = cat.items[i - 1]
    if mode == "replay":
        raw, norm = observed(real, user_id)[i - 1]
        source = "observed"
    else:
        judge_key = judge_run or os.getenv(
            "JUDGE_RUN_REAL" if real else "JUDGE_RUN", "pilot-E2-42" if real else "demo-cql"
        )
        judge = engine(real, judge_key)[0].judge
        norm = judge(s, torch.tensor([[i]])).item()
        raw = None
        source = "predicted"
    duration = item["duration_ms"] / 1000
    gap = config("evaluation")["gap_seconds"]
    return dict(
        video_id=i - 1,
        title=item["title"],
        category_paths=cat.paths[i],
        watch_ratio=raw,
        judge_run=judge_key if source == "predicted" else None,
        normalized=norm,
        source=source,
        q=None if pop or greedy else scores[0, j].item(),
        predicted_watch=None if pop else pred[0, j].item(),
        diversity=None if pop else bonus[0, j].item(),
        saturation=None if not full else pen[0, j].item(),
        exposure=exposure,
        gate=None if pop else gate.item(),
        alternatives=[dict(video_id=valid[k] - 1, score=scores[0, k].item()) for k in rank[1:4]],
        elapsed_seconds=float(duration * (norm if raw is None else raw) + gap),
        latency_ms=latency,
        candidates=len(valid),
    )
