"""Build a bounded pilot in RAM from ordered Parquet batches. IDs +1, 0 = padding."""

import json
from pathlib import Path

import duckdb
import numpy as np
import torch
from torch import Tensor

from ..common import read
from .acquire import digest
from .prepare import read_items


class Catalogue:
    def __init__(self, out: Path):
        self.meta = read(out / "feature_manifest.json")
        for name, expected in [
            ("items.parquet", self.meta["items"]),
            ("text.npy", self.meta["text"]["sha256"]),
        ]:
            if digest(out / name) != expected:
                raise ValueError(f"Incompatible: {name}")
        items = read_items(out)
        assert [r["video_id"] for r in items] == list(range(len(items)))
        self.items = items
        self.paths = [[]] + [json.loads(r["category_paths"]) for r in items]
        self.pop = torch.tensor([0] + [r["popularity"] for r in items])
        self.available = torch.where(self.pop > 0)[0]
        self.text = torch.from_numpy(np.pad(np.load(out / "text.npy"), ((1, 0), (0, 0))))
        self.duration = torch.tensor(
            [0.0] + [np.log1p((r["duration_ms"] or 0) / 1000) for r in items], dtype=torch.float32
        )
        # IMPORTANT: use the train vocabulary even when building held-out item features.
        vocab = {(): 0}
        for i in self.available.tolist():
            for p in self.paths[i]:
                for k in range(len(p)):
                    vocab.setdefault(tuple(p[: k + 1]), len(vocab))
        self.names = list(vocab)
        self.parents = torch.tensor(
            [[vocab.get(p[: k + 1], 0) if k < len(p) else 0 for k in range(3)] for p in vocab]
        )
        width = max(1, max(map(len, self.paths)))
        nodes = np.zeros((len(items) + 1, 3, width), dtype=np.int64)
        counts = np.zeros(len(vocab))
        support = self.pop.tolist()
        for i, ps in enumerate(self.paths):
            for k in range(3):
                ids = sorted(
                    {vocab[tuple(p[: k + 1])] for p in ps if k < len(p) and tuple(p[: k + 1]) in vocab}
                )
                nodes[i, k, : len(ids)] = ids
                counts[ids] += support[i]
        nodes = nodes[:, :, : max(1, int((nodes > 0).sum(-1).max()))]
        self.nodes = torch.from_numpy(nodes.copy())
        self.weights = (self.nodes > 0).float()
        self.weights /= self.weights.sum(-1, keepdim=True).clamp_min(1)
        self.support = torch.tensor(counts, dtype=torch.float32)
        self.roots = torch.stack(
            [(self.nodes[:, 0] == i).any(-1) for i, p in enumerate(vocab) if len(p) == 1], 1
        ).float()


class Transitions:
    def __init__(self, out: Path, split: str, cfg: dict, limit: int, part: Path | None = None):
        self.cfg = cfg
        parts = []
        cols = [
            "user_id",
            "video_id",
            "idx",
            "ts",
            "normalized",
            "step",
            "history_start",
            "terminal",
            "watch_ratio",
        ]
        n = 0
        sources = [part] if part else sorted((out / "transitions" / split).glob("*.parquet"))
        # Bound pilot dominance by long sessions. Interleave profiles across shards.
        if out.name == "real" and limit and limit <= 100000:
            cache = out / "pilots" / f"{split}_{limit}_{digest(out / 'split_manifest.json')[:12]}.parquet"
            cache.parent.mkdir(exist_ok=True)
            if not cache.exists():
                with duckdb.connect(config={"threads": 1, "memory_limit": "128MB"}) as db:
                    cap = 100 if split == "train" else 20
                    sql = (
                        "select "
                        + ",".join(cols)
                        + " from read_parquet(?) where idx<? order by hash(user_id,2026),user_id,idx limit ?"
                    )
                    db.sql(sql, params=[list(map(str, sources)), cap, limit]).write_parquet(str(cache))
            sources = [cache]
        for file in sources:
            with duckdb.connect(config={"threads": 1}) as db:
                batch = db.execute(
                    "select " + ",".join(cols) + " from read_parquet(?) limit ?",
                    [str(file), limit - n if limit else 2147483647],
                ).fetchnumpy()
                parts.append(np.column_stack([batch[col] for col in cols]))
                n += len(parts[-1])
            if limit and n >= limit:
                break
        rows = parts[0] if len(parts) == 1 else np.concatenate(parts)
        if limit:
            rows = rows[:limit]
        rows[-1, 7] = 1
        rows[:-1, 7] = np.maximum(rows[:-1, 7], rows[:-1, 0] != rows[1:, 0])
        self.x = torch.from_numpy(rows)
        self.n = len(self.x)
        self.x[:, 1] += 1
        # Guard against any change in the Parquet writer's order.
        active = ~self.x[:-1, 7].bool()
        assert (self.x[:-1, 0][active] == self.x[1:, 0][active]).all()
        assert (self.x[:-1, 2][active] + 1 == self.x[1:, 2][active]).all()

    def state(self, idx: Tensor) -> dict[str, Tensor]:
        now = self.x[idx]
        length = self.cfg["long"]
        distance = torch.arange(length, 0, -1)
        loc = idx[:, None] - distance
        valid = (distance <= ((now[:, 2] - now[:, 6])[:, None])) & (loc >= 0)
        past = self.x[loc.clamp_min(0)]
        elapsed = (now[:, None, 3] - past[:, :, 3]).float()
        assert (elapsed[valid] > 0).all() and (
            past[:, :, 0][valid] == now[:, None, 0].expand_as(valid)[valid]
        ).all()
        return dict(
            hist=past[:, :, 1].long() * valid,
            feedback=past[:, :, 4].float() * valid,
            elapsed=elapsed * valid,
            step=now[:, 5].float(),
            action=now[:, 1].long(),
            y=now[:, 4].float(),
            terminal=now[:, 7].bool(),
        )


def candidates(
    available: Tensor, actions: Tensor, count: int, generator: torch.Generator, logged: bool = True
) -> Tensor:
    """Uniform sample without replacement. Only the optimization set forces the logged action."""
    size = min(count, len(available))
    if size < 1:
        raise ValueError("Catalogue vide")
    # Independent random offset and non-repeating circular panel in a shuffled catalogue.
    pool = available[torch.randperm(len(available), generator=generator)]
    offset = torch.randint(len(pool), (len(actions), 1), generator=generator)
    ids = pool[(offset + torch.arange(size)) % len(pool)]
    if logged:
        match = ids == actions[:, None]
        ids = torch.where(match, ids[:, 0:1], ids)
        ids[:, 0] = actions
    return ids
