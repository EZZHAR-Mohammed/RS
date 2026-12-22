"""Read one complete user partition at a time, including the full causal history."""

from pathlib import Path

import torch

from ..common import read
from ..data.acquire import digest
from ..data.batches import Transitions


class Split:
    def __init__(self, out: Path, split: str, cfg: dict):
        self.out, self.name, self.cfg = out, split, cfg
        self.hashes = {}
        self.data = None
        if cfg.get("stream"):
            if cfg[split + "_limit"]:
                raise ValueError("Un flux complet ne peut pas être tronqué")
            meta = read(out / "split_manifest.json")["split"][split]
            self.n, self.users = meta["n"], meta["users"]
            self.files = sorted((out / "transitions" / split).glob("*.parquet"))
            self.hashes = {p.name: digest(p) for p in self.files}
        else:
            self.data = Transitions(out, split, cfg, cfg[split + "_limit"])
            self.n, self.users = self.data.n, len(self.data.x[:, 0].unique())
            self.files = [None]

    def batches(self, seed: int, epoch: int, cursor: dict):
        fitting = self.name == "train"
        base = seed + (epoch if fitting else 100000)
        files = self.files
        if fitting and len(files) > 1:
            order = torch.randperm(len(files), generator=torch.Generator().manual_seed(base))
            files = [files[i] for i in order.tolist()]
        for k in range(cursor.get("part", 0), len(files)):
            ds = self.data or Transitions(self.out, self.name, self.cfg, 0, files[k])
            rng = torch.Generator().manual_seed(base + 1000003 * k)
            order = torch.randperm(ds.n, generator=rng) if fitting else torch.arange(ds.n)
            offset = 0
            if cursor.get("part") == k:
                offset = cursor["offset"]
                rng.set_state(cursor["sampler"])
            for idx in order[offset:].split(self.cfg["batch"]):
                if len(idx):
                    offset += len(idx)
                    yield ds, idx, rng, k, offset
