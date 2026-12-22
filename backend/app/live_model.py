"""Experimental transfer using local clip IDs and the frozen train-only vocabulary."""

import csv
import logging
import math
from functools import lru_cache

from .artifacts import checksum, manifest, read
from .config import ART, DATA, MEDIA, REAL, ROOT

RUN = "pilot-E7-42"
SOURCES = ROOT / "configs" / "films.json"
LOG = logging.getLogger(__name__)


@lru_cache(1)
def sources():
    return {r["id"]: r for r in read(SOURCES)} if SOURCES.exists() else {}


def check_cold_start():
    m = manifest(RUN)
    report = ART / "exports" / "pilot-main"
    meta = read(report / "manifest.json")
    if (
        m["model"] != "E7"
        or meta["mode"] != "real"
        or meta["split"] != "val"
        or meta["checkpoints"].get(RUN) != m["best_sha256"]
        or meta["checksums"]["validation.json"] != checksum(report / "validation.json")
    ):
        raise ValueError("Validation incompatible")
    cold = read(report / "validation.json")[str(m["seed"])]["E7"]["new_item"]
    if not cold["n"] or not 0 <= cold["error"]["mae"] <= cold["base"]["mae"] <= 1:
        raise ValueError("Critère exploratoire de démarrage à froid non satisfait")
    return m, cold


class LiveModel:
    def __init__(self):
        import numpy as np
        import torch

        from ai_engine.rec_lab.data.batches import Catalogue
        from ai_engine.rec_lab.training.engine import load

        m, self.cold = check_cold_start()
        torch.set_num_threads(1)
        storage = ART / "live"
        meta = read(storage / "manifest.json")
        catalog = MEDIA / "films.csv"
        if (
            meta["version"] != "live-v1"
            or meta["source"] != checksum(SOURCES)
            or meta["catalogue"] != checksum(catalog)
            or meta["text"]["sha256"] != checksum(storage / "titles.npy")
            or any(meta["text"][key] != m["encoder"][key] for key in ("model", "revision", "files"))
        ):
            raise ValueError("Encodeur ou catalogue incompatible")
        with catalog.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        keys = [row["id"] for row in rows]
        if keys != list(sources()):
            raise ValueError("Ordre des extraits incorrect")
        self.index = {key: i + 1 for i, key in enumerate(keys)}
        self.hashes = {row["id"]: row["sha256"] for row in rows}
        self.ms = {row["id"]: int(row["duration_ms"]) for row in rows}
        # A private instance ensures Research indices can never select Live videos.
        cat = Catalogue(DATA)
        self.net, _ = load(RUN, cat, True)
        self.cfg = m["config"]
        self.q95 = cat.meta["q95"]
        features = np.load(storage / "titles.npy", allow_pickle=False)
        if features.shape != (len(keys), cat.text.size(1)) or not np.isfinite(features).all():
            raise ValueError("Vecteurs Live incorrects")
        cat.text = torch.from_numpy(np.pad(features, ((1, 0), (0, 0))))
        cat.items = rows
        cat.duration = torch.tensor([0.0] + [math.log1p(self.ms[key] / 1000) for key in keys])
        vocab = {tuple(int(x.split("·")[0]) for x in path): i for i, path in enumerate(cat.names)}
        cat.nodes = torch.zeros((len(keys) + 1, 3, 1), dtype=torch.long)
        for key, idx in self.index.items():
            path = tuple(sources()[key]["mapping"])
            for k in range(len(path)):
                cat.nodes[idx, k, 0] = vocab.get(path[: k + 1], 0)
        cat.weights = (cat.nodes > 0).float()
        del self.net.encoder.cache
        self.net.encoder.freeze()

    def matches(self, item: dict) -> bool:
        key = item["id"]
        src = sources().get(key)
        return bool(
            src
            and self.hashes.get(key) == item["sha256"]
            and self.ms.get(key) == item["duration_ms"]
            and src["title"] == item["title"]
            and src["category_paths"] == item["category_paths"]
        )

    def predict(self, items, past, at):
        import torch

        if any(x["id"] not in self.index for x in past + items):
            raise ValueError("Clip inconnu")
        cat = self.net.encoder.cat
        if any(cat.nodes[self.index[x["id"]], 0, 0] == 0 for x in items):
            raise ValueError("Thème absent du vocabulaire")
        history = past[-self.cfg["long"] :]
        padding = [0] * (self.cfg["long"] - len(history))
        normalized = []
        for x in history:
            bucket = sum(self.ms[x["id"]] >= t for t in self.cfg["duration_ms"])
            normalized.append(min(1.0, x["watch_ratio"] / self.q95[bucket]))
        s = dict(
            hist=torch.tensor([padding + [self.index[x["id"]] for x in history]], dtype=torch.long),
            elapsed=torch.tensor(
                [padding + [max(0.0, (at - x["selected_at"]).total_seconds()) for x in history]],
                dtype=torch.float32,
            ),
            feedback=torch.tensor([padding + normalized], dtype=torch.float32),
            step=torch.tensor([float(len(past))]),
        )
        ids = torch.tensor([[self.index[x["id"]] for x in items]])
        with torch.inference_mode():
            z, e, gate, logits, _ = self.net.encoder(s, ids)
            p, pen, pre, tau, sens, contrib = self.net.ahsa(s, ids, z, e, logits)
            q = self.net.critic(z, e, pre)
            if not all(torch.isfinite(t).all() for t in (q, p, pen, pre, tau, sens, contrib, gate)):
                raise ValueError("Score non fini")
            out = {}
            for j, x in enumerate(items):
                trace = []
                for k, node in enumerate(cat.nodes[ids[0, j], :, 0].tolist()):
                    if node:
                        trace.append(
                            dict(
                                level=str(k + 1),
                                category=cat.names[node][-1],
                                exposure=float(pre[0, j, k]),
                                tau_seconds=float(tau[0, j, k]),
                                coefficient=float(sens[0, j, k]),
                                contribution=float(contrib[0, j, k]),
                            )
                        )
                out[x["id"]] = dict(
                    q=float(q[0, j]),
                    prediction=float(p[0, j]),
                    penalty=float(pen[0, j]),
                    gate=float(gate[0]) if past else None,
                    exposure=trace,
                    ood=True,
                )
            return out


@lru_cache(1)
def ready():
    if REAL:
        try:
            return LiveModel()
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError):
            LOG.warning("Transfert Live indisponible, classement thématique activé", exc_info=True)
    return None
