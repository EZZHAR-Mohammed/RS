"""E0 supervised controls with RecLab inputs. Adaptations for next-item ranking only."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..bridge import catalogue
from ..common import config, fingerprint, folder, read, root, save
from ..data.acquire import digest
from ..data.batches import Transitions, candidates
from ..evaluation.validation import by_user, panel_generators, summarize

MODELS = ("GRU4Rec", "SASRec")


class Ranker(nn.Module):
    """Same train-only semantic projection and history inputs as Interest, no Q or AHSA."""

    def __init__(self, cat, cfg: dict, kind: str):
        super().__init__()
        self.cat = cat
        self.length = cfg["long"]
        d = cfg["d"]
        self.categories = nn.Embedding(len(cat.names), 8, padding_idx=0)
        self.project = nn.Sequential(
            nn.Linear(cat.text.shape[1] + 25, d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.context = nn.Linear(3, d)
        self.start = nn.Parameter(torch.zeros(d))
        self.attention = kind == "SASRec"
        if self.attention:
            self.position = nn.Embedding(self.length + 1, d)
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d, 2, 2 * d, dropout=0.1, batch_first=True, norm_first=True
                    )
                    for _ in range(2)
                ]
            )
            self.norm = nn.LayerNorm(d)
        elif kind == "GRU4Rec":
            self.gru = nn.GRU(d, d, batch_first=True)
        else:
            raise ValueError("Architecture inconnue")

    def items(self, ids: Tensor) -> Tensor:
        cat = self.cat
        unique, back = torch.unique(ids, return_inverse=True)
        groups = (self.categories(cat.nodes[unique]) * cat.weights[unique, ..., None]).sum(-2).flatten(1)
        return self.project(torch.cat([cat.text[unique], groups, cat.duration[unique, None] / 5], -1))[
            back
        ]

    def sequence(self, state: dict) -> tuple[Tensor, Tensor]:
        h = state["hist"]
        lengths = (h != 0).sum(1)
        width = int(lengths.max())
        # Left-align valid tokens. The start token is always visible, even for a cold profile.
        indices = (torch.arange(width)[None, :] + self.length - lengths[:, None]) % self.length

        def gather(x):
            return x.gather(1, indices)

        pos = torch.arange(1, width + 1).expand(len(h), -1) / self.length
        context = torch.stack([gather(state["feedback"]), gather(state["elapsed"]).log1p() / 10, pos], -1)
        x = self.items(gather(h)) + self.context(context)
        x = torch.cat([self.start.expand(len(h), 1, -1), x], dim=1)
        if self.attention:
            seq = torch.arange(width + 1)
            x = x + self.position(seq)
            # Right padding is entirely in the future of the readout, with no all-masked rows.
            causal = seq[None, :] > seq[:, None]
            for layer in self.layers:
                x = layer(x, src_mask=causal)
            x = self.norm(x)
        else:
            x, _ = self.gru(x)
        return x, lengths

    def forward(self, state: dict, ids: Tensor) -> Tensor:
        x, lengths = self.sequence(state)
        z = x[torch.arange(len(lengths)), lengths]
        return (self.items(ids) * z[:, None, :]).sum(-1) / z.shape[1] ** 0.5


@torch.inference_mode()
def ranks(model: Ranker, ds: Transitions, width: int) -> tuple[dict, str]:
    model.eval()
    rng, ties = panel_generators()
    panels = hashlib.sha256()
    rows = []
    for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
        state = ds.state(idx)
        ids = candidates(model.cat.available, state["action"], width, rng)
        scores = model(state, ids)
        if not torch.isfinite(scores).all():
            raise ValueError("Score non fini")
        panels.update(ids.numpy().tobytes())
        priority = torch.rand(ids.shape, generator=ties)
        better = (scores > scores[:, :1]) | ((scores == scores[:, :1]) & (priority > priority[:, :1]))
        rows.append(better.sum(1) + 1)
    return dict(user=ds.x[:, 0].long().numpy(), rank=torch.cat(rows).numpy()), panels.hexdigest()


def fit(path: Path, kind: str, seed: int, cat, train: Transitions, val: Transitions, width: int) -> dict:
    cfg = train.cfg
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = Ranker(cat, cfg, kind)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    path.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    best = -1.0
    logs = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(train.n, generator=rng).split(cfg["batch"]):
            state = train.state(idx)
            ids = candidates(cat.available, state["action"], cfg["negatives"] + 1, rng)
            loss = F.cross_entropy(model(state, ids), torch.zeros(len(idx), dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(idx)
        a, panel = ranks(model, val, width)
        score = float(np.mean([r["NDCG@10"] for r in by_user(a).values()]))
        logs.append(dict(epoch=epoch, train_ce=total / train.n, val_ndcg10=score))
        if score > best:
            torch.save(model.state_dict(), path / "checkpoint_best.pt")
            best = score
        tmp = path / "last.tmp"
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch,
                best=best,
                rng=rng.get_state(),
                torch_rng=torch.get_rng_state(),
                config=cfg,
            ),
            tmp,
        )
        tmp.replace(path / "checkpoint_last.pt")
    weights = path / "checkpoint_best.pt"
    loaded = Ranker(cat, cfg, kind)
    loaded.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    a, sha = ranks(loaded, val, width)
    users = by_user(a)
    if panel != sha or np.mean([r["NDCG@10"] for r in users.values()]) != best:
        raise ValueError("Échec de la recharge du meilleur checkpoint")
    save(path / "users.json", users)
    with (path / "traces.jsonl").open("x", encoding="utf8") as f:
        for row, rank in zip(val.x, a["rank"], strict=True):
            f.write(
                json.dumps(
                    dict(user=int(row[0]), index=int(row[2]), item=int(row[1]) - 1, rank=int(rank))
                )
                + "\n"
            )
    return dict(
        model=kind,
        seed=seed,
        seconds=time.perf_counter() - started,
        logs=logs,
        panel_sha256=sha,
        parameters=sum(p.numel() for p in model.parameters()),
        best_sha256=digest(weights),
        checksums={n: digest(path / n) for n in ("users.json", "traces.jsonl", "checkpoint_last.pt")},
    )


def experiment(real: bool, output: str) -> None:
    data = root(real)
    settings = config("evaluation")
    cfg = config("data") | config("baseline") | config("ahsa_cql" if real else "smoke")
    cat = catalogue(real)
    train, val = [Transitions(data, k, cfg, cfg[k + "_limit"]) for k in ("train", "val")]
    width = min(settings["catalogue"], len(cat.available))
    seeds = settings["seeds"] if real else [42]
    panel = None
    baseline = None
    protocol = dict(
        split_hash=digest(data / "split_manifest.json"),
        feature_hash=digest(data / "feature_manifest.json"),
        sample_sha256=hashlib.sha256(val.x.numpy().tobytes()).hexdigest(),
        candidates=width,
        train_n=train.n,
        val_n=val.n,
        seeds=seeds,
        panel_seed=2026,
        tie_seed=2027,
        bootstrap=settings["bootstrap"],
    )
    if real:
        base = folder("pilot-main", "exports")
        ref = read(base / "manifest.json")
        p = ref["protocol"]
        if (
            ref["mode"] != "real"
            or ref["split"] != "val"
            or ref["protocol_hash"] != fingerprint(p)
            or any(p[k] != v for k, v in protocol.items())
            or p["config_hashes"]["E2"] != fingerprint(cfg)
            or ref["checksums"]["users.json"] != digest(base / "users.json")
        ):
            raise ValueError("Pilote de référence différent")
        panel = p["panel_sha256"]
        baseline = read(base / "users.json")
    target = folder(output, "sequential")
    target.mkdir(parents=True, exist_ok=False)
    series = {}
    checks = {}
    code = Path(__file__).resolve().parents[1]
    info = dict(
        version=1,
        mode=data.name,
        split="val",
        objective="sampled CE, best macro NDCG@10",
        protocol=protocol,
        config=cfg,
        config_hash=fingerprint(cfg),
        device="cpu",
        cpu=platform.processor(),
        torch=str(torch.__version__),
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        data_hash=read(data / "split_manifest.json")["data_hash"],
        train_sha256=hashlib.sha256(train.x.numpy().tobytes()).hexdigest(),
        sources={
            n: digest(code / n)
            for n in ("baselines/sequential.py", "evaluation/validation.py", "data/batches.py")
        },
    )
    for seed in seeds:
        for kind in MODELS:
            rid = f"{output}-{kind}-{seed}"
            path = target / rid
            metrics = fit(path, kind, seed, cat, train, val, width)
            if panel is None:
                panel = metrics["panel_sha256"]
            if panel != metrics["panel_sha256"]:
                raise ValueError("Panneaux incompatibles")
            save(path / "manifest.json", dict(**info, run_id=rid, **metrics))
            checks[rid] = digest(path / "manifest.json")
            users = read(path / "users.json")
            if baseline and users.keys() != baseline[str(seed)]["E2"].keys():
                raise ValueError("Profils incompatibles")
            for name in next(iter(users.values())):
                values = np.array([users[u][name] for u in sorted(users)])
                series.setdefault((kind, name), []).append(values)
                if baseline:
                    reference = [baseline[str(seed)]["E2"][u][name] for u in sorted(users)]
                    series.setdefault((kind, "delta_" + name), []).append(values - reference)
            print(rid, round(metrics["seconds"], 2), "s", metrics["logs"], flush=True)
    rows = [
        dict(model=kind, metric=name, **summarize(np.stack(values), settings["bootstrap"]))
        for (kind, name), values in series.items()
    ]
    save(target / "aggregate.json", rows)
    save(
        target / "manifest.json",
        dict(
            **info,
            reference="pilot-main" if real else None,
            panel_sha256=panel,
            runs=checks,
            aggregate_sha256=digest(target / "aggregate.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    experiment(args.real, args.output)
