"""CPU training with validation-only selection and restartable full-data streaming."""

import json
import platform
import statistics
import time
from pathlib import Path

import duckdb
import psutil
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from ..common import config, fingerprint, folder, read, root, save
from ..data.acquire import digest
from ..data.batches import Catalogue, candidates
from ..models.cql import Critic, features, loss
from ..models.encoder import ContextJudge, Interest
from ..models.saturation import AHSA, diversity
from ..reward import shaped
from .stream import Split


def setup(seed: int) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def networks(cat, cfg, model):
    return nn.ModuleDict(
        dict(
            encoder=Interest(cat, cfg),
            judge=ContextJudge(cat),
            ahsa=AHSA(cat, cfg, model),
            critic=Critic(cfg["d"]),
        )
    )


def objective(stage, net, target, ds, idx, rng, cfg, model):
    enc, head, q = net.encoder, net.ahsa, net.critic
    cat = enc.cat
    s = ds.state(idx)
    y = s["y"]
    zeros = torch.zeros(len(y), dtype=torch.long)
    ids = candidates(cat.available, s["action"], cfg["negatives"] + 1, rng)
    if stage == "pretrain":
        _, _, _, logits, rank = enc(s, ids)
        return F.cross_entropy(rank, zeros) + F.smooth_l1_loss(logits[:, 0].sigmoid(), y), {}
    if stage == "judge":
        pred = net.judge(s, ids[:, :1])[:, 0]
        return F.mse_loss(pred, y), {"mae": (pred - y).abs().mean().item()}
    if stage == "ahsa":
        z, e, _, logits, _ = enc(s, ids[:, :1])
        pred = head(s, ids[:, :1], z, e, logits)[0][:, 0]
        reg = cfg["shrinkage"] * head.shrink() if model in ("E7", "E8") else 0.0
        return F.mse_loss(pred, y) + reg, {
            "mae": (pred - y).abs().mean().item(),
            "base_mae": (logits[:, 0].sigmoid() - y).abs().mean().item(),
            "bias": (pred - y).mean().item(),
        }
    with torch.no_grad():
        args, pen, p0 = features(enc, head, s, ids, model)
        bonus = diversity(cat, s, ids, p0) if model not in ("E1", "E2") else torch.zeros_like(p0)
        r = shaped(y, bonus[:, 0], pen[:, 0], model, cfg)
        nxt = ds.state(torch.where(s["terminal"], idx, idx + 1))
        future_ids = candidates(cat.available, s["action"], cfg["negatives"] + 1, rng, logged=False)
        future = features(enc, head, nxt, future_ids, model)[0]
        online = q(*future)
        frozen = target(*future)
    value = q(*args)
    total, td, cons = loss(
        value,
        zeros,
        ids > 0,
        r,
        s["terminal"],
        online,
        frozen,
        future_ids > 0,
        cfg["gamma"],
        cfg["alpha"],
    )
    return total, dict(td=td.item(), cql=cons.item())


def store_weights(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def load(run_id: str, cat: Catalogue, real: bool):
    p = folder(run_id)
    m = read(p / "manifest.json")
    out = root(real)
    if (
        m["version"] != 1
        or m["mode"] != out.name
        or m["feature_hash"] != digest(out / "feature_manifest.json")
        or m["split_hash"] != digest(out / "split_manifest.json")
        or m["best_sha256"] != digest(p / "checkpoint_best.pt")
        or m["config_hash"] != fingerprint(m["config"])
        or m["run_id"] != run_id
    ):
        raise ValueError("Checkpoint incompatible avec les données ou le contrat")
    net = networks(cat, m["config"], m["model"])
    net.load_state_dict(torch.load(p / "checkpoint_best.pt", map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False)
    net.encoder.freeze()
    return net, m


def train(
    real: bool, model: str, seed: int, run_id: str, resume: bool = False, preset: str | None = None
) -> None:
    start = time.perf_counter()
    setup(seed)
    path = folder(run_id)
    out = root(real)
    path.mkdir(exist_ok=True, parents=True)
    if (path / "manifest.json").exists() or ((path / "config.yaml").exists() and not resume):
        raise FileExistsError("Répertoire de run déjà utilisé")
    cfg = config("data") | config("baseline") | config(preset or ("ahsa_cql" if real else "smoke"))
    if model == "E1":
        cfg["alpha"] = 0.0
    cat = Catalogue(out)
    training = Split(out, "train", cfg)
    validation = Split(out, "val", cfg)
    net = networks(cat, cfg, model)
    target = Critic(cfg["d"])
    target.load_state_dict(net.critic.state_dict())
    target.requires_grad_(False)
    files = Path(__file__).resolve().parents[1]
    hashes = {
        f.relative_to(files).as_posix(): digest(f)
        for f in sorted(files.rglob("*.py"))
        if f.relative_to(files).parts[0] in {"training", "models", "data", "reward.py", "common.py"}
    }
    signature = dict(
        run_id=run_id,
        version=1,
        config_hash=fingerprint(cfg),
        seed=seed,
        mode=out.name,
        model=model,
        data_hash=read(out / "split_manifest.json")["data_hash"],
        split_hash=digest(out / "split_manifest.json"),
        feature_hash=digest(out / "feature_manifest.json"),
        code_hash=fingerprint(hashes),
        partitions={"train": training.hashes, "val": validation.hashes},
    )
    if not resume:
        (path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    stages = (
        ["pretrain", "judge"] + (["ahsa"] if model in ("E4", "E5", "E6", "E7", "E8") else []) + ["cql"]
    )
    modules = dict(pretrain=net.encoder, judge=net.judge, ahsa=net.ahsa, cql=net.critic)
    ck = path / "checkpoint_last.pt"
    info = None
    log = path / "logs.jsonl"
    if resume:
        info = torch.load(ck, map_location="cpu", weights_only=True)
        if (
            info["signature"] != signature
            or yaml.safe_load((path / "config.yaml").read_text(encoding="utf8")) != cfg
        ):
            raise ValueError("Reprise incompatible")
        # An interruption during validation may leave an extra training row.
        lines = log.read_text(encoding="utf8").splitlines(keepends=True) if log.exists() else []
        if [json.loads(x)["step"] for x in lines[: info["step"]]] != list(range(1, info["step"] + 1)):
            raise ValueError("Journal incomplet avant le point de reprise")
        if len(lines) > info["step"]:
            with (path / f"interrupted-{time.time_ns()}.jsonl").open("x", encoding="utf8") as f:
                f.writelines(lines[info["step"] :])
            tmp = log.with_suffix(".tmp")
            tmp.write_text("".join(lines[: info["step"]]), encoding="utf8")
            tmp.replace(log)
        net.load_state_dict(info["net"])
        target.load_state_dict(info["target"])
        torch.set_rng_state(info["rng"])
        start -= info["seconds"]
        (path / "cancel.flag").unlink(missing_ok=True)
    step = 0 if not info else info["step"]
    cursor = info.get("partial", {}) if info else {}

    def checkpoint(completed, partial):
        store_weights(
            ck,
            dict(
                signature=signature,
                net=net.state_dict(),
                target=target.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=torch.get_rng_state(),
                phase=phase,
                epoch=completed,
                step=step,
                best=best,
                stale=stale,
                seconds=time.perf_counter() - start,
                partial=partial,
            ),
        )

    for phase, stage in enumerate(stages):
        if info and phase < info["phase"]:
            continue
        module = modules[stage]
        net.eval().requires_grad_(False)
        if phase > 0 and not hasattr(net.encoder, "cache"):
            net.encoder.freeze()
        module.requires_grad_(True)
        optimizer = torch.optim.AdamW(module.parameters(), lr=cfg["q_lr" if stage == "cql" else "lr"])
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.95)
        best = float("inf")
        stale = 0
        first = 0
        if info and phase == info["phase"]:
            optimizer.load_state_dict(info["optimizer"])
            scheduler.load_state_dict(info["scheduler"])
            best = info["best"]
            first = info["epoch"] + 1
            stale = info["stale"]
        for epoch in range(first, cfg["epochs"]):
            if stale >= cfg["patience"]:
                break
            for split, data in [("train", training), ("val", validation)]:
                if cursor and cursor["split"] == "val" and split == "train":
                    continue
                fitting = split == "train"
                module.train(fitting)
                sums = cursor.get("sums", {})
                times = cursor.get("times", [])
                seen = cursor.get("seen", 0)
                t0 = time.perf_counter() - cursor.get("elapsed", 0)
                if cfg.get("stream") and not ck.exists():
                    checkpoint(epoch - 1, {})
                for batch, (ds, idx, rng, part, offset) in enumerate(data.batches(seed, epoch, cursor)):
                    batch_start = time.perf_counter()
                    if (path / "cancel.flag").exists():
                        raise SystemExit(2)
                    with torch.set_grad_enabled(fitting):
                        value, stats = objective(stage, net, target, ds, idx, rng, cfg, model)
                        if not torch.isfinite(value):
                            raise FloatingPointError(stage)
                        if fitting:
                            optimizer.zero_grad(set_to_none=True)
                            value.backward()
                            nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
                            optimizer.step()
                            if stage == "cql":
                                with torch.no_grad():
                                    for p, online in zip(target.parameters(), module.parameters()):
                                        p.lerp_(online, cfg["polyak"])
                    for name, v in dict(value=value.item(), **stats).items():
                        sums[name] = sums.get(name, 0.0) + v * len(idx)
                    if len(idx) == cfg["batch"]:
                        times.append((time.perf_counter() - batch_start) * 1000)
                    seen += len(idx)
                    if cfg.get("stream") and (batch % 100 == 0 or seen == data.n):
                        elapsed = time.perf_counter() - t0
                        save(
                            path / "progress.json",
                            dict(
                                run_id=run_id,
                                stage=stage,
                                split=split,
                                epoch=epoch + 1,
                                epochs=cfg["epochs"],
                                seen=seen,
                                total=data.n,
                                seconds=time.perf_counter() - start,
                                samples_per_second=seen / elapsed,
                                mean_loss=sums["value"] / seen,
                                updated=time.time(),
                            ),
                        )
                        if batch % cfg["checkpoint_interval"] == 0:
                            checkpoint(
                                epoch - 1,
                                dict(
                                    split=split,
                                    part=part,
                                    offset=offset,
                                    sampler=rng.get_state(),
                                    seen=seen,
                                    sums=sums,
                                    times=times,
                                    elapsed=elapsed,
                                ),
                            )
                if seen != data.n:
                    raise ValueError(f"{split}: {seen} transitions lues au lieu de {data.n}")
                cursor = {}
                step += 1
                elapsed = time.perf_counter() - t0
                row = dict(
                    stage=stage,
                    epoch=epoch + 1,
                    split=split,
                    name=stage + "_loss",
                    step=step,
                    seconds=elapsed,
                    samples_per_second=seen / elapsed,
                    progress=(phase + (epoch + (0.5 if fitting else 1)) / cfg["epochs"]) / len(stages),
                    **{k: v / seen for k, v in sums.items()},
                )
                if len(times) > 5:
                    warm = sorted(times[5:])
                    row.update(
                        warm_batches=len(warm),
                        batch_p50_ms=statistics.median(warm),
                        batch_p95_ms=warm[(95 * len(warm) - 1) // 100],
                    )
                with log.open("a", encoding="utf8") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
            scheduler.step()
            if row["value"] < best:
                best = row["value"]
                stale = 0
                store_weights(path / f"{stage}.pt", module.state_dict())
            else:
                stale += 1
            checkpoint(epoch, {})
        module.load_state_dict(torch.load(path / f"{stage}.pt", map_location="cpu", weights_only=True))
    store_weights(path / "checkpoint_best.pt", net.state_dict())
    with duckdb.connect(config={"threads": 1}) as db:
        db.read_json(str(log)).write_parquet(str(path / "metrics.parquet"))
    arch = {k: sum(p.numel() for p in mod.parameters()) for k, mod in net.items()}
    summary = dict(
        seconds=time.perf_counter() - start,
        train_n=training.n,
        val_n=validation.n,
        train_users=training.users,
        val_users=validation.users,
        best_loss=best,
        peak_rss=getattr(psutil.Process().memory_info(), "peak_wset", None),
    )
    save(path / "summary.json", summary)
    save(
        path / "manifest.json",
        dict(
            **signature,
            **summary,
            config=cfg,
            architecture=arch,
            parameters=sum(arch.values()),
            best_sha256=digest(path / "checkpoint_best.pt"),
            epochs=cfg["epochs"],
            criterion="min val loss per stage",
            hardware=platform.processor(),
            device="cpu",
            torch=str(torch.__version__),
            python=platform.python_version(),
            encoder=cat.meta["text"],
            candidates="uniform sampled with logged action, independent next panel",
            sources=hashes,
        ),
    )
    load(run_id, cat, real)
