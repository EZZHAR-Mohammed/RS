"""Small paired AHSA/CQL experiment on Big only. Outputs never enter the serving registry."""

import argparse
import hashlib
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import fingerprint, folder, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.training import engine
from ai_engine.rec_lab.training.stream import Split
from scripts import ablation_ranks as ranks
from scripts.exposure_tau import active_nodes

PILOT = {
    "train": (10000, "ed814d4513cca5580692384b498748f425ba15d61b46adc1a62d0b846676fbf3"),
    "val": (1024, "1b163c4a533b264022485bfc5b010dce92be23c5571fe9f78b91bc9a38723b29"),
}
ARMS = ("A", "B")


def optimizer_for(module: nn.Module, stage: str, arm: str, cfg: dict) -> torch.optim.AdamW:
    if arm not in ARMS or stage not in ("ahsa", "cql"):
        raise ValueError("Essai ou phase inconnu")
    if stage == "ahsa" and arm == "B":
        params = [
            {"params": [module.global_log], "weight_decay": 0.0},
            {"params": [p for p in module.parameters() if p is not module.global_log]},
        ]
    else:
        params = module.parameters()
    return torch.optim.AdamW(params, lr=cfg["lr" if stage == "ahsa" else "q_lr"], weight_decay=0.01)


def module_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def pilot_sources() -> tuple:
    _, metas, nets = ranks.load_pairs()
    ref = metas[0]
    cfg = dict(ref["config"], stream=False, train_limit=10000, val_limit=1024)
    if (cfg["epochs"], cfg["batch"], cfg["tau"], cfg["short"], cfg["lr"], cfg["negatives"]) != (
        2,
        192,
        180,
        20,
        0.001,
        31,
    ):
        raise ValueError("Budget incompatible")
    hashes = {}
    for split, (limit, expected) in PILOT.items():
        path = root(True) / "pilots" / f"{split}_{limit}_{ref['split_hash'][:12]}.parquet"
        if not path.is_file() or path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Copie du pilote Big absente ou modifiée ({split})")
        hashes[split] = expected
    code = Path(engine.__file__).parents[1]
    files = [Path(__file__), Path(ranks.__file__), Path(__file__).with_name("exposure_tau.py")]
    files.extend(code / f for f in ref["sources"])
    p = dict(
        mode="real",
        scope="Big_pilot_tau_v1",
        splits=hashes,
        arms=ARMS,
        seeds=ranks.SEEDS,
        config=cfg,
        source={m["run_id"]: m["best_sha256"] for m in metas if m["model"] in ("E2", "E7")},
        reused=["encoder", "judge"],
        feature_hash=ref["feature_hash"],
        split_hash=ref["split_hash"],
        code={f.relative_to(Path(__file__).parents[1]).as_posix(): digest(f) for f in files},
        torch=str(torch.__version__),
        hardware=platform.processor(),
        device="cpu",
        python=platform.python_version(),
        scoring=[1, 0.5],
        selection="min val loss per stage",
        weight_decay={"A": 0.01, "B": 0.01, "B.global_log": 0.0},
    )
    return p, nets


def fresh(cat, source, seed: int, cfg: dict):
    engine.setup(seed)
    net = engine.networks(cat, cfg, "E7")
    for key in ("encoder", "judge"):
        net[key].load_state_dict(source[key].state_dict())
    net.eval().requires_grad_(False)
    net.encoder.freeze()
    return net


def tau_summary(values: np.ndarray) -> dict:
    if not len(values) or not np.isfinite(values).all() or values.min() < 15 or values.max() > 3600:
        raise ValueError("Temps hors bornes")
    return dict(
        n=len(values),
        floor=float((values <= 15 * (1 + 1e-6)).mean()),
        ceiling=float((values >= 3600 * (1 - 1e-6)).mean()),
        q05_median_q95=np.quantile(values, [0.05, 0.5, 0.95]).tolist(),
    )


@torch.inference_mode()
def recovery(net, data: Split) -> dict:
    if data.name != "val" or data.data is None:
        raise ValueError("Validation du pilote requise")
    ds = data.data
    cat = net.ahsa.cat
    values = []
    for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
        s = ds.state(idx)
        mask = active_nodes(cat.nodes, s["hist"][:, -20:], len(cat.names))
        values.append(net.ahsa.taus(net.encoder.state(s)[0])[mask].numpy())
    return dict(base=math.exp(net.ahsa.global_log.item()), **tau_summary(np.concatenate(values)))


def fit_stage(dest, net, stage, arm, seed, splits, signature):
    cfg = splits["train"].cfg
    module = net.ahsa if stage == "ahsa" else net.critic
    target = type(net.critic)(cfg["d"])
    target.load_state_dict(net.critic.state_dict())
    target.eval().requires_grad_(False)
    net.eval().requires_grad_(False)
    module.requires_grad_(True)
    opt = optimizer_for(module, stage, arm, cfg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, 0.95)
    last = dest / f"{stage}_last.pt"
    best = None
    rows = []
    best_loss = float("inf")
    best_epoch = 0
    if last.exists():
        data = torch.load(last, map_location="cpu", weights_only=True)
        if data["signature"] != signature or data["stage"] != stage:
            raise ValueError("Autre essai")
        module.load_state_dict(data["weights"])
        target.load_state_dict(data["target"])
        opt.load_state_dict(data["optimizer"])
        scheduler.load_state_dict(data["scheduler"])
        torch.set_rng_state(data["rng"])
        rows, best_epoch = data["rows"], data["best_epoch"]
        best_loss = rows[best_epoch - 1]["val"]["value"]
        best = dest / f"{stage}_best_{best_epoch}.pt"
        if not best.exists() or digest(best) != data["best_digest"]:
            raise ValueError("Meilleur état absent ou altéré")
    for epoch in range(len(rows), cfg["epochs"]):
        row = {"epoch": epoch + 1}
        for name, ds in splits.items():
            training = name == "train"
            module.train(training)
            sums = {}
            seen = 0
            start = time.perf_counter()
            batches = hashlib.sha256()
            for current, idx, rng, _, _ in ds.batches(seed, epoch, {}):
                if (dest.parent / "cancel.flag").exists():
                    raise SystemExit(2)
                batches.update(idx.numpy().tobytes())
                with torch.set_grad_enabled(training):
                    loss, stats = engine.objective(stage, net, target, current, idx, rng, cfg, "E7")
                    if not loss.isfinite():
                        raise FloatingPointError(stage)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
                        opt.step()
                        if stage == "cql":
                            with torch.no_grad():
                                for t, p in zip(target.parameters(), module.parameters(), strict=True):
                                    t.lerp_(p, cfg["polyak"])
                for k, v in dict(stats, value=loss.item()).items():
                    sums[k] = sums.get(k, 0.0) + v * len(idx)
                seen += len(idx)
            if seen != ds.n:
                raise ValueError("Époque incomplète")
            batches.update(rng.get_state().numpy().tobytes())
            row[name] = dict(
                n=seen,
                seconds=time.perf_counter() - start,
                sampling=batches.hexdigest(),
                **{k: v / seen for k, v in sums.items()},
            )
        if stage == "ahsa":
            row["recovery"] = recovery(net, splits["val"])
        scheduler.step()
        rows.append(row)
        if row["val"]["value"] < best_loss:
            best_epoch, best_loss = epoch + 1, row["val"]["value"]
            best = dest / f"{stage}_best_{best_epoch}.pt"
            engine.store_weights(best, module.state_dict())
        engine.store_weights(
            last,
            dict(
                signature=signature,
                stage=stage,
                weights=module.state_dict(),
                target=target.state_dict(),
                rng=torch.get_rng_state(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                rows=rows,
                best_epoch=best_epoch,
                best_digest=digest(best),
            ),
        )
    save(dest / f"{stage}.json", dict(epochs=rows, best_epoch=best_epoch))
    module.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False)
    return rows


def fit(dest: Path, resume: bool = False) -> None:
    if dest.exists() and not resume:
        raise FileExistsError(dest)
    if resume and ((dest / "manifest.json").exists() or not (dest / "protocol.json").is_file()):
        raise ValueError("Reprise réservée à un pilote interrompu")
    started = time.perf_counter()
    p, nets = pilot_sources()
    cfg = p["config"]
    splits = {s: Split(root(True), s, cfg) for s in PILOT}
    cat = catalogue(True)
    if resume:
        if fingerprint(p) != fingerprint(read(dest / "protocol.json")):
            raise ValueError("Protocole différent")
    else:
        dest.mkdir(exist_ok=False, parents=True)
        save(dest / "protocol.json", p)
    for seed in ranks.SEEDS:
        signatures = []
        for arm in ARMS:
            d = dest / f"{arm}-{seed}"
            d.mkdir(exist_ok=resume)
            net = fresh(cat, nets[seed]["E7"], seed, cfg)
            init = module_hash(net)
            settings = dict(protocol=fingerprint(p), arm=arm, seed=seed, initial=init)
            if (d / "manifest.json").exists():
                m = read(d / "manifest.json")
                if any(m[k] != v for k, v in settings.items()) or any(
                    digest(d / k) != h for k, h in m["checksums"].items()
                ):
                    raise ValueError("Essai déjà enregistré incompatible")
            else:
                for stage in ("ahsa", "cql"):
                    fit_stage(d, net, stage, arm, seed, splits, fingerprint(settings))
                if not all(ranks.same_weights(net[k], nets[seed]["E7"][k]) for k in p["reused"]):
                    raise ValueError("Encodeur ou juge modifié")
                engine.store_weights(d / "checkpoint_best.pt", net.state_dict())
                clone = fresh(cat, nets[seed]["E7"], seed, cfg)
                clone.load_state_dict(
                    torch.load(d / "checkpoint_best.pt", map_location="cpu", weights_only=True)
                )
                if not ranks.same_weights(net, clone):
                    raise ValueError("Rechargement incompatible")
                save(
                    d / "manifest.json",
                    dict(
                        **settings,
                        model="E7",
                        mode="real",
                        scope=p["scope"],
                        config=cfg,
                        checksums={f.name: digest(f) for f in sorted(d.iterdir()) if f.is_file()},
                    ),
                )
            logs = [read(d / f"{stage}.json")["epochs"] for stage in ("ahsa", "cql")]
            signatures.append(
                [init, *[r[k]["sampling"] for records in logs for r in records for k in PILOT]]
            )
            print(
                d.name,
                "tau",
                round(logs[0][-1]["recovery"]["base"], 3),
                "s",
                round(time.perf_counter() - started, 1),
                flush=True,
            )
        if signatures[0] != signatures[1]:
            raise ValueError("Initialisation ou échantillonnage différents")
    save(
        dest / "manifest.json",
        dict(
            protocol=fingerprint(p),
            runs={d.name: digest(d / "manifest.json") for d in sorted(dest.iterdir()) if d.is_dir()},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    fit(folder(args.output, "tau_pilots"), args.resume)
