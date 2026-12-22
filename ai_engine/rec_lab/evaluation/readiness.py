"""Validation-only judge diagnostics and support counts. Never select Small feedback."""

from pathlib import Path

import duckdb
import numpy as np
import torch

from ..bridge import catalogue, engine
from ..common import config, folder, read, root, save
from ..data.acquire import digest
from ..training.stream import Split
from .metrics import ci
from .validation import partitioned, validation_split


def coverage(data: Path, horizon: int, width: int) -> dict:
    """Count static support before and after a strict temporal embargo, using metadata only."""
    manifest = read(data / "split_manifest.json")
    small = data / "interactions/small_eval/part.parquet"
    items = data / "items.parquet"
    if (
        digest(small) != manifest["split"]["small_eval"]["sha256"]
        or digest(items) != read(data / "feature_manifest.json")["items"]
    ):
        raise ValueError("Empreinte de Small ou des items incorrecte")
    with duckdb.connect(config={"threads": 1, "memory_limit": "96MB"}) as db:
        # Exactly one row per pair is required for static replay.
        sql = """
          with pairs as (
            select s.user_id, s.video_id, s.ts, coalesce(i.popularity,0)>0 known
            from (select user_id,video_id,ts from read_parquet(?) where user_id % 8 = ?) s
            left join (select video_id,popularity from read_parquet(?)) i using(video_id)
          )
          select user_id, count(*), count(distinct video_id), countif(ts is null),
                 countif(known), countif(known and ts>?), countif(known and ts>?)
          from pairs group by user_id order by user_id
        """
        # Partition by user to keep distinct-count aggregation bounded on small hosts.
        rows = []
        for shard in range(8):
            rows.extend(
                db.execute(
                    sql, [str(small), shard, str(items), manifest["train_end"], manifest["val_end"]]
                ).fetchall()
            )
    if (
        not rows
        or any(r[1] != r[2] for r in rows)
        or sum(r[1] for r in rows) != manifest["split"]["small_eval"]["n"]
    ):
        raise ValueError("Paires Small incohérentes")
    output = {
        "rows": sum(r[1] for r in rows),
        "users": len(rows),
        "missing_ts": sum(r[3] for r in rows),
        "horizon": horizon,
        "width": width,
        "train_end": manifest["train_end"],
        "val_end": manifest["val_end"],
    }
    for i, key in enumerate(("train_catalogue", "after_train", "after_validation"), 4):
        n = [r[i] for r in rows]
        output[key] = {
            "pairs": sum(n),
            "users_horizon": sum(x >= horizon for x in n),
            "users_full_panel": sum(x >= width for x in n),
            "users_without_support": n.count(0),
        }
    return output


@torch.inference_mode()
def judge_report(real: bool, rid: str) -> dict:
    """Independent MLP vs static train means conditioned on nominal item duration."""
    net, m = engine(real, rid)
    cat = catalogue(real)
    cfg = m["config"]
    val = validation_split(real, [m])
    train = Split(root(real), "train", cfg)
    if train.n != m["train_n"] or (train.hashes and train.hashes != m["partitions"]["train"]):
        raise ValueError("Partition train incompatible")
    # Metadata duration comes solely from the training partition. Zero means missing.
    bucket = torch.bucketize(
        cat.duration, torch.log1p(torch.tensor(cfg["duration_ms"]) / 1000), right=True
    )
    counts = torch.zeros(len(cfg["duration_ms"]) + 1, dtype=torch.long)
    sums = torch.zeros_like(counts, dtype=torch.float64)
    for ds, idx, _, _, _ in train.batches(m["seed"], 0, {}):
        b = bucket[ds.x[idx, 1].long()]
        counts += torch.bincount(b, minlength=len(counts))
        sums += torch.bincount(b, weights=ds.x[idx, 4].double(), minlength=len(counts))
    if counts.sum().item() != train.n:
        raise ValueError("Effectif train inattendu")
    prior = sums.sum() / counts.sum()
    means = torch.where(counts >= cfg["min_bucket_n"], sums / counts.clamp_min(1), prior)
    fields = ("contextual", "static")
    masks = ("all", "cold", "recent", "later", "unexposed")
    totals = {k: {f: np.zeros(4) for f in fields} for k in masks}
    bins = {f: np.zeros((10, 3)) for f in fields}
    user_errors = []
    for ds in partitioned(val):
        rows = []
        for idx in torch.arange(ds.n).split(cfg["batch"]):
            s = ds.state(idx)
            a = s["action"]
            judge = net.judge(s, a[:, None])[:, 0]
            fixed = torch.where(cat.duration[a] > 0, means[bucket[a]], prior)
            shared = (cat.roots[a][:, None] * cat.roots[s["hist"]]).sum(-1) > 0
            delay = s["elapsed"].masked_fill(~shared, torch.inf).amin(-1)
            rows.append(
                torch.stack([ds.x[idx, 0], s["y"], judge, fixed, delay, cat.pop[a] == 0], 1).numpy()
            )
        users, y, dynamic, static, delay, cold = np.concatenate(rows).T
        for uid in np.unique(users):
            mask = users == uid
            user_errors.append([abs(x[mask] - y[mask]).mean() for x in (dynamic, static)])
        for field, x in zip(fields, (dynamic, static), strict=True):
            if not np.all((x >= 0) & (x <= 1)):
                raise ValueError("Prédiction invalide")
            groups = (
                np.ones_like(y, dtype=bool),
                cold > 0,
                delay <= 60,
                (delay > 60) & np.isfinite(delay),
                ~np.isfinite(delay),
            )
            for k, mask in zip(masks, groups, strict=True):
                err = x[mask] - y[mask]
                totals[k][field] += np.array([len(err), abs(err).sum(), (err**2).sum(), err.sum()])
            b = np.minimum((x * 10).astype(int), 9)
            for j in np.unique(b):
                mask = b == j
                bins[field][j] += [mask.sum(), x[mask].sum(), y[mask].sum()]
    if len(user_errors) != val.users or totals["all"]["static"][0] != val.n:
        raise ValueError("Effectif validation inattendu")
    errors = {}
    for k, group in totals.items():
        errors[k] = {}
        for field, (n, mae, mse, bias) in group.items():
            errors[k][field] = dict(
                n=int(n),
                mae=mae / n if n else None,
                rmse=np.sqrt(mse / n) if n else None,
                bias=bias / n if n else None,
            )
    macro = np.array(user_errors)
    delta = ci(macro[:, 0] - macro[:, 1], 2026, config("evaluation")["bootstrap"])
    return dict(
        run_id=rid,
        seed=m["seed"],
        checkpoint=m["best_sha256"],
        train_n=train.n,
        val_n=val.n,
        train_bucket_counts=counts.tolist(),
        static_means=means.tolist(),
        fallback=float(prior),
        by_event=errors,
        calibration={
            f: [
                dict(bin=j, n=int(n), predicted=x / n, observed=y / n)
                for j, (n, x, y) in enumerate(values)
                if n
            ]
            for f, values in bins.items()
        },
        macro_mae=dict(
            users=val.users,
            contextual=macro[:, 0].mean(),
            static=macro[:, 1].mean(),
            delta=delta[0],
            lower_ci=delta[1],
            upper_ci=delta[2],
        ),
    )


def audit(real: bool, runs: list[str], output: str) -> None:
    target = folder(output, "diagnostics") / "readiness.json"
    if target.exists():
        raise FileExistsError("Choisir un nouvel identifiant de diagnostic")
    cfg = config("evaluation")
    data = root(real)
    report = dict(
        mode=data.name,
        split="val",
        split_hash=digest(data / "split_manifest.json"),
        evaluator=digest(Path(__file__)),
        coverage=coverage(data, cfg["horizon"], cfg["catalogue"]),
        judges=[judge_report(real, r) for r in runs],
    )
    save(target, report)
    print(target, report["coverage"])
    for j in report["judges"]:
        print(j["run_id"], j["macro_mae"])
