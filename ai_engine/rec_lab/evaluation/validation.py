"""Next-item checks on Big validation. No simulator or test feedback is read."""

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..bridge import catalogue, engine
from ..common import config, fingerprint, folder, root, save
from ..data.acquire import digest
from ..data.batches import Transitions, candidates
from ..training.stream import Split
from .metrics import ci

PANEL_SEED = 2026
KS = (5, 10, 20)


@torch.inference_mode()
def predictions(
    real: bool, rid: str, ds: Transitions, width: int, *, generators=None, panels=None, paired_e2=None
) -> tuple[dict, str]:
    """Same held-out actions, negatives and independently seeded tie breaks for every policy."""
    cat = catalogue(real)
    net, model = None, "Popularity"
    if rid != "popularity":
        net, meta = engine(real, rid.removeprefix("greedy:"))
        model = "Greedy" if rid.startswith("greedy:") else meta["model"]
    panels = panels if panels is not None else hashlib.sha256()
    rng, ties = generators or panel_generators()
    log = defaultdict(list)
    for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
        s = ds.state(idx)
        ids = candidates(cat.available, s["action"], width, rng)
        panels.update(ids.numpy().tobytes())
        batch = dict(
            user=ds.x[idx, 0].long(), index=ds.x[idx, 2].long(), item=s["action"] - 1, truth=s["y"]
        )
        if net is None:
            scores = cat.pop[ids]
        else:
            z, e, _, h, _ = net.encoder(s, ids)
            base = h.sigmoid()
            if model in ("E4", "E5", "E6", "E7", "E8"):
                estimate, _, pre, _, _, _ = net.ahsa(s, ids, z, e, h)
            else:
                estimate = base
                pre = h.new_zeros((*ids.shape, 3))
            scores = base if model == "Greedy" else net.critic(z, e, pre)
            nodes = cat.nodes[s["action"]].flatten(1)
            support = cat.support[nodes].masked_fill(nodes == 0, torch.inf).amin(-1)
            matches = (cat.roots[s["action"]][:, None, :] * cat.roots[s["hist"]]).sum(-1) > 0
            delay = s["elapsed"].masked_fill(~matches, torch.inf).amin(-1)
            batch.update(
                pred=estimate[:, 0],
                base=base[:, 0],
                judge=net.judge(s, ids[:, :1])[:, 0],
                support=support,
                delay=delay,
                cold=cat.pop[s["action"]] == 0,
                depth=(cat.nodes[s["action"]] > 0).any(-1).sum(-1),
            )
        priority = torch.rand(ids.shape, generator=ties)

        def rank(values):
            if not torch.isfinite(values).all():
                raise ValueError("Score non fini sur la validation")
            better = (values > values[:, :1]) | ((values == values[:, :1]) & (priority > priority[:, :1]))
            return better.sum(-1) + 1

        batch["rank"] = rank(scores)
        if paired_e2 is not None:
            batch["E2"] = rank(paired_e2.critic(z, e, torch.zeros_like(pre)))
            batch["Greedy"] = rank(base)
            batch["Popularity"] = rank(cat.pop[ids])
        for key, tensor in batch.items():
            log[key].append(tensor.numpy())
    return {k: np.concatenate(v) for k, v in log.items()}, panels.hexdigest()


def panel_generators() -> tuple:
    return tuple(torch.Generator().manual_seed(PANEL_SEED + i) for i in (0, 1))


def partitioned(validation: Split):
    """One whole user shard at a time. A user must never straddle two files."""
    if validation.name != "val":
        raise ValueError("Seule la validation Big est ouverte")
    for file in validation.files:
        if validation.data is not None:
            yield validation.data
        else:
            yield Transitions(validation.out, "val", validation.cfg, 0, file)


def diagnostics(a: dict) -> dict:
    """Event-level diagnostic only. Bootstrap results use user-level means separately."""
    scores = dict(n=len(a["rank"]), users=len(np.unique(a["user"])), split="val")
    for k in KS:
        hit = a["rank"] <= k
        scores.update(
            {
                f"HR@{k}": float(hit.mean()),
                f"Recall@{k}": float(hit.mean()),
                f"NDCG@{k}": float((hit / np.log2(1 + a["rank"])).mean()),
            }
        )
    if "pred" not in a:
        return scores
    support, delay = a["support"], a["delay"]
    groups = {
        "all": support >= 0,
        "rare_le_100": support <= 100,
        "no_known_node": ~np.isfinite(support),
        "frequent": (support > 100) & np.isfinite(support),
        "recent": delay <= 60,
        "later": (delay > 60) & np.isfinite(delay),
        "unexposed": ~np.isfinite(delay),
        "new_item": a["cold"],
        "seen_item": ~a["cold"],
    }
    groups.update({f"depth_{k}": a["depth"] == k for k in range(4)})
    for group, mask in groups.items():
        scores[group] = dict(n=int(mask.sum()))
        if mask.any():
            for name, key in (("error", "pred"), ("base", "base"), ("judge", "judge")):
                x = (a[key] - a["truth"])[mask].astype(float)
                scores[group][name] = dict(
                    mae=float(abs(x).mean()), rmse=float(np.sqrt((x * x).mean())), bias=float(x.mean())
                )
    scores["calibration"] = []
    bins = np.minimum((a["pred"] * 10).astype(int), 9)
    for i in np.unique(bins):
        mask = bins == i
        scores["calibration"].append(
            dict(
                bin=int(i),
                n=int(mask.sum()),
                predicted=float(a["pred"][mask].mean()),
                observed=float(a["truth"][mask].mean()),
            )
        )
    return scores


def combine(parts: list[dict]) -> dict:
    """Merge event diagnostics by exact group sizes, including empty strata."""
    if not parts:
        raise ValueError("Validation vide")
    if len(parts) == 1:
        return parts[0]
    total = sum(p["n"] for p in parts)
    result = dict(n=total, users=sum(p["users"] for p in parts), split="val")
    for key in parts[0]:
        if "@" in key:
            result[key] = sum(p[key] * p["n"] for p in parts) / total
        elif isinstance(parts[0][key], dict):
            groups = [p[key] for p in parts if p[key]["n"]]
            size = sum(g["n"] for g in groups)
            result[key] = {"n": size}
            for field in ("error", "base", "judge") if size else ():
                result[key][field] = {
                    k: (sum(g[field][k] ** power * g["n"] for g in groups) / size) ** (1 / power)
                    for k, power in (("mae", 1), ("rmse", 2), ("bias", 1))
                }
    if "calibration" in parts[0]:
        bins = defaultdict(list)
        for part in parts:
            for row in part["calibration"]:
                bins[row["bin"]].append(row)
        result["calibration"] = []
        for index, rows in sorted(bins.items()):
            n = sum(r["n"] for r in rows)
            result["calibration"].append(
                dict(
                    bin=index,
                    n=n,
                    **{k: sum(r[k] * r["n"] for r in rows) / n for k in ("predicted", "observed")},
                )
            )
    return result


def assess(real: bool, rid: str, validation: Split, width: int, seed: int, stream=None) -> tuple:
    sample, panels = hashlib.sha256(), hashlib.sha256()
    generators = panel_generators()
    users, parts = {}, []
    for ds in partitioned(validation):
        sample.update(ds.x.numpy().tobytes())
        a, _ = predictions(real, rid, ds, width, generators=generators, panels=panels)
        current = by_user(a)
        if users.keys() & current.keys():
            raise ValueError("Historique utilisateur fragmenté")
        users.update(current)
        parts.append(diagnostics(a))
        if stream is not None:
            keys = [k for k in ("user", "index", "item", "truth", "rank", "pred") if k in a]
            for j in range(ds.n):
                row = {k: a[k][j].item() for k in keys}
                stream.write(json.dumps(dict(seed=seed, run_id=rid, **row), allow_nan=False) + "\n")
    summary = combine(parts)
    if summary["n"] != validation.n or len(users) != validation.users:
        raise ValueError("Effectifs de validation incompatibles")
    return users, summary, panels.hexdigest(), sample.hexdigest()


def validation_split(real: bool, manifests: list[dict]) -> Split:
    val = Split(root(real), "val", manifests[0]["config"])
    for m in manifests:
        if val.n != m["val_n"] or (val.hashes and m.get("partitions", {}).get("val") != val.hashes):
            raise ValueError("Partitions de validation incompatibles")
    return val


def shared_encoder(real: bool, group: dict):
    """Share only identical fitted encoders and judges. Q remains policy specific."""
    if set(group) != {"E2", "E7", "Greedy", "Popularity"}:
        return None
    e2, e7 = (engine(real, group[k])[0] for k in ("E2", "E7"))
    for component in ("encoder", "judge"):
        a, b = (net[component].state_dict() for net in (e2, e7))
        if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
            return None
    return e2


def assess_group(real, group, val, width, seed, stream, path):
    e2 = shared_encoder(real, group)
    if e2 is None:
        for model, rid in group.items():
            yield model, assess(real, rid, val, width, seed, stream)
        return
    sample, panels = hashlib.sha256(), hashlib.sha256()
    generators = panel_generators()
    users = {k: {} for k in group}
    parts = {k: [] for k in group}
    for i, ds in enumerate(partitioned(val), 1):
        if (path / "cancel.flag").exists():
            raise SystemExit(2)
        sample.update(ds.x.numpy().tobytes())
        data, _ = predictions(
            real, group["E7"], ds, width, generators=generators, panels=panels, paired_e2=e2
        )
        for model, rid in group.items():
            batch = dict(data)
            if model != "E7":
                batch.update(rank=data[model], pred=data["base"])
            if model == "Popularity":
                del batch["pred"]
            current = by_user(batch)
            if users[model].keys() & current.keys():
                raise ValueError("Historique utilisateur fragmenté")
            users[model].update(current)
            parts[model].append(diagnostics(batch))
            keys = [k for k in ("user", "index", "item", "truth", "rank", "pred") if k in batch]
            for row in zip(*(batch[k].tolist() for k in keys), strict=True):
                stream.write(
                    json.dumps(dict(zip(keys, row), seed=seed, run_id=rid), allow_nan=False) + "\n"
                )
        save(path / "progress.json", dict(seed=seed, part=i, total=len(val.files)))
        print(seed, i, "/", len(val.files), flush=True)
    for model in group:
        summary = combine(parts[model])
        if summary["n"] != val.n or len(users[model]) != val.users:
            raise ValueError("Effectifs de validation incompatibles")
        yield model, (users[model], summary, panels.hexdigest(), sample.hexdigest())


def historical(real: bool, rid: str, split: str) -> dict:
    if split != "val":
        raise ValueError("Seule la validation Big est ouverte à ce diagnostic")
    m = engine(real, rid)[1]
    return assess(real, rid, validation_split(real, [m]), config("evaluation")["catalogue"], m["seed"])[1]


def by_user(a: dict) -> dict[int, dict]:
    """Macro average over users. RMSE is first computed within each user."""
    out = {}
    for uid in np.unique(a["user"]):
        mask = a["user"] == uid
        rank = a["rank"][mask]
        row = {}
        for k in KS:
            hits = rank <= k
            row[f"HR@{k}"] = row[f"Recall@{k}"] = float(hits.mean())
            row[f"NDCG@{k}"] = float((hits / np.log2(1 + rank)).mean())
        if "pred" in a:
            errors = (a["pred"][mask] - a["truth"][mask]).astype(float)
            row.update(
                MAE=float(abs(errors).mean()),
                RMSE=float(np.sqrt(np.mean(errors**2))),
                bias=float(errors.mean()),
            )
        out[int(uid)] = row
    return out


def summarize(values: np.ndarray, bootstrap: int) -> dict:
    """[seed, user] -> bootstrap users after averaging over fixed seeds."""
    mean, lower, upper = ci(values.mean(axis=0), PANEL_SEED, bootstrap)
    return dict(
        value=mean,
        lower_ci=lower,
        upper_ci=upper,
        n=values.shape[1],
        seed_std=float(values.mean(axis=1).std(ddof=1)) if len(values) > 1 else None,
    )


def plan(manifests: list[dict]) -> dict[int, dict[str, str]]:
    """Refuse to pool incompatible or incomplete comparisons."""
    groups = defaultdict(dict)
    signatures = set()
    for m in manifests:
        model, seed = m["model"], m["seed"]
        if model in groups[seed]:
            raise ValueError("Modèle répété pour la même graine")
        groups[seed][model] = m["run_id"]
        cfg = m["config"].copy()
        if model == "E1" and cfg["alpha"] == 0:
            cfg["alpha"] = config("baseline")["alpha"]
        signatures.add(
            (
                m["code_hash"],
                m["split_hash"],
                m["feature_hash"],
                fingerprint(cfg),
                m["train_n"],
                m["val_n"],
            )
        )
    if len(signatures) != 1 or len({frozenset(group) for group in groups.values()}) != 1:
        raise ValueError("Budgets, versions ou ensembles de politiques différents entre les graines")
    for group in groups.values():
        if "E2" not in group:
            raise ValueError("Référence E2 requise pour chaque graine")
        group.update(Popularity="popularity", Greedy="greedy:" + group["E2"])
    return dict(sorted(groups.items()))


def validate(real: bool, runs: list[str], output: str) -> None:
    """Export descriptive comparisons only, with no protocol freeze or final replay."""
    started = time.perf_counter()
    path = folder(output, "exports")
    if path.exists():
        raise FileExistsError("Choisir un nouvel identifiant d’export")
    manifests = [engine(real, rid)[1] for rid in runs]
    groups = plan(manifests)
    first = manifests[0]
    evaluation = config("evaluation")
    width = min(evaluation["catalogue"], len(catalogue(real).available))
    ds = validation_split(real, manifests)
    if real and first["config"].get("stream"):
        torch.set_num_threads(2)
    protocol = dict(
        split="val",
        simulator="next_item",
        mode=root(real).name,
        split_hash=first["split_hash"],
        feature_hash=first["feature_hash"],
        code_hash=first["code_hash"],
        evaluator=digest(Path(__file__)),
        metrics=digest(Path(__file__).with_name("metrics.py")),
        candidates=width,
        torch_threads=torch.get_num_threads(),
        panel_seed=PANEL_SEED,
        tie_seed=PANEL_SEED + 1,
        bootstrap=evaluation["bootstrap"],
        train_n=first["train_n"],
        val_n=ds.n,
        seeds=list(groups),
        models=sorted(next(iter(groups.values()))),
        config_hashes={m["model"]: m["config_hash"] for m in manifests},
    )
    path.mkdir(parents=True, exist_ok=False)
    per_user, details = {}, {}
    with (path / "traces.jsonl").open("x", encoding="utf8") as stream:
        for seed, group in groups.items():
            per_user[seed], details[seed] = {}, {}
            for model, result in assess_group(real, group, ds, width, seed, stream, path):
                users, summary, panel, sample = result
                if protocol.setdefault("panel_sha256", panel) != panel:
                    raise ValueError("Les candidats ne sont pas identiques")
                if protocol.setdefault("sample_sha256", sample) != sample:
                    raise ValueError("Les événements ne sont pas identiques")
                per_user[seed][model] = users
                details[seed][model] = summary
    key = fingerprint(protocol)
    bootstrap = protocol["bootstrap"]
    rows, aggregate = [], []
    series = defaultdict(list)
    for seed, group in groups.items():
        reference = per_user[seed]["E2"]
        for model, rid in group.items():
            data = per_user[seed][model]
            if reference.keys() != data.keys():
                raise ValueError("Profils non appariés")
            for metric in next(iter(data.values())):
                values = np.array([data[u][metric] for u in sorted(data)])
                pairs = {metric: values}
                if model != "E2":
                    pairs["delta_" + metric] = values - [reference[u][metric] for u in sorted(data)]
                for name, values in pairs.items():
                    series[model, name].append(values)
                    mean, lo, hi = ci(values, PANEL_SEED, bootstrap)
                    rows.append(
                        dict(
                            model=model,
                            run_id=rid,
                            seed=seed,
                            mode=protocol["mode"],
                            split="val",
                            simulator="next_item",
                            metric=name,
                            value=mean,
                            n=len(values),
                            lower_ci=lo,
                            upper_ci=hi,
                            protocol_hash=key,
                        )
                    )
    for (model, name), values in series.items():
        aggregate.append(
            dict(
                model=model,
                metric=name,
                seeds=list(groups),
                protocol_hash=key,
                **summarize(np.stack(values), bootstrap),
            )
        )
    save(path / "validation.json", details)
    save(path / "users.json", per_user)
    save(path / "aggregate.json", aggregate)
    with (path / "results.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(path / "results.json", rows)
    files = [
        "traces.jsonl",
        "users.json",
        "validation.json",
        "aggregate.json",
        "results.csv",
        "results.json",
    ]
    save(
        path / "manifest.json",
        dict(
            mode=protocol["mode"],
            split="val",
            simulator="next_item",
            protocol=protocol,
            protocol_hash=key,
            reference="E2",
            users=len(reference),
            checkpoints={m["run_id"]: m["best_sha256"] for m in manifests},
            checksums={name: digest(path / name) for name in files},
            seconds=time.perf_counter() - started,
        ),
    )
    print(path, len(rows), "rows", len(reference), "users")
