"""Complementary Big validation analysis by training catalogue support. No fitting."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue, engine
from ai_engine.rec_lab.common import config, folder, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import readiness
from ai_engine.rec_lab.evaluation.validation import partitioned, summarize, validation_split


def profile_errors(users: np.ndarray, errors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return per-profile MAEs for the same retained events in each column."""
    _, index = np.unique(users[mask], return_inverse=True)
    count = np.bincount(index)
    return np.array([np.bincount(index, weights=x[mask]) / count for x in errors.T])


@torch.inference_mode()
def main() -> None:
    base = folder("full-v1", "diagnostics")
    out = base / "catalogue.json"
    if out.exists():
        raise FileExistsError("Diagnostic déjà enregistré")
    report = read(base / "readiness.json")
    judges = sorted(report["judges"], key=lambda x: x["seed"])
    if (
        report["mode"] != "real"
        or report["split"] != "val"
        or report["split_hash"] != digest(root(True) / "split_manifest.json")
        or report["evaluator"] != digest(Path(readiness.__file__))
        or [j["seed"] for j in judges] != config("evaluation")["seeds"]
    ):
        raise ValueError("Diagnostic global incompatible")
    models, meta = zip(*(engine(True, j["run_id"]) for j in judges))
    if any(
        j["checkpoint"] != m["best_sha256"]
        or m["model"] != "E2"
        or not m["config"]["stream"]
        or j["seed"] != m["seed"]
        for j, m in zip(judges, meta, strict=True)
    ):
        raise ValueError("Juge incompatible")
    val = validation_split(True, list(meta))
    cat = catalogue(True)
    cfg = meta[0]["config"]
    bucket = torch.bucketize(
        cat.duration, torch.log1p(torch.tensor(cfg["duration_ms"]) / 1000), right=True
    )
    prior = torch.tensor([j["fallback"] for j in judges], dtype=torch.float64)
    means = torch.tensor([j["static_means"] for j in judges], dtype=torch.float64)
    baseline = torch.where(cat.duration[:, None] > 0, means.T[bucket], prior)
    groups = {"all": [], "known": [], "new": []}
    counts = dict.fromkeys(groups, 0)
    for i, ds in enumerate(partitioned(val)):
        chunks = []
        for idx in torch.arange(ds.n).split(cfg["batch"]):
            state = ds.state(idx)
            a = state["action"]
            y = state["y"][:, None].double()
            dynamic = torch.cat([net.judge(state, a[:, None]) for net in models], 1).double()
            chunks.append(torch.cat([(dynamic - y).abs(), (baseline[a] - y).abs()], 1).numpy())
        errors = np.concatenate(chunks)
        seen = cat.pop[ds.x[:, 1].long()].numpy() > 0
        for name, mask in (("all", np.ones_like(seen)), ("known", seen), ("new", ~seen)):
            counts[name] += int(mask.sum())
            groups[name].append(profile_errors(ds.x[:, 0].numpy(), errors, mask))
        print(i + 1, "/", len(val.files), flush=True)
    if counts["all"] != val.n or counts["new"] != judges[0]["by_event"]["cold"]["static"]["n"]:
        raise ValueError("Effectifs incompatibles")
    results = {}
    for name, parts in groups.items():
        x = np.concatenate(parts, axis=1)
        if name == "all":
            expected = [j["macro_mae"][field] for field in ("contextual", "static") for j in judges]
            if x.shape[1] != val.users or not np.allclose(x.mean(1), expected, atol=1e-7, rtol=0):
                raise ValueError("Le contrôle ne reproduit pas les erreurs globales")
        a, b = np.split(x, 2, axis=0)
        results[name] = dict(
            events=counts[name],
            **{
                metric: summarize(arr, config("evaluation")["bootstrap"])
                for metric, arr in (("contextual", a), ("static", b), ("delta", a - b))
            },
        )
        print(name, results[name], flush=True)
    save(
        out,
        dict(
            mode="real",
            split="val",
            diagnostic="posthoc_train_catalogue",
            source=digest(base / "readiness.json"),
            script=digest(Path(__file__)),
            seeds=config("evaluation")["seeds"],
            bootstrap=config("evaluation")["bootstrap"],
            metrics=results,
        ),
    )


if __name__ == "__main__":
    main()
