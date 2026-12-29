"""Generate checked Big validation exports and paired component contrasts for the five policies."""

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import fingerprint, folder, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import context_summary, metrics, validation
from ai_engine.rec_lab.evaluation.context_contract import protocol_hash
from ai_engine.rec_lab.evaluation.context_summary import check_trace, paired, session_metrics
from ai_engine.rec_lab.evaluation.contextual import FIELDS, SCENARIOS
from scripts import ablation_context, ablation_ranks, big_rank_probe
from scripts.ablation_ranks import CONTRASTS, MODELS, SEEDS
from scripts.summarize_rank_probe import profile_measures


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def verify_files(path: Path, expected: set, checks: dict) -> None:
    if set(checks) != expected or any(digest(path / key) != value for key, value in checks.items()):
        raise ValueError("Fichiers incomplets ou modifiés")


def verified(source: Path, context: bool) -> tuple:
    m = read(source / "manifest.json")
    p = read(source / "protocol.json")
    script = ablation_context if context else ablation_ranks
    files = {"protocol.json"}
    if context:
        files.add("profiles.npz")
        files.update(f"{s}-{a}-{k}.npz" for s in SEEDS for a in SCENARIOS for k in MODELS)
    else:
        files.update(f"part-{n:02d}.npz" for n in range(1, 33))
    verify_files(source, files, m["checksums"])
    expected = {}
    for s in SEEDS:
        for k in MODELS:
            rid = f"colab-full-{k}-{s}"
            meta = read(folder(rid) / "manifest.json")
            h = digest(folder(rid) / "checkpoint_best.pt")
            if (
                meta["model"] != k
                or meta["seed"] != s
                or h != meta["best_sha256"]
                or meta["feature_hash"] != digest(root(True) / "feature_manifest.json")
                or meta["split_hash"] != digest(root(True) / "split_manifest.json")
            ):
                raise ValueError("Poids incompatibles")
            expected[rid] = h
    if (
        p["script"] != digest(Path(script.__file__))
        or p["checkpoints"] != expected
        or tuple(p["seeds"]) != SEEDS
        or p["mode"] != "real"
        or p["users"] != 6884
    ):
        raise ValueError("Provenance des ablations incompatible")
    return m, p


def differences(series: dict, names: list, bootstrap: int) -> list:
    """Subtract before averaging. Missing profiles must be supported on both sides in all seeds."""
    result = []
    for key in names:
        for a, b in CONTRASTS:
            diff = series[a, key] - series[b, key]
            result.append(dict(metric=key, model=a, reference=b, **paired(diff, bootstrap)))
    return result


def compact_traces(path: Path, parts: list) -> tuple:
    """Keep a single trace per profile with aligned event IDs and 15 lists of target ranks."""
    pieces = defaultdict(list)
    ids = []
    with path.open("x", encoding="utf8") as stream:
        for file in parts:
            data = load_npz(file)
            u = data["user"]
            users, starts, counts = np.unique(u, return_index=True, return_counts=True)
            if not np.all(np.diff(u) >= 0) or len(u) == 0:
                raise ValueError("Profils désordonnés")
            ids.append(users)
            for uid, start, size in zip(users, starts, counts, strict=True):
                row = {key: x[start : start + size].tolist() for key, x in data.items() if key != "user"}
                stream.write(json.dumps(dict(user=int(uid), **row), separators=(",", ":")) + "\n")
            strata = {
                "all": np.ones(len(u), bool),
                "recent": data["recent"],
                "other": ~data["recent"],
                "new": data["new"],
                "seen": ~data["new"],
            }
            for group, mask in strata.items():
                for seed in SEEDS:
                    for model in MODELS:
                        rank = data[f"{seed}-{model}"]
                        scores = profile_measures(
                            u, rank, mask, validation.KS if group == "all" else (10,)
                        )
                        for key, x in scores.items():
                            pieces[group, seed, model, key].append(x)
    users = np.concatenate(ids)
    if len(np.unique(users)) != len(users):
        raise ValueError("Profils fragmentés")
    order = users.argsort()
    result = defaultdict(dict)
    for group, model, key in sorted({(g, m, k) for g, _, m, k in pieces}):
        result[group][model, key] = np.stack(
            [np.concatenate(pieces[group, s, model, key])[order] for s in SEEDS]
        )
    return users[order], result


def rank_report(source: Path, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    m, p = verified(source, False)
    parent = folder("full-main", "exports")
    ref = big_rank_probe.reference(parent)
    rp = ref["protocol"]
    if (
        p["source"] != digest(parent / "manifest.json")
        or p["parent"] != ref["protocol_hash"]
        or p["ranker"] != digest(Path(big_rank_probe.__file__))
        or tuple(p["models"]) != MODELS
        or p["split"] != "val"
        or m["events"] != rp["val_n"]
        or any(m[k] != rp[k] for k in ("panel_sha256", "sample_sha256"))
        or digest(parent / "users.json") != ref["checksums"]["users.json"]
    ):
        raise ValueError("Référence Big différente")
    protocol = dict(
        rp,
        models=list(MODELS),
        config_hashes={k: rp["config_hashes"]["E2"] for k in MODELS},
        evaluator=p["script"],
        ranker=p["ranker"],
        summary=digest(Path(__file__)),
        parent=p["parent"],
        source=digest(source / "manifest.json"),
        scope="ranking_only",
        trace_layout="one row per profile, ordered index/item and <seed>-<model> ranks",
        profile_code=digest(Path(sys.modules[profile_measures.__module__].__file__)),
    )
    signature = fingerprint(protocol)
    repeat = rp["bootstrap"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "output"
        work.mkdir()
        users, groups = compact_traces(work / "traces.jsonl", sorted(source.glob("part-*.npz")))
        if len(users) != p["users"]:
            raise ValueError("Effectifs inattendus")
        series = groups["all"]
        keys = sorted({key for model, key in series})
        old = read(parent / "users.json")
        for i, seed in enumerate(SEEDS):
            for model in ("E2", "E7"):
                for key in keys:
                    values = [old[str(seed)][model][str(uid)][key] for uid in users]
                    np.testing.assert_allclose(values, series[model, key][i], rtol=0, atol=1e-12)
        del old
        print("E2/E7 par profil conformes à full-main", len(users), flush=True)
        rows, aggregate = [], []
        for model in MODELS:
            for key in keys:
                values = series[model, key]
                estimates = {key: values}
                if model != "E2":
                    estimates["delta_" + key] = values - series["E2", key]
                for name, x in estimates.items():
                    aggregate.append(
                        dict(
                            model=model,
                            metric=name,
                            seeds=SEEDS,
                            protocol_hash=signature,
                            **paired(x, repeat),
                        )
                    )
                    for seed, v in zip(SEEDS, x, strict=True):
                        mean, lo, hi = metrics.ci(v, validation.PANEL_SEED, repeat)
                        rows.append(
                            dict(
                                model=model,
                                run_id=f"colab-full-{model}-{seed}",
                                seed=seed,
                                mode="real",
                                split="val",
                                simulator="next_item",
                                metric=name,
                                value=mean,
                                n=len(users),
                                lower_ci=lo,
                                upper_ci=hi,
                                protocol_hash=signature,
                            )
                        )
        save(
            work / "validation.json",
            dict(
                contrasts={
                    g: differences(x, keys if g == "all" else ["NDCG@10", "HR@10"], repeat)
                    for g, x in groups.items()
                },
                groups=list(groups),
                events=m["events"],
            ),
        )
        save(work / "aggregate.json", aggregate)
        save(work / "results.json", rows)
        with (work / "results.csv").open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save(
            work / "manifest.json",
            dict(
                mode="real",
                split="val",
                simulator="next_item",
                protocol=protocol,
                protocol_hash=signature,
                reference="E2",
                users=len(users),
                checkpoints=p["checkpoints"],
                seconds=m["seconds"] + time.perf_counter() - started,
                checksums={f.name: digest(f) for f in sorted(work.iterdir())},
            ),
        )
        if dest.exists():
            raise FileExistsError(dest)
        work.rename(dest)
    print(dest, len(rows), "lignes", len(aggregate), "agrégats")


def context_report(source: Path) -> None:
    dest = source / "summary"
    if dest.exists():
        raise FileExistsError(dest)
    m, p = verified(source, True)
    parent = folder("colab-v1", "contextual")
    old = read(parent / "manifest.json")
    summary = read(parent / "summary/manifest.json")
    if (
        p["source"] != digest(parent / "manifest.json")
        or p["parent"] != old["protocol_hash"]
        or p["scoring"] != digest(Path(ablation_ranks.__file__))
        or p["feedback"] != "predicted"
        or p["simulator"] != "contextual"
        or p["horizon"] != 20
        or p["catalogue"] != 128
        or tuple(p["policies"]) != MODELS
        or tuple(p["scenarios"]) != SCENARIOS
        or protocol_hash(p) != m["protocol_hash"]
        or summary["source"] != p["source"]
        or digest(parent / "summary/profiles.npz") != summary["checksums"]["profiles.npz"]
        or m["decisions"] != p["users"] * 20 * len(MODELS) * len(SEEDS) * len(SCENARIOS)
    ):
        raise ValueError("Protocole contextuel incompatible")
    cat = catalogue(True)
    duration = np.array([(item["duration_ms"] or 0) / 1000 for item in cat.items])
    profiles = load_npz(source / "profiles.npz")
    previous = load_npz(parent / "summary/profiles.npz")
    users, hist = profiles["users"], profiles["hist"]
    if not np.array_equal(users, previous["users"]) or len(users) != p["users"]:
        raise ValueError("Profils de référence différents")
    values = defaultdict(list)
    coverage = defaultdict(list)
    for seed in SEEDS:
        panel = None
        for scenario in SCENARIOS:
            for model in MODELS:
                name = f"{seed}-{scenario}-{model}.npz"
                if model in ("E2", "E7") and m["checksums"][name] != old["checksums"][name]:
                    raise ValueError("Trace de référence différente")
                trace = load_npz(source / name)
                current = trace.pop("panels")
                if panel is None:
                    panel = current
                if (
                    not np.array_equal(panel, current)
                    or set(trace) != set(FIELDS)
                    or trace["video_id"].shape != (len(users), 20)
                ):
                    raise ValueError("Trajectoire incompatible")
                check_trace(
                    trace,
                    panel,
                    hist if scenario == "warm" else np.zeros_like(hist),
                    duration,
                    p["gap_seconds"],
                )
                scores = session_metrics(cat.nodes.numpy(), cat.roots.numpy(), trace)
                for key, x in scores.items():
                    values[scenario, model, key].append(x)
                coverage[scenario, model].append(len(np.unique(trace["video_id"])) / len(cat.available))
        print(seed, "trajectoires vérifiées", flush=True)
    series = {k: np.stack(x) for k, x in values.items()}
    for (a, b, c), x in series.items():
        if b in ("E2", "E7"):
            np.testing.assert_allclose(x, previous[f"{a}-{b}-{c}"], rtol=0, atol=1e-12, equal_nan=True)
    rows, contrasts = [], {}
    for scenario in SCENARIOS:
        data = {(b, c): x for (a, b, c), x in series.items() if a == scenario}
        for model in MODELS:
            for key in (
                "ILD",
                "repeat_level_1",
                "repeat_level_2",
                "repeat_level_3",
                "recent_root",
                "ahsa_f",
                "watch_normalized",
                "entropy_bits",
                "seconds_per_step",
            ):
                x = data[model, key]
                stats = paired(x, p["bootstrap"])
                if model != "E2":
                    stats["delta"] = paired(x - data["E2", key], p["bootstrap"])
                rows.append(dict(scenario=scenario, model=model, metric=key, **stats))
        contrasts[scenario] = differences(data, sorted({r["metric"] for r in rows}), p["bootstrap"])
    report = dict(
        **{
            k: p[k]
            for k in (
                "mode",
                "simulator",
                "feedback",
                "seeds",
                "users",
                "horizon",
                "catalogue",
                "train_catalogue",
                "bootstrap",
                "window_seconds",
            )
        },
        protocol_hash=m["protocol_hash"],
        decisions=m["decisions"],
        new_decisions=m["new_decisions"],
        seconds=m["seconds"],
        metrics=rows,
        contrasts=contrasts,
        coverage=[
            dict(scenario=a, model=b, by_seed=v, mean=float(np.mean(v))) for (a, b), v in coverage.items()
        ],
        history_mean=float((hist > 0).sum(1).mean()),
    )
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest / "profiles.npz", users=users, **{"-".join(k): v for k, v in series.items()})
    save(dest / "aggregate.json", report)
    with (dest / "results.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "scenario",
                "model",
                "metric",
                "reference",
                "value",
                "lower_ci",
                "upper_ci",
                "n",
                "seed_std",
                *SEEDS,
            ]
        )
        for row in rows:
            for ref, x in [("", row)] + ([("E2", row["delta"])] if "delta" in row else []):
                writer.writerow(
                    [
                        row["scenario"],
                        row["model"],
                        row["metric"],
                        ref,
                        *(x[k] for k in ("value", "lower_ci", "upper_ci", "n", "seed_std")),
                        *x["by_seed"],
                    ]
                )
    save(
        dest / "manifest.json",
        dict(
            source=digest(source / "manifest.json"),
            script=digest(Path(__file__)),
            metrics=digest(Path(context_summary.__file__)),
            checksums={f.name: digest(f) for f in sorted(dest.iterdir())},
        ),
    )
    print(dest, len(rows), "mesures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["ranking", "context"])
    parser.add_argument("source")
    parser.add_argument("--output", default="full-ablations")
    a = parser.parse_args()
    if a.kind == "ranking":
        rank_report(folder(a.source, "ablation_ranks"), folder(a.output, "exports"))
    else:
        context_report(folder(a.source, "contextual"))
