"""Independent checks of full-ablations. No training, replay or re-selection of checkpoints."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue, engine
from ai_engine.rec_lab.common import fingerprint, folder, read
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import metrics
from ai_engine.rec_lab.evaluation.contextual import SCENARIOS
from ai_engine.rec_lab.models.cql import features
from scripts import ablation_report, import_ablations
from scripts.ablation_ranks import CONTRASTS, MODELS, SEEDS
from scripts.review_big import paired_interval


def check_interval(values, row):
    valid = np.isfinite(values).all(axis=0)
    if int(valid.sum()) != row["n"]:
        raise ValueError("Effectif différent")
    expected = paired_interval(values[:, valid], 1000, 2026)
    np.testing.assert_allclose(
        expected, [row[x] for x in ("value", "lower_ci", "upper_ci", "seed_std")], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(values[:, valid].mean(1), row["by_seed"], atol=1e-12, rtol=0)


def check_ranking(dest: Path) -> None:
    manifest = read(dest / "manifest.json")
    if (
        manifest["split"] != "val"
        or manifest["mode"] != "real"
        or fingerprint(manifest["protocol"]) != manifest["protocol_hash"]
    ):
        raise ValueError("Export hors validation")
    ablation_report.verify_files(
        dest,
        {"validation.json", "results.csv", "results.json", "aggregate.json", "traces.jsonl"},
        manifest["checksums"],
    )
    # Compute all target metrics directly from the compact traces with the original definition.
    users = set()
    totals = 0
    series = {}
    strata = {name: {} for name in ("recent", "other", "new", "seen")}
    recent_events = 0
    with (dest / "traces.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["user"] in users or not row["index"] or len(row["index"]) != len(row["item"]):
                raise ValueError("Profil mal formé")
            users.add(row["user"])
            totals += len(row["index"])
            ranks = np.array([[row[f"{s}-{m}"] for m in MODELS] for s in SEEDS], dtype=int)
            if ranks.shape != (3, 5, len(row["index"])) or ranks.min() < 1 or ranks.max() > 128:
                raise ValueError("Rangs invalides")
            hit = ranks[:, :, None, :] <= np.array([5, 10, 20])[:, None]
            series[row["user"]] = np.stack(
                (np.mean(hit, axis=-1), np.mean(hit / np.log2(1 + ranks[:, :, None, :]), axis=-1))
            )
            recent, new = np.array(row["recent"]), np.array(row["new"])
            if any(v.dtype != bool or v.shape != (ranks.shape[-1],) for v in (recent, new)):
                raise ValueError("Groupes non alignés")
            recent_events += int(recent.sum())
            top = np.stack((ranks <= 10, (ranks <= 10) / np.log2(1 + ranks)))
            for name, mask in zip(strata, (recent, ~recent, new, ~new), strict=True):
                if mask.any():
                    strata[name][row["user"]] = top[..., mask].mean(axis=-1)
    if len(users) != 6884 or totals != 1156061:
        raise ValueError("Validation incomplète")
    # A fixed bootstrap draw indexes sorted user IDs, independently of the shard order.
    x = np.stack([series[u] for u in sorted(users)], axis=-1)
    agg = read(dest / "aggregate.json")
    groups = read(dest / "validation.json")["contrasts"]
    pairs = groups["all"]
    if len(agg) != 54 or len(pairs) != 30 or set(groups) != {"all", *strata}:
        raise ValueError("Synthèse de classement incomplète")
    for record in agg + pairs:
        prefix, k = record["metric"].removeprefix("delta_").split("@")
        values = x[("HR", "NDCG").index(prefix), :, :, (5, 10, 20).index(int(k))]
        diff = values[:, MODELS.index(record["model"])]
        ref = record.get("reference", "E2" if record["metric"].startswith("delta_") else None)
        if ref:
            diff = diff - values[:, MODELS.index(ref)]
        check_interval(diff, record)
    for name, values in strata.items():
        group = np.stack([values[u] for u in sorted(values)], axis=-1)
        rows = groups[name]
        if {(r["metric"], r["model"], r["reference"]) for r in rows} != {
            (key, a, b) for key in ("HR@10", "NDCG@10") for a, b in CONTRASTS
        } or len(rows) != 10:
            raise ValueError("Comparaisons de groupe incomplètes")
        for r in rows:
            scores = group[("HR@10", "NDCG@10").index(r["metric"])]
            check_interval(
                scores[:, MODELS.index(r["model"])] - scores[:, MODELS.index(r["reference"])], r
            )
    print("Big", totals, "événements", len(users), "profils", recent_events, "réexpositions")
    print(len(agg) + len(pairs), "intervalles globaux et", 10 * len(strata), "par groupe")


@torch.inference_mode()
def check_sessions(path: Path) -> None:
    _, p = ablation_report.verified(path, True)
    summary = path / "summary"
    index = read(summary / "manifest.json")
    if index["source"] != digest(path / "manifest.json"):
        raise ValueError("Sources différentes")
    ablation_report.verify_files(
        summary, {"profiles.npz", "results.csv", "aggregate.json"}, index["checksums"]
    )
    report = read(summary / "aggregate.json")
    scores = ablation_report.load_npz(summary / "profiles.npz")
    warm = ablation_report.load_npz(path / "profiles.npz")
    np.testing.assert_array_equal(scores["users"], warm.pop("users"))
    cat = catalogue(True)
    torch.set_num_threads(1)
    sample = np.sort(np.random.default_rng(2026).choice(p["users"], size=8, replace=False))
    sessions = 0
    for scenario in SCENARIOS:
        for row in report["contrasts"][scenario]:

            def data(model):
                return scores[f"{scenario}-{model}-{row['metric']}"]

            check_interval(data(row["model"]) - data(row["reference"]), row)
    for i, seed in enumerate(SEEDS):
        group = {k: engine(True, p["pairs"][str(seed)][k])[0] for k in MODELS}
        for scenario in SCENARIOS:
            for model in ("E3", "E6", "E8"):
                trace = ablation_report.load_npz(path / f"{seed}-{scenario}-{model}.npz")
                panels = torch.tensor(trace["panels"][sample] + 1)
                history = {
                    k: torch.from_numpy(v[sample] if scenario == "warm" else np.zeros_like(v[sample]))
                    for k, v in warm.items()
                }
                net = group[model]
                # The original prefix stays masked for the entire session.
                valid = (panels[:, :, None] != history["hist"][:, None, -20:]).all(-1)
                for t in range(20):
                    state = dict(
                        history,
                        elapsed=history["elapsed"].float(),
                        step=torch.full((len(sample),), float(t)),
                    )
                    args = features(net.encoder, net.ahsa, state, panels, model)[0]
                    q = net.critic(*args)
                    idx = torch.argsort(q.masked_fill(~valid, -torch.inf), descending=True, stable=True)[
                        :, :1
                    ]
                    video = panels.gather(1, idx)
                    valid &= panels != video
                    np.testing.assert_array_equal(video[:, 0].numpy() - 1, trace["video_id"][sample, t])
                    pred = group["E2"].judge(state, video)
                    np.testing.assert_allclose(
                        pred[:, 0].numpy(), trace["normalized"][sample, t], rtol=0, atol=1e-5
                    )
                    ref = group["E7"]
                    z, e, _, h, _ = ref.encoder(state, video)
                    penalty = ref.ahsa(state, video, z, e, h)[1]
                    np.testing.assert_allclose(
                        penalty[:, 0].numpy(), trace["ahsa_f"][sample, t], rtol=0, atol=1e-5
                    )
                    elapsed = torch.tensor(trace["elapsed_seconds"][sample, t, None])
                    feedback = torch.tensor(trace["normalized"][sample, t, None])
                    history["hist"] = torch.cat([history["hist"][:, 1:], video], 1)
                    history["feedback"] = torch.cat([history["feedback"][:, 1:], feedback], 1)
                    history["elapsed"] = torch.cat([history["elapsed"][:, 1:] + elapsed, elapsed], 1) * (
                        history["hist"] > 0
                    )
                for u in sample:
                    records = [
                        dict(
                            video_id=j,
                            category_paths=cat.paths[j + 1],
                            watch_ratio=None,
                            latency_ms=0,
                            normalized=float(w),
                        )
                        for j, w in zip(trace["video_id"][u], trace["normalized"][u], strict=True)
                    ]
                    values = metrics.session(records)
                    for key in (
                        "repeat_level_1",
                        "repeat_level_2",
                        "repeat_level_3",
                        "ILD",
                        "watch_normalized",
                        "entropy_bits",
                        "item_repeat",
                    ):
                        np.testing.assert_allclose(
                            scores[f"{scenario}-{model}-{key}"][i, u],
                            values.get(key, np.nan),
                            rtol=0,
                            atol=1e-10,
                            equal_nan=True,
                        )
                    sessions += 1
    print(
        sessions,
        "sessions",
        sessions * 20,
        "choix, retours et pénalités",
        len(CONTRASTS) * 9 * 2,
        "intervalles",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["ranking", "context", "both"], default="both", nargs="?")
    kind = parser.parse_args().kind
    for rid in import_ablations.RUNS:
        manifest = read(folder(rid) / "manifest.json")
        if digest(folder(rid) / "checkpoint_best.pt") != manifest["best_sha256"]:
            raise ValueError(rid)
    if kind != "context":
        check_ranking(folder("full-ablations", "exports"))
    if kind != "ranking":
        check_sessions(folder("full-ablations", "contextual"))
