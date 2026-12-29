"""Build publication tables from aggregate statistics. No evaluation or access to labels."""

import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ART = BASE / "artifacts"
PAPER = BASE / "docs/paper"
LOCK = "7253ab471dd4c20f59699dbcb1b52494ab4c01cce2518031b836138cc3f396c1"


def read(path):
    return json.loads(path.read_bytes())


def number(items, model, name, field="value"):
    rows = [r[field] for r in items if r["model"] == model and r["metric"] == name]
    if len(rows) != 1:
        raise ValueError(f"Missing or duplicate {model} {name}")
    return rows[0]


def rows(table):
    return "\n".join(" & ".join(str(v) for v in record) + r" \\" for record in table)


def display(value, digits=5):
    return "--" if value is None else f"{value:.{digits}f}"


def interval_plot(effects):
    """Plot the adjusted intervals with a common zero and raw, labelled axes."""
    lines = [r"\setlength{\unitlength}{1pt}", r"\begin{picture}(390,81)"]

    def x(v):
        return 240 + 12000 * v

    lines.append(r"\put(240,20){\line(0,1){60}}")
    lines.append(r"\put(72,20){\line(1,0){312}}")
    for i in range(-12, 13, 4):
        pos = x(i / 1000)
        lines.append(rf"\put({pos},16){{\line(0,1){{4}}}}")
        lines.append(rf"\put({pos},7){{\makebox(0,0){{{i}}}}}")
    for key, label, y in (("watch_raw", "Watch", 66), ("ILD", "ILD", 37)):
        e = effects[key]
        left, center, right = (x(e[k]) for k in ("lower_ci", "value", "upper_ci"))
        if not 72 <= left <= center <= right <= 384:
            raise ValueError("Final effect outside plot bounds")
        lines.append(rf"\put(8,{y}){{\makebox(0,0)[l]{{{label}}}}}")
        lines.append(rf"\put({left:.3f},{y}){{\line(1,0){{{right - left:.3f}}}}}")
        for bound in (left, right):
            lines.append(rf"\put({bound:.3f},{y - 4}){{\line(0,1){{8}}}}")
        lines.append(rf"\put({center:.3f},{y}){{\circle*{{5}}}}")
    return "\n".join([*lines, r"\end{picture}"])


def build():
    report_path = ART / "replays/small-v04"
    meta = read(report_path / "manifest.json")
    path = report_path / "aggregate.json"
    doc = read(path)
    if (
        doc["protocol_hash"] != LOCK
        or meta["protocol_hash"] != LOCK
        or meta["checksum"] != hashlib.sha256(path.read_bytes()).hexdigest()
        or doc["seed_order"] != [42, 73, 101]
        or doc["split"] != "small_eval"
    ):
        raise ValueError("Unexpected final report")
    metrics = doc["metrics"]
    big = read(ART / "exports/full-ablations/aggregate.json")
    ctx = read(ART / "contextual/full-ablations/summary/aggregate.json")
    warm = [r for r in ctx["metrics"] if r["scenario"] == "warm"]
    cold = [r for r in ctx["metrics"] if r["scenario"] == "cold"]
    tables = {"BigRows": [], "SmallRows": [], "PrimaryRows": [], "SeedRows": []}
    elapsed = 0
    for policy in ("E2", "E3", "E6", "E7", "E8"):
        runs = [read(ART / f"runs/colab-full-{policy}-{s}/manifest.json") for s in doc["seed_order"]]
        seconds = sum(m["seconds"] for m in runs)
        elapsed += seconds
        tables["BigRows"].append(
            [
                policy,
                display(number(big, policy, "NDCG@10"), 6),
                display(number(big, policy, "HR@10"), 5),
                display(number(warm, policy, "ILD"), 5),
                display(100 * number(warm, policy, "repeat_level_1"), 2),
                display(100 * number(cold, policy, "repeat_level_1"), 2),
                display(seconds / 3600, 2),
            ]
        )
    for policy in ("Popularity", "Greedy", "E2", "E7"):
        tables["SmallRows"].append(
            [
                policy,
                *(display(number(metrics, policy, k)) for k in ("watch_raw", "watch_normalized", "ILD")),
                *(
                    display(100 * number(metrics, policy, k), 2)
                    for k in ("repeat_level_1", "repeat_level_2", "repeat_level_3")
                ),
                display(100 * doc["coverage"][policy]["mean"], 2),
            ]
        )
    for name, label in (("watch_raw", "Watch"), ("ILD", "ILD")):
        effect = doc["primary"]["effects"][name]
        tables["PrimaryRows"].append(
            [
                label,
                effect["n"],
                *(display(effect[k], 6) for k in ("e2", "e7", "value", "lower_ci", "upper_ci")),
                display(effect["relative_pct"], 3),
            ]
        )
        diffs = [number(metrics, "E7", "delta_" + name, k) for k in ("by_seed", "seed_std")]
        tables["SeedRows"].append([label, *(display(x, 6) for x in [*diffs[0], diffs[1]])])
    with (PAPER / "small_metrics.csv").open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "model",
                "metric",
                "n",
                "mean",
                "ci95_low",
                "ci95_high",
                "seed_42",
                "seed_73",
                "seed_101",
                "sample_sd",
                "primary_ci975_low",
                "primary_ci975_high",
            ]
        )
        for r in metrics:
            main = (
                doc["primary"]["effects"].get(r["metric"].removeprefix("delta_"), {})
                if r["model"] == "E7" and r["metric"].startswith("delta_")
                else {}
            )
            out.writerow(
                [
                    *[r[k] for k in ("model", "metric", "n", "value", "lower_ci", "upper_ci")],
                    *r["by_seed"],
                    r["seed_std"],
                    main.get("lower_ci"),
                    main.get("upper_ci"),
                ]
            )
    macros = [r"\newcommand{\%s}{%%" % k + "\n" + rows(t) + "\n}" for k, t in tables.items()]
    macros.append(r"\newcommand{\HoursTotal}{" + display(elapsed / 3600, 2) + "}")
    macros.append(r"\newcommand{\EffectPlot}{%" + "\n" + interval_plot(doc["primary"]["effects"]) + "\n}")
    (PAPER / "final_tables.tex").write_text("\n".join(macros) + "\n", encoding="utf8", newline="\n")
    print(len(metrics), "metrics", meta["checksum"])


if __name__ == "__main__":
    build()
