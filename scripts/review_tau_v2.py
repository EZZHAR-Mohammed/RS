"""Verify a completed CPU pass and compare the selected V2 heads to their private Colab results."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from scripts import receive_tau_v2 as rec

trial = rec.trial


def compare_stats(actual, expected):
    for key in ("n", "states", "q05_median_q95_s"):
        if actual[key] != expected[key]:
            raise ValueError("Population ou quantiles différents " + key)
    # Tolerate at most five CPU vs CUDA threshold crossings on 22.6M pairs.
    delta = {k: actual[k] - expected[k] for k in ("lower", "upper", "all_lower")}
    if any(abs(v) > 5 for v in delta.values()):
        raise ValueError(f"Bornes différentes {delta}")
    for name, v in actual["errors"].items():
        other = expected["errors"][name]
        if v["n"] != other["n"] or not np.allclose(
            [v["mae"], v["bias"]], [other["mae"], other["bias"]], rtol=0, atol=1e-6
        ):
            raise ValueError("Erreurs différentes " + name)
    return delta


def metrics(rows: torch.Tensor):
    if not rows.isfinite().all() or (rows[:, 0] <= 0).any() or (rows[:, 1:] < 0).any():
        raise ValueError("Erreur par profil invalide")
    n, a, b = rows.T
    return dict(
        n=int(n.sum()),
        mae=float(a.sum() / n.sum()),
        mse=float(b.sum() / n.sum()),
        user_mae=float((a / n).mean()),
        user_mse=float((b / n).mean()),
    )


def groups(table):
    result = {}
    for name, row in table.items():
        if row["n"] <= 0 or min(row["sae"], row["sse"]) < 0:
            raise ValueError("Groupe incompatible")
        result[name] = dict(n=row["n"], mae=row["sae"] / row["n"], mse=row["sse"] / row["n"])
    return result


def compare_profiles(local: torch.Tensor, original: torch.Tensor) -> float:
    if local.shape != original.shape or not torch.equal(local[:, 0], original[:, 0]):
        raise ValueError("Profils non appariés")
    diff = float(((local[:, 1:] - original[:, 1:]).abs() / local[:, :1]).max())
    if not math.isfinite(diff) or diff > 2e-6:
        raise ValueError(f"Écart par profil trop élevé {diff}")
    return diff


def summarize(dest):
    manifest = read(dest / "manifest.json")
    if (
        manifest["script"] != digest(Path(rec.__file__))
        or manifest["notebook"] != rec.NOTEBOOK_SHA
        or manifest["checksums"]
        != {
            k: digest(dest / k)
            for k in (
                "profiles.npz",
                "validation.json",
                *("source/" + f for f in [*rec.FILES, "comparison.json", "index.json"]),
            )
        }
    ):
        raise ValueError("Contrôles ou traces modifiés")
    val = read(dest / "validation.json")
    source = dest / "source"
    if (val["mode"], val["split"], val["seed"], val["sample"], val["export"]) != (
        "real",
        "val",
        42,
        rec.prior.SAMPLE,
        rec.EXPORT_SHA,
    ):
        raise ValueError("Mauvais protocole")
    original = read(source / "comparison.json")
    with np.load(dest / "profiles.npz", allow_pickle=False) as npz:
        rows = {k: torch.from_numpy(npz[k]) for k in npz.files}
    if set(rows) != {*trial.ARMS, "no_user", "no_cross", "reference"}:
        raise ValueError("Variantes incomplètes")
    out, checks = {}, {}
    for arm, local in rows.items():
        summary = metrics(local)
        grouped = groups(val["groups"][arm])
        if (
            local.shape != (6884, 3)
            or summary["n"] != 1156061
            or [grouped[k]["n"] for k in ("recent", "later", "unmatched", "rare")]
            != [77240, 546827, 531994, 5017]
        ):
            raise ValueError("Population incorrecte " + arm)
        for key in ("mae", "mse"):
            aggregate = sum(v["n"] * v[key] for g, v in grouped.items() if g != "rare") / summary["n"]
            if abs(aggregate - summary[key]) > 1e-10:
                raise ValueError("Agrégation incohérente")
        out[arm] = dict(**summary, groups=grouped)
        if arm not in trial.ARMS:
            continue
        colab = original["arms"][arm]
        row = colab["selected"]
        values = val["results"][arm]
        last = trial.core.safe_load(source / arm / "checkpoint_last.pt")
        delta = compare_stats(values, row["corrected"])
        compare_stats(val["results"]["reference"], row["reference"])
        if any(abs(row[k] - summary[k]) > 1e-6 for k in ("mae", "mse", "user_mse", "user_mae")):
            raise ValueError("Prédictions non reproduites")
        if abs(summary["mse"] + val["regularizers"][arm] - row["loss"]) > 1e-6:
            raise ValueError("Perte non reproduite")
        checks[arm] = dict(
            bound_delta=delta,
            max_profile_abs_delta=compare_profiles(local, last["progress"]["best_profiles"]),
            delta_mse=summary["mse"] - row["mse"],
        )
        out[arm].update(
            epoch=row["epoch"],
            seconds=colab["seconds"],
            steps=colab["steps"],
            floor=values["floor"],
            ceiling=values["ceiling"],
            quantiles_s=values["q05_median_q95_s"],
        )
    deltas = {}
    for arm, other in rows.items():
        if arm == "v2":
            continue
        contrast = trial.paired(rows["v2"], other)
        if arm in trial.ARMS:
            rec.compare_intervals(contrast, original["v2_minus_control"][arm], 1e-6)
        changes = {}
        for group in ("recent", "later", "unmatched"):
            left, right = out["v2"]["groups"][group], out[arm]["groups"][group]
            changes[group] = (left["mse"] - right["mse"]) * left["n"] / out["v2"]["n"]
        win = (rows["v2"][:, 2] < other[:, 2]).sum().item()
        deltas[arm] = dict(
            paired=contrast,
            v2_lower_mse_profiles=win,
            mse_contributions=changes,
            relative_reduction_pct=100 * (1 - out["v2"]["mse"] / out[arm]["mse"]),
        )
    if val["effects"]["n"] != 22626807:
        raise ValueError("Décomposition incomplète")
    return dict(
        script=digest(Path(__file__)),
        manifest=digest(dest / "manifest.json"),
        seed=42,
        mode="real",
        split="val",
        bootstrap=trial.BOOTSTRAP,
        metrics=out,
        v2_minus=deltas,
        checks=checks,
        total_colab_s=sum(original["arms"][k]["seconds"] for k in trial.ARMS),
        validation_s=val["elapsed_s"],
        effects=val["effects"],
        initialization=val["initialization"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=folder(rec.ID, "tau_audits"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = summarize(args.dest)
    target = args.dest / "report.json"
    if args.verify:
        if read(target) != report:
            raise ValueError("Synthèse différente")
    elif target.exists():
        raise FileExistsError(target)
    else:
        save(target, report)
    for k, v in report["metrics"].items():
        print(k, "MSE", v["mse"], "MAE", v["mae"])
    print("Rapport", target, digest(target))
