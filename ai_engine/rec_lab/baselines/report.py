"""Read the supervised pilot without importing torch or loading weights."""

import hashlib
import json
import math
from pathlib import Path


def verified(art: Path, pilot: dict) -> tuple[dict, float]:
    def path(*parts: str) -> Path:
        file = (art / "sequential/pilot-e0").joinpath(*parts).resolve()
        if not file.is_relative_to(art.resolve()):
            raise ValueError("Fichier E0 hors stockage")
        return file

    def read(*parts: str) -> dict:
        return json.loads(path(*parts).read_text(encoding="utf8"))

    def digest(*parts: str) -> str:
        with path(*parts).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    data = read("manifest.json")
    p = pilot["protocol"]
    if (
        p["seeds"] != [42, 73, 101]
        or data["config_hash"]
        != hashlib.sha256(json.dumps(data["config"], sort_keys=True).encode()).hexdigest()
    ):
        raise ValueError("Configuration ou graines E0 inattendues")
    if (
        data["mode"] != pilot["mode"]
        or data["mode"] != "real"
        or data["split"] != pilot["split"]
        or data["split"] != "val"
        or data["reference"] != "pilot-main"
        or data["panel_sha256"] != p["panel_sha256"]
        or data["config_hash"] != p["config_hashes"]["E2"]
        or any(
            data["protocol"][k] != p[k]
            for k in (
                "candidates",
                "train_n",
                "val_n",
                "seeds",
                "bootstrap",
                "sample_sha256",
                "split_hash",
                "feature_hash",
                "panel_seed",
                "tie_seed",
            )
        )
        or data["aggregate_sha256"] != digest("aggregate.json")
    ):
        raise ValueError("Comparaison E0 non appariée")
    seconds = 0.0
    for kind in ("GRU4Rec", "SASRec"):
        for seed in p["seeds"]:
            rid = f"pilot-e0-{kind}-{seed}"
            m = read(rid, "manifest.json")
            if (
                data["runs"][rid] != digest(rid, "manifest.json")
                or m["run_id"] != rid
                or m["model"] != kind
                or m["seed"] != seed
                or m["panel_sha256"] != p["panel_sha256"]
                or m["best_sha256"] != digest(rid, "checkpoint_best.pt")
                or any(
                    data[k] != m[k]
                    for k in (
                        "mode",
                        "split",
                        "data_hash",
                        "config",
                        "config_hash",
                        "train_sha256",
                        "sources",
                        "protocol",
                    )
                )
                or any(
                    m["checksums"][n] != digest(rid, n)
                    for n in ("traces.jsonl", "users.json", "checkpoint_last.pt")
                )
            ):
                raise ValueError("Checkpoint E0 incompatible")
            seconds += m["seconds"]
    rows = read("aggregate.json")
    expected = {
        (model, f"{prefix}{metric}@{k}")
        for model in ("GRU4Rec", "SASRec")
        for prefix in ("", "delta_")
        for metric in ("HR", "Recall", "NDCG")
        for k in (5, 10, 20)
    }
    if (
        len(rows) != len(expected)
        or {(r["model"], r["metric"]) for r in rows} != expected
        or any(
            r["n"] != pilot["users"]
            or any(not math.isfinite(r[k]) for k in ("value", "lower_ci", "upper_ci", "seed_std"))
            for r in rows
        )
    ):
        raise ValueError("Résultats E0 incomplets")
    return dict(
        export_id="pilot-e0",
        mode="real",
        split="val",
        reference="E2",
        protocol_hash=digest("manifest.json"),
        users=pilot["users"],
        metrics=rows,
        **{k: p[k] for k in ("train_n", "val_n", "candidates", "seeds", "bootstrap")},
    ), seconds
