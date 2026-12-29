"""Audit and import the owner's December ablations. Inference only, no mutation of reference runs."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import duckdb
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import ART, fingerprint, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import Catalogue
from ai_engine.rec_lab.evaluation.validation import plan, shared_encoder
from ai_engine.rec_lab.training.engine import networks, setup
from ai_engine.rec_lab.training.stream import Split
from scripts import colab_ablations as notebook
from scripts.build_colab_ablations import package, reference
from scripts.import_colab import identities, publish

RELEASE = "4da6c67a0569c046860f6a44d940269bd76c7ca153b5e9d2c01f6c6e6795ef75"
INDEX_PREFIX = "3e89df27d350"
RUNS = [notebook.run_id(*pair) for pair in notebook.ALL]


def unpack(archive: Path, stage: Path, ref: dict) -> None:
    if digest(archive) != RELEASE:
        raise ValueError("Archive différente de la campagne vérifiée du 29 décembre")
    files = {
        f"runs/{notebook.run_id(model, seed)}/{name}"
        for model, seed in notebook.ALL
        for name in notebook.run_files(model)
    }
    with ZipFile(archive) as z:
        if (
            sorted(z.namelist()) != sorted(files | {"index.json"})
            or any(not 0 < x.file_size <= 2**21 for x in z.infolist())
            or z.testzip() is not None
        ):
            raise ValueError("Inventaire ou CRC incorrect")
        idx = json.loads(z.read("index.json"))
        if (
            fingerprint(idx)[:12] != INDEX_PREFIX
            or idx["version"] != 1
            or idx["campaign"] != "ablations-v1"
            or idx["complete"] is not True
            or idx["runs"] != RUNS
            or any(idx[k] != ref[k] for k in ("code_hash", "config_hash"))
            or set(idx["checksums"]) != files
        ):
            raise ValueError("Index de campagne incompatible")
        for name in sorted(files):
            out = stage / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as f:
                f.write(z.read(name))
            if digest(out) != idx["checksums"][name]:
                raise ValueError(f"Empreinte différente pour {name}")


def check_metrics(directory: Path, meta: dict) -> None:
    rows = [json.loads(x) for x in (directory / "logs.jsonl").read_text(encoding="utf8").splitlines()]
    with duckdb.connect(config={"threads": 1, "memory_limit": "64MB"}) as db:
        observed = db.execute(
            "select step,stage,epoch,split,value from read_parquet(?) order by step",
            [str(directory / "metrics.parquet")],
        ).fetchall()
    if (
        observed
        != [(i, row["stage"], row["epoch"], row["split"], row["value"]) for i, row in enumerate(rows, 1)]
        or any(
            r["step"] != i or r["seconds"] <= 0 or not math.isfinite(r["seconds"])
            for i, r in enumerate(rows, 1)
        )
        or not math.isclose(rows[-1]["progress"], 1.0)
        or not math.isfinite(meta["seconds"])
        or meta["seconds"] <= 0
        or meta["best_loss"]
        != min(row["value"] for row in rows if row["stage"] == "cql" and row["split"] == "val")
    ):
        raise ValueError(f"Journal incohérent pour {directory.name}")


def check_weights(directory: Path, meta: dict, cat: Catalogue) -> dict:
    def weights(name):
        return torch.load(directory / name, map_location="cpu", weights_only=True)

    net = networks(cat, meta["config"], meta["model"])
    net.load_state_dict(weights("checkpoint_best.pt"), strict=True)
    net.eval().requires_grad_(False)
    if (
        not all(torch.isfinite(t).all() for t in net.state_dict().values())
        or {k: sum(t.numel() for t in module.parameters()) for k, module in net.items()}
        != meta["architecture"]
    ):
        raise ValueError("Paramètres incompatibles")
    stages = {"pretrain": "encoder", "judge": "judge", "cql": "critic"}
    if meta["model"] != "E3":
        stages["ahsa"] = "ahsa"
    for stage, module in stages.items():
        best = net[module].state_dict()
        saved = weights(stage + ".pt")
        if saved.keys() != best.keys() or any(not torch.equal(best[k], saved[k]) for k in best):
            raise ValueError("Poids de phase différents du meilleur modèle")
    seed = meta["seed"]
    base = ART / "runs" / f"colab-full-E7-{seed}"
    for stage in ("pretrain", "judge") + (("ahsa",) if meta["model"] == "E8" else ()):
        if digest(base / f"{stage}.pt") != digest(directory / f"{stage}.pt"):
            raise ValueError(f"Phase commune différente : {stage}")
    last = weights("checkpoint_last.pt")
    net.load_state_dict(last["net"], strict=True)
    net.critic.load_state_dict(last["target"], strict=True)
    if (
        not all(torch.isfinite(t).all() for t in net.state_dict().values())
        or last["best"] != meta["best_loss"]
        or not last["optimizer"]["state"]
        or not torch.is_tensor(last["cuda_rng"])
    ):
        raise ValueError("État de reprise invalide")
    return dict(
        run_id=meta["run_id"],
        seconds=meta["seconds"],
        best_loss=meta["best_loss"],
        device=meta["hardware"],
        parameters=meta["parameters"],
        sha256=meta["best_sha256"],
    )


def import_release(archive: Path) -> list[dict]:
    setup(2026)
    ref = reference()
    package()  # Reconstruct every CUDA source and check its digest against the six original runs.
    base = ART / "runs"
    audit = []
    with tempfile.TemporaryDirectory(dir=ART) as tmp:
        stage = Path(tmp)
        unpack(archive, stage, ref)
        data = root(True)
        cat = Catalogue(data)
        original, local = identities(data, cat)
        if any(ref[k] != v for k, v in original.items()):
            raise ValueError("Provenance Colab différente")
        for label in ("train", "val"):
            ds = Split(data, label, ref["config"])
            if ds.hashes != ref["partitions"][label] or (ds.n, ds.users) != (
                ref[label + "_n"],
                ref[label + "_users"],
            ):
                raise ValueError("Données incompatibles")
        manifests = []
        for seed in notebook.SEEDS:
            group = {key: f"colab-full-{key}-{seed}" for key in ("E2", "E7")}
            if (
                shared_encoder(True, dict(group, Greedy="greedy:" + group["E2"], Popularity="popularity"))
                is None
            ):
                raise ValueError("Encodeurs de référence différents")
            manifests.extend(read(base / rid / "manifest.json") for rid in group.values())
        for model, seed in notebook.ALL:
            if notebook.inspect_run(stage, ref, model, seed) != "terminé":
                raise ValueError("Calcul inachevé")
            directory = stage / "runs" / notebook.run_id(model, seed)
            manifest = directory / "manifest.json"
            m = read(manifest)
            if m["runtime"] != ref["runtime"] or m["hardware"] != ref["hardware"]:
                raise ValueError("Environnement différent de la référence")
            check_metrics(directory, m)
            audit.append(check_weights(directory, m, cat))
            adapted = dict(
                m,
                **local,
                origin=dict(
                    provider="Colab",
                    archive_sha256=RELEASE,
                    original_manifest_sha256=digest(manifest),
                    training_hashes=original,
                    usage="evaluation_and_inference_only",
                ),
            )
            manifest.rename(directory / "manifest.colab.json")
            save(manifest, adapted)
            manifests.append(adapted)
        plan(manifests)
        publish(stage / "runs", base, RUNS)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(import_release(parser.parse_args().archive), indent=2))
