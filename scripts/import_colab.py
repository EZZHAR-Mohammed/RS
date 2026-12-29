"""Import the audited Colab release for evaluation. Never resume it as a CPU training run."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_engine.rec_lab.common import ART, config, fingerprint, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.data.batches import Catalogue
from ai_engine.rec_lab.evaluation.validation import plan
from ai_engine.rec_lab.training.engine import networks, setup
from ai_engine.rec_lab.training.stream import Split
from scripts.colab_pack import adapt

# Pinned after the independent December audit. Never trust a checksum supplied by a ZIP.
RELEASE = "6c184392919116a706cedd5d7c9ad6a315dabb877b9e0770b56c732635c2bf13"
FILES = (
    "config.yaml",
    "manifest.json",
    "summary.json",
    "progress.json",
    "logs.jsonl",
    "metrics.parquet",
    "pretrain.pt",
    "judge.pt",
    "cql.pt",
    "checkpoint_last.pt",
    "checkpoint_best.pt",
)


def encoded_hash(doc: dict) -> str:
    return hashlib.sha256(
        json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def identities(data: Path, cat: Catalogue) -> tuple[dict, dict]:
    """Compare the original LF JSON byte for byte after two documented metadata differences."""
    raw = read(data.parents[1] / "raw/manifest.json")
    split = read(data / "split_manifest.json")
    feature = read(data / "feature_manifest.json")
    local = dict(
        data_hash=fingerprint(raw),
        split_hash=digest(data / "split_manifest.json"),
        feature_hash=digest(data / "feature_manifest.json"),
    )
    if (
        local["data_hash"] != split["data_hash"]
        or split["config"] != config("data")
        or digest(data / "taxonomy.parquet") != feature["taxonomy"]
    ):
        raise ValueError("Manifestes locaux incompatibles")
    titles = feature["text"].pop("titles", None)
    if titles is not None and titles != fingerprint([r["title"] for r in cat.items]):
        raise ValueError("Titres incompatibles")
    raw.setdefault("archive_license", "CC-BY-SA-4.0 (KuaiRec 2.0/LICENSE)")
    split["data_hash"] = fingerprint(raw)
    original = dict(
        data_hash=split["data_hash"], split_hash=encoded_hash(split), feature_hash=encoded_hash(feature)
    )
    return original, local


def unpack(archive: Path, dest: Path, ids: list[str]) -> None:
    if digest(archive) != RELEASE:
        raise ValueError("Archive différente de la campagne Colab auditée")
    entries = {}
    for rid in ids:
        for name in FILES + (("ahsa.pt",) if "-E7-" in rid else ()):
            target = "manifest.colab.json" if name == "manifest.json" else name
            entries[f"colab-artifacts/runs/{rid}/{name}"] = dest / rid / target
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(entries) or z.testzip() is not None:
            raise ValueError("Inventaire ou CRC invalide")
        for name, out in entries.items():
            out.parent.mkdir(exist_ok=True)
            with out.open("xb") as f:
                f.write(z.read(name))


def publish(stage: Path, runs: Path, ids: list[str]) -> None:
    # Check all conflicts before publishing the first complete directory.
    for rid in ids:
        target = runs / rid
        if target.resolve().parent != runs.resolve() or target.is_symlink():
            raise ValueError(f"Destination invalide {rid}")
        if target.exists():
            for f in (stage / rid).iterdir():
                other = target / f.name
                if not other.is_file() or other.is_symlink() or digest(other) != digest(f):
                    raise FileExistsError(f"Conflit conservé {rid}/{f.name}")
    for rid in ids:
        if not (runs / rid).exists():
            (stage / rid).rename(runs / rid)


def import_release(archive: Path) -> list[str]:
    setup(2026)
    data, runs = root(True), ART / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cfg = config("data") | config("baseline") | config("full")
    rules = config("replay")
    ids = [f"colab-full-{k}-{s}" for s in rules["seeds"] for k in rules["models"]]
    if rules["seeds"] != [42, 73, 101] or rules["models"] != ["E2", "E7"]:
        raise ValueError("Graines ou modèles différents de la campagne vérifiée")
    with tempfile.TemporaryDirectory(dir=ART) as temp:
        stage = Path(temp)
        unpack(archive, stage, ids)
        cat = Catalogue(data)
        original, local = identities(data, cat)
        parts = {s: Split(data, s, cfg) for s in ("train", "val")}
        meta = [read(stage / rid / "manifest.colab.json") for rid in ids]
        plan(meta)
        for rid, m in zip(ids, meta, strict=True):
            path = stage / rid
            if (
                m["run_id"] != rid
                or rid != f"colab-full-{m['model']}-{m['seed']}"
                or m["mode"] != "real"
                or m["device"] != "cuda"
                or m["config"] != cfg
                or yaml.safe_load((path / "config.yaml").read_text()) != cfg
                or fingerprint(cfg) != m["config_hash"]
                or fingerprint(m["sources"]) != m["code_hash"]
                or any(m[k] != v for k, v in original.items())
                or any(
                    len(p.hashes) != 32
                    or p.hashes != m["partitions"][s]
                    or p.n != m[s + "_n"]
                    or p.users != m[s + "_users"]
                    for s, p in parts.items()
                )
                or digest(path / "checkpoint_best.pt") != m["best_sha256"]
            ):
                raise ValueError(f"Contrat incompatible {rid}")
            for name, sha in m["sources"].items():
                py = Path("ai_engine/rec_lab") / name
                if (
                    digest(py) != sha
                    and hashlib.sha256(adapt(name, py.read_text(encoding="utf8")).encode()).hexdigest()
                    != sha
                ):
                    raise ValueError(f"Source incompatible {name}")
            net = networks(cat, cfg, m["model"])
            net.load_state_dict(
                torch.load(path / "checkpoint_best.pt", map_location="cpu", weights_only=True)
            )
            if any(not torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError(f"Poids non finis {rid}")
            save(
                path / "manifest.json",
                dict(
                    m,
                    **local,
                    origin=dict(
                        provider="Colab",
                        archive_sha256=RELEASE,
                        original_manifest_sha256=digest(path / "manifest.colab.json"),
                        training_hashes=original,
                        usage="evaluation_and_inference_only",
                    ),
                ),
            )
        publish(stage, runs, ids)
    return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(*import_release(parser.parse_args().archive), sep="\n")
