# Runtime embedded in the standalone ablation notebook. Only Big train/val and new run IDs.

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

MODELS = ("E8", "E3", "E6")
SEEDS = (42, 73, 101)
ALL = tuple((model, seed) for model in MODELS for seed in SEEDS)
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


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def select_jobs(models: str, seeds: str, limit: int) -> list:
    names = [x.strip().upper() for x in models.split(",")]
    numbers = [int(x) for x in seeds.split(",")]
    pairs = [(model, seed) for model in names for seed in numbers]
    if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= set(ALL):
        raise ValueError("Choisir E8, E3, E6 et les graines 42, 73, 101 sans doublon.")
    if type(limit) is not int or not 0 <= limit <= 9:
        raise ValueError("LIMITE doit être un entier de 0 à 9.")
    return pairs


def run_id(model: str, seed: int) -> str:
    if (model, seed) not in ALL:
        raise ValueError("Expérience hors de la campagne d’ablations.")
    return f"colab-full-{model}-{seed}"


def check_engine(work: Path, ref: dict) -> None:
    import yaml

    base = work / "ai_engine/rec_lab"
    current = {p.relative_to(base).as_posix(): sha(p) for p in base.rglob("*.py")}
    config = {}
    for key in ("data", "baseline", "full"):
        config.update(yaml.safe_load((work / f"configs/{key}.yaml").read_text(encoding="utf8")))
    if (
        current != ref["sources"]
        or fingerprint(current) != ref["code_hash"]
        or config != ref["config"]
        or fingerprint(config) != ref["config_hash"]
    ):
        raise ValueError("Le moteur ou la configuration diffère de la campagne de référence.")


def prepare_big(archive: Path, work: Path, ref: dict) -> dict:
    """Allow only the 68 audited files. Restore two historical metadata encodings in a private copy."""
    if not archive.is_file():
        raise FileNotFoundError(
            f"Archive absente. Dépose RecLab-Big.zip ici ou corrige BIG_ZIP : {archive}"
        )
    base = "data/processed/real/"
    hashes = ref["inputs"]
    expected = {base + k for k in hashes}
    if len(expected) != 68 or set(hashes) != {
        "feature_manifest.json",
        "split_manifest.json",
        "items.parquet",
        "text.npy",
        *(f"transitions/{s}/{i}.parquet" for s in ("train", "val") for i in range(32)),
    }:
        raise ValueError("Inventaire Big incorrect.")
    root = work / base
    root.mkdir(parents=True, exist_ok=False)
    original = {}
    # Use one local copy to avoid repeated random reads on the mounted Drive.
    with tempfile.TemporaryDirectory(dir=work) as temp:
        local = Path(temp) / "data.zip"
        shutil.copyfile(archive, local)
        with zipfile.ZipFile(local) as z:
            if sorted(z.namelist()) != sorted(expected):
                raise ValueError(
                    "ZIP inattendu. Utiliser RecLab-Big.zip avec ses 68 fichiers, sans dossier ajouté."
                )
            for key, wanted in hashes.items():
                path = root / key
                path.parent.mkdir(parents=True, exist_ok=True)
                name = base + key
                if z.getinfo(name).file_size > 128 * 1024**2:
                    raise ValueError(f"Fichier trop volumineux : {key}")
                with z.open(name) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                value = sha(path)
                if key in ref["alternate"]:
                    original[key] = value
                    if value != wanted and value == ref["alternate"][key]:
                        meta = read_json(path)
                        if key == "feature_manifest.json":
                            meta["text"].pop("titles")
                        else:
                            meta["data_hash"] = ref["data_hash"]
                        path.write_bytes(
                            json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False).encode()
                        )
                        value = sha(path)
                if value != wanted:
                    raise ValueError(f"Empreinte incorrecte pour {key}. Aucun entraînement lancé.")
    import duckdb

    split = read_json(root / "split_manifest.json")
    with duckdb.connect(config={"threads": 1, "memory_limit": "512MB"}) as db:
        for group in ("train", "val"):
            files = sorted((root / "transitions" / group).glob("*.parquet"))
            n, users = db.execute(
                "select count(*),count(distinct user_id) from read_parquet(?)", [list(map(str, files))]
            ).fetchone()
            if (n, users) != (ref[group + "_n"], ref[group + "_users"]) or split["split"][group][
                "n"
            ] != n:
                raise ValueError("Effectifs incohérents pour " + group)
            print(group, f"{n:,} interactions · {users:,} profils · {len(files)} partitions")
    if any(original[k] != hashes[k] for k in original):
        print(
            "Deux formats de métadonnées reconnus. Copie locale alignée sur les manifestes Colab vérifiés."
        )
    return original


def signature(ref: dict, model: str, seed: int) -> dict:
    return dict(
        run_id=run_id(model, seed),
        version=1,
        mode="real",
        model=model,
        seed=seed,
        **{
            k: ref[k]
            for k in ("code_hash", "config_hash", "data_hash", "split_hash", "feature_hash", "partitions")
        },
    )


def run_files(model: str) -> tuple:
    return FILES + (("ahsa.pt",) if model in ("E6", "E8") else ())


def inspect_run(storage: Path, ref: dict, model: str, seed: int, *, for_resume: bool = True) -> str:
    """Refuse to reuse an incompatible checkpoint, even when a manifest is already present."""
    import torch
    import yaml

    expected = signature(ref, model, seed)
    directory = storage / "runs" / expected["run_id"]
    if not directory.exists() or (directory.is_dir() and not any(directory.iterdir())):
        return "nouveau"
    ck = directory / "checkpoint_last.pt"
    cfg = directory / "config.yaml"
    if not ck.is_file() or not cfg.is_file():
        raise ValueError(
            f"Dossier incomplet sans reprise sûre. Conserve-le séparément avant de relancer : {directory}"
        )
    if yaml.safe_load(cfg.read_text(encoding="utf8")) != ref["config"]:
        raise ValueError(f"Configuration incohérente dans {directory}")
    state = torch.load(ck, map_location="cpu", weights_only=True)
    sig = state["signature"]
    if (
        any(sig.get(k) != v for k, v in expected.items())
        or sig["runtime"]["device"] != "cuda"
        or not {"optimizer", "scheduler", "target", "net", "rng", "cuda_rng", "partial"} <= state.keys()
    ):
        raise ValueError(f"Checkpoint incompatible dans {directory}")
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        if for_resume and sig["runtime"] != dict(
            device="cuda", torch=str(torch.__version__), cuda=torch.version.cuda
        ):
            raise ValueError(
                f"Pour reprendre {directory.name}, réutilise cet environnement : {sig['runtime']}"
            )
        return "reprise"
    m = read_json(manifest)
    for name in run_files(model):
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Sortie absente ou vide : {path}")
    progress = read_json(directory / "progress.json")
    summary = read_json(directory / "summary.json")
    if (
        any(m.get(k) != v for k, v in sig.items())
        or any(
            summary[k] != m[k]
            for k in ("seconds", "best_loss", "train_n", "val_n", "train_users", "val_users")
        )
        or (progress["run_id"], progress["stage"], progress["split"], progress["epoch"], progress["seen"])
        != (expected["run_id"], "cql", "val", ref["config"]["epochs"], ref["val_n"])
        or any(
            m.get(k) != ref[k]
            for k in ("train_n", "val_n", "train_users", "val_users", "config", "sources")
        )
        or m["device"] != "cuda"
        or not m["peak_cuda_bytes"]
        or m["epochs"] != ref["config"]["epochs"]
        or not math.isfinite(m["best_loss"])
        or m["best_sha256"] != sha(directory / "checkpoint_best.pt")
    ):
        raise ValueError(f"Résultats incompatibles dans {directory}")
    stages = ["pretrain", "judge"] + (["ahsa"] if model != "E3" else []) + ["cql"]
    logs = [json.loads(x) for x in (directory / "logs.jsonl").read_text(encoding="utf8").splitlines()]
    expected_log = [
        (s, i, g) for s in stages for i in range(1, m["epochs"] + 1) for g in ("train", "val")
    ]
    if (
        [(x["stage"], x["epoch"], x["split"]) for x in logs] != expected_log
        or any(not math.isfinite(x["value"]) for x in logs)
        or state["step"] != len(logs)
        or state["partial"]
        or state["phase"] != len(stages) - 1
        or state["epoch"] != m["epochs"] - 1
    ):
        raise ValueError(f"Historique d’entraînement incomplet dans {directory}")
    weights = torch.load(directory / "checkpoint_best.pt", map_location="cpu", weights_only=True)
    if weights.keys() != state["net"].keys() or any(
        x.shape != state["net"][k].shape or not torch.isfinite(x).all() for k, x in weights.items()
    ):
        raise ValueError(f"Poids incohérents dans {directory}")
    return "terminé"


def launch(work: Path, storage: Path, ref: dict, jobs: list, limit: int) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Sélectionne un GPU dans Colab. Aucun calcul réel sur CPU.")
    check_engine(work, ref)
    env = dict(
        os.environ,
        DATA_ROOT=str(work / "data"),
        ARTIFACT_ROOT=str(storage),
        RECLAB_DEVICE="cuda",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONPATH="",
    )
    command = (
        "import sys; from ai_engine.rec_lab.training.engine import train; "
        "train(True,sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]=='reprise','full')"
    )
    count = 0
    for model, seed in jobs:
        rid = run_id(model, seed)
        status = inspect_run(storage, ref, model, seed)
        if status == "terminé":
            print(rid, "déjà vérifié, ignoré")
            continue
        if limit and count >= limit:
            break
        print(f"\n{rid} · {status}", flush=True)
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", command, model, str(seed), rid, status],
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
        )
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            if proc.wait():
                raise RuntimeError(f"Arrêt de {rid}. Vérifie le dernier message avant de reprendre.")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            proc.stdout.close()
        if inspect_run(storage, ref, model, seed) != "terminé":
            raise ValueError(f"Sortie incomplète pour {rid}")
        count += 1
        m = read_json(storage / "runs" / rid / "manifest.json")
        print(
            f"{rid} vérifié · {m['hardware']} · {m['seconds'] / 60:.1f} min · {m['peak_cuda_bytes'] / 2**20:.1f} Mio CUDA"
        )
    print(count, "expérience(s) terminée(s) pendant cet appel.")


def export_runs(storage: Path, ref: dict) -> Path | None:
    """One archive per distinct set of completed and verified runs, never include old baselines."""
    sources = {}
    completed = []
    for model, seed in ALL:
        rid = run_id(model, seed)
        directory = storage / "runs" / rid
        if not (directory / "manifest.json").is_file():
            continue
        if inspect_run(storage, ref, model, seed) != "terminé":
            raise ValueError(rid)
        completed.append(rid)
        for name in run_files(model):
            sources[f"runs/{rid}/{name}"] = directory / name
    if not completed:
        print("Aucune expérience terminée à exporter.")
        return None
    index = dict(
        version=1,
        campaign="ablations-v1",
        complete=len(completed) == len(ALL),
        runs=completed,
        code_hash=ref["code_hash"],
        config_hash=ref["config_hash"],
        checksums={k: sha(path) for k, path in sources.items()},
    )
    exports = storage / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    name = f"RecLab-Ablations-{len(completed):02d}-sur-09-{fingerprint(index)[:12]}.zip"
    target = exports / name

    def verify(path):
        with zipfile.ZipFile(path) as z:
            if (
                sorted(z.namelist()) != sorted([*sources, "index.json"])
                or json.loads(z.read("index.json")) != index
                or any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in index["checksums"].items())
            ):
                raise ValueError(f"Archive incohérente : {path}")

    if not target.exists():
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / name
            with zipfile.ZipFile(staged, "x", compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr("index.json", json.dumps(index, indent=2))
                for key, path in sources.items():
                    z.write(path, key)
            verify(staged)
            with (
                staged.open("rb") as src,
                tempfile.NamedTemporaryFile(dir=exports, suffix=".partial", delete=False) as dst,
            ):
                pending = Path(dst.name)
                shutil.copyfileobj(src, dst)
            verify(pending)
            if target.exists():
                raise FileExistsError(target)
            pending.rename(target)
    verify(target)
    print(f"{len(completed)}/9 expériences vérifiées", *completed, sep="\n")
    print("Archive", target)
    print("SHA-256", sha(target))
    return target
