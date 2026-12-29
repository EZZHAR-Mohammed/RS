"""Static replay contract. Preparing the panel never queries feedback columns."""

from functools import lru_cache
from pathlib import Path

import duckdb

from ..common import config, fingerprint, folder, read, root
from ..data.acquire import digest

DOC = Path("docs/evaluation_protocol.md")


def eligible(data: Path, horizon: int, cap: int) -> dict[int, tuple[int, ...]]:
    """Return actual video IDs, before the internal +1 padding shift."""
    if not 1 <= horizon <= cap:
        raise ValueError("Horizon supérieur au catalogue")
    m = read(data / "split_manifest.json")
    small = data / "interactions/small_eval/part.parquet"
    items = data / "items.parquet"
    if (
        digest(small) != m["split"]["small_eval"]["sha256"]
        or digest(items) != read(data / "feature_manifest.json")["items"]
    ):
        raise ValueError("Source du masque incompatible")
    with duckdb.connect(config={"threads": 1, "memory_limit": "96MB"}) as db:
        rows = db.execute(
            """
          select s.user_id, s.video_id
          from (select user_id, video_id from read_parquet(?) where ts > ?) s
          join (select video_id from read_parquet(?) where popularity > 0) i using(video_id)
          order by s.user_id, hash(s.user_id,s.video_id,2026), s.video_id
        """,
            [str(small), m["val_end"], str(items)],
        ).fetchall()
    groups = {}
    for uid, vid in rows:
        groups.setdefault(uid, []).append(vid)
    if any(len(set(ids)) != len(ids) for ids in groups.values()):
        raise ValueError("Paire ambiguë dans Small")
    return {uid: tuple(sorted(ids[:cap])) for uid, ids in groups.items() if len(ids) >= horizon}


def replay_rules() -> dict:
    rules = config("replay")
    cfg = config("evaluation")
    if (
        any(cfg[k] != rules[k] for k in ("horizon", "catalogue", "seeds"))
        or rules["models"] != ["E2", "E7"]
        or rules["mask"] != "train_items_after_big_validation"
        or cfg["seeds"] != [42, 73, 101]
        or (cfg["horizon"], cfg["catalogue"], cfg["gap_seconds"], cfg["bootstrap"]) != (20, 128, 2, 1000)
    ):
        raise ValueError("Paramètres du replay incompatibles")
    return rules


def review_plan() -> dict:
    """Check only Big, local metadata and the six selected weights. No Small access or writes."""
    rules = replay_rules()
    data = root(True)
    split = read(data / "split_manifest.json")
    report = folder(rules["validation"], "exports") / "manifest.json"
    if digest(report) != rules["validation_sha256"] or split["val_end"] != rules["after_ts"]:
        raise ValueError("Export Big ou fin de validation différents du plan de replay")
    manifest = read(report)
    p = manifest["protocol"]
    runs = {
        f"colab-full-{model}-{seed}": (model, seed)
        for seed in rules["seeds"]
        for model in rules["models"]
    }
    if (
        (manifest["mode"], manifest["split"], manifest["reference"]) != ("real", "val", "E2")
        or p["seeds"] != rules["seeds"]
        or p["models"] != ["E2", "E7", "Greedy", "Popularity"]
        or set(manifest["checkpoints"]) != set(runs)
        or fingerprint(p) != manifest["protocol_hash"]
        or p["evaluator"] != digest(Path(__file__).with_name("validation.py"))
        or p["metrics"] != digest(Path(__file__).with_name("metrics.py"))
        or p["split_hash"] != digest(data / "split_manifest.json")
        or p["feature_hash"] != digest(data / "feature_manifest.json")
        or any(p[k + "_n"] != split["split"][k]["n"] for k in ("train", "val"))
    ):
        raise ValueError("Validation Big incompatible avec les politiques de replay")
    for rid, pair in runs.items():
        directory = folder(rid)
        meta = read(directory / "manifest.json")
        if (
            (meta["model"], meta["seed"]) != pair
            or (meta["mode"], meta["run_id"]) != ("real", rid)
            or meta["criterion"] != "min val loss per stage"
            or not meta["config"].get("stream")
            or meta["config_hash"] != fingerprint(meta["config"])
            or meta["config_hash"] != p["config_hashes"][meta["model"]]
            or any(
                meta[k] != p[k] for k in ("code_hash", "split_hash", "feature_hash", "train_n", "val_n")
            )
            or meta["best_sha256"] != manifest["checkpoints"][rid]
            or digest(directory / "checkpoint_best.pt") != meta["best_sha256"]
        ):
            raise ValueError(f"Poids ou manifeste hors plan de replay pour {rid}")
    return dict(
        validation=rules["validation"],
        validation_sha256=rules["validation_sha256"],
        checkpoints=manifest["checkpoints"],
        protocol_document_sha256=digest(DOC),
        frozen_file_present=(data / "frozen.json").is_file(),
        expected_profiles=rules["expected_profiles"],
        expected_pairs=rules["expected_pairs"],
        small_checked=False,
    )


def panel_summary(data: Path) -> tuple[dict, dict]:
    rules = replay_rules()
    if read(data / "split_manifest.json")["val_end"] != rules["after_ts"]:
        raise ValueError("Fin de validation incompatible avec le masque")
    mask = eligible(data, rules["horizon"], rules["catalogue"])
    sizes = list(map(len, mask.values()))
    observed = dict(
        profiles=len(mask),
        pairs=sum(sizes),
        minimum=min(sizes, default=0),
        maximum=max(sizes, default=0),
        mask_sha256=fingerprint(mask),
    )
    if any(v != rules["expected_" + k] for k, v in observed.items()):
        raise ValueError("Effectifs ou empreinte du masque incompatibles avec le protocole")
    return mask, dict(**observed, rules=rules)


def contract(data: Path, summary: dict) -> dict:
    here = Path(__file__).resolve().parent
    sources = [
        here / name
        for name in ("protocol.py", "compare.py", "metrics.py", "validation.py", "replay_summary.py")
    ]
    sources += [here.parent / "bridge.py", here.parent / "simulator" / "environment.py"]
    sources += [
        here.parent / name
        for name in (
            "data/batches.py",
            "training/engine.py",
            "models/encoder.py",
            "models/saturation.py",
            "models/cql.py",
        )
    ]
    return dict(
        version=1,
        split_hash=digest(data / "split_manifest.json"),
        feature_hash=digest(data / "feature_manifest.json"),
        protocol_hash=digest(DOC),
        evaluation=config("evaluation"),
        support=summary,
        code={p.name: digest(p) for p in sources},
    )


def freeze(runs: list[str], validation: str) -> None:
    """Explicit CLI only. Require a paired full-validation export, never a pilot."""
    from ..bridge import engine
    from .validation import plan, validation_split

    data = root(True)
    target = data / "frozen.json"
    if target.exists():
        raise FileExistsError("Protocole déjà gelé")
    plan_inputs = review_plan()
    if validation != plan_inputs["validation"] or sorted(runs) != sorted(plan_inputs["checkpoints"]):
        raise ValueError("Seuls les six checkpoints de la validation Big prévue sont admissibles")
    _, summary = panel_summary(data)
    cfg = summary["rules"]
    meta = [engine(True, r)[1] for r in runs]
    groups = plan(meta)
    required = {(s, k) for s in cfg["seeds"] for k in cfg["models"]}
    split = read(data / "split_manifest.json")["split"]
    if (
        {(m["seed"], m["model"]) for m in meta} != required
        or len(groups) != len(cfg["seeds"])
        or not all(
            m["config"].get("stream")
            and m["train_n"] == split["train"]["n"]
            and m["val_n"] == split["val"]["n"]
            for m in meta
        )
    ):
        raise ValueError("Campagne complète E2 et E7 sur les trois graines requise")
    validation_split(True, meta)
    weights = {m["run_id"]: m["best_sha256"] for m in meta}
    report = folder(validation, "exports")
    v = read(report / "manifest.json")
    if (
        v.get("mode") != "real"
        or v.get("split") != "val"
        or v.get("checkpoints") != weights
        or v["protocol"]["val_n"] != split["val"]["n"]
        or v["protocol_hash"] != fingerprint(v["protocol"])
        or v["protocol"]["evaluator"] != digest(Path(__file__).with_name("validation.py"))
        or not all(
            v["checksums"][name] == digest(report / name)
            for name in (
                "validation.json",
                "aggregate.json",
                "traces.jsonl",
                "users.json",
                "results.json",
                "results.csv",
            )
        )
    ):
        raise ValueError("Rapport complet de validation incompatible")
    lock = contract(data, summary)
    lock.update(
        checkpoints=weights,
        validation=validation,
        validation_hash=digest(report / "manifest.json"),
        paired={str(seed): {k: g[k] for k in cfg["models"]} for seed, g in groups.items()},
    )
    import json

    with target.open("x", encoding="utf8") as out:
        json.dump(lock, out, indent=2, sort_keys=True)
    print(target, digest(target))


@lru_cache(maxsize=1)
def _checked(data: Path, signature: tuple) -> tuple[dict, dict]:
    lock = read(data / "frozen.json")
    mask, summary = panel_summary(data)
    if any(lock.get(k) != v for k, v in contract(data, summary).items()):
        raise ValueError("Gel du replay incompatible")
    if digest(folder(lock["validation"], "exports") / "manifest.json") != lock["validation_hash"]:
        raise ValueError("Rapport modifié depuis le gel")
    return lock, mask


@lru_cache(maxsize=1)
def _validation_manifest(lock: Path, mtime_ns: int) -> Path:
    return folder(read(lock)["validation"], "exports") / "manifest.json"


def checked() -> tuple[dict, dict]:
    data = root(True)
    lock = data / "frozen.json"
    if not lock.is_file():
        raise ValueError("Replay final fermé")
    paths = [
        lock,
        _validation_manifest(lock, lock.stat().st_mtime_ns),
        DOC,
        Path("configs/replay.yaml"),
        Path("configs/evaluation.yaml"),
        data / "split_manifest.json",
        data / "feature_manifest.json",
        data / "items.parquet",
        data / "interactions/small_eval/part.parquet",
    ]
    return _checked(data, tuple(p.stat().st_mtime_ns for p in paths))
