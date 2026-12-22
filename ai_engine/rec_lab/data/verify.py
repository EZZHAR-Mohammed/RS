"""Read-only checks for prepared data. No test labels or Small lookup is needed."""

from pathlib import Path
from zipfile import ZipFile

import duckdb

from ..common import config, fingerprint, read, root
from .acquire import FILES, RAW, digest


def check_hash(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"SHA-256 incohérent pour {path.name}")


def verify(real: bool) -> dict:
    out = root(real)
    manifest = read(out / "split_manifest.json")
    audit = read(out / "audit.json")
    features = read(out / "feature_manifest.json")
    if real:
        source = read(RAW / "manifest.json")
        for name, (size, md5) in FILES.items():
            if (RAW / name).stat().st_size != size or digest(RAW / name, "md5") != md5:
                raise ValueError(f"Somme Zenodo différente pour {name}")
        for name, meta in source["inventory"].items():
            if Path(name).name != name:
                raise ValueError("Fichier brut hors inventaire")
            check_hash(RAW / name, meta["sha256"])
    else:
        source = {p.name: digest(p) for p in (RAW.parent / "fixture").glob("*.csv")}
    if (
        manifest["mode"] != out.name
        or manifest["config"] != config("data")
        or manifest["data_hash"] != audit["data_hash"]
        or fingerprint(source) != audit["data_hash"]
    ):
        raise ValueError("Données, audit et configuration incompatibles")
    check_hash(out / "items.parquet", features["items"])
    check_hash(out / "taxonomy.parquet", features["taxonomy"])
    check_hash(out / "text.npy", features["text"]["sha256"])
    splits = manifest["split"]
    if not (
        splits["train"]["last_ts"] == manifest["train_end"] < splits["val"]["first_ts"]
        and splits["val"]["last_ts"] == manifest["val_end"] < splits["test"]["first_ts"]
    ):
        raise ValueError("Recouvrement chronologique")
    report = dict(mode=out.name, split_sha256=digest(out / "split_manifest.json"), partitions={})
    if real:
        with ZipFile(RAW / "KuaiRec.zip") as archive:
            license_title = archive.read("KuaiRec 2.0/LICENSE").decode("utf8").splitlines()[0]
        report["license_notices"] = {"metadata": source["license"], "archive": license_title}
    with duckdb.connect(config={"threads": 1, "memory_limit": "192MB"}) as db:
        for split in ("train", "val"):
            expected = splits[split]
            path = out / "interactions" / split / "part.parquet"
            check_hash(path, expected["sha256"])
            files = sorted((out / "transitions" / split).glob("*.parquet"))
            n, bad = 0, 0
            for file in files:
                count, errors = db.execute(
                    """
                    WITH events AS (
                        SELECT *, lag(ts) over w previous_ts, lead(ts) over w next_ts,
                               row_number() over w - 1 actual_idx
                        FROM read_parquet(?) WINDOW w AS (PARTITION BY user_id ORDER BY idx)
                    )
                    SELECT count(*), count(*) FILTER (WHERE
                        idx != actual_idx OR ts IS NULL OR NOT isfinite(ts) OR ts <= previous_ts
                        OR ts NOT BETWEEN ? AND ? OR history_start NOT BETWEEN session_start AND idx
                        OR idx - history_start > ? OR step != (idx-session_start) % ?
                        OR terminal IS DISTINCT FROM (step = ? OR next_ts IS NULL OR next_ts-ts > ?)
                        OR normalized IS NULL OR normalized NOT BETWEEN 0 AND 1
                    ) FROM events
                """,
                    [
                        str(file),
                        expected["first_ts"],
                        expected["last_ts"],
                        manifest["config"]["long"],
                        manifest["config"]["horizon"],
                        manifest["config"]["horizon"] - 1,
                        manifest["config"]["gap"],
                    ],
                ).fetchone()
                n += count
                bad += errors
            if n != expected["n"] or bad:
                raise ValueError(f"Transitions {split} incohérentes, {n} lignes dont {bad} invalides")
            info = dict(transitions=n, errors=bad)
            if real:
                limit = config("ahsa_cql")[split + "_limit"]
                cache = out / "pilots" / f"{split}_{limit}_{report['split_sha256'][:12]}.parquet"
                if cache.exists():
                    check_pilot(db, files, cache, split, limit)
                    info.update(pilot_sha256=digest(cache), pilot_n=limit)
            report["partitions"][split] = info
    return report


def check_pilot(db, files: list[Path], cache: Path, split: str, limit: int) -> None:
    """Include the order since transition offsets and reproducible panels depend on it."""
    columns = "user_id,video_id,idx,ts,normalized,step,history_start,terminal,watch_ratio"
    query = f"""SELECT {columns} FROM read_parquet(?) WHERE idx < ?
                ORDER BY hash(user_id,2026), user_id, idx LIMIT ?"""
    expected = db.execute(
        query, [list(map(str, files)), 100 if split == "train" else 20, limit]
    ).fetchall()
    actual = db.execute(
        f"SELECT {columns} FROM read_parquet(?) LIMIT ?", [str(cache), limit + 1]
    ).fetchall()
    if expected != actual or len(actual) != limit:
        raise ValueError(f"Le cache du pilote {split} diverge des transitions")
