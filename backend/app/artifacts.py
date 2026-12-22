"""Research manifests and artifact-backed exports, isolated by dataset."""

import csv
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ai_engine.rec_lab.baselines.report import verified

from .config import ART, DATA, ID_PATTERN, MODE, safe_file

router = APIRouter()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(64)
def _checksum(path: Path, mtime_ns: int, size: int) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checksum(path: Path) -> str:
    st = path.stat()
    return _checksum(path, st.st_mtime_ns, st.st_size)


def manifest(run_id: str) -> dict:
    if not ID_PATTERN.fullmatch(run_id):
        raise ValueError("Référence de run invalide")
    info = read(safe_file(ART, "runs", run_id, "manifest.json"))
    split = read(DATA / "split_manifest.json")
    weights = safe_file(ART, "runs", run_id, "checkpoint_best.pt")
    if (
        info["mode"] != MODE
        or info["version"] != 1
        or info["run_id"] != run_id
        or info["data_hash"] != split["data_hash"]
        or info["best_sha256"] != checksum(weights)
        or info["feature_hash"] != checksum(DATA / "feature_manifest.json")
        or info["split_hash"] != checksum(DATA / "split_manifest.json")
        or info["config_hash"]
        != hashlib.sha256(json.dumps(info["config"], sort_keys=True).encode()).hexdigest()
    ):
        raise ValueError("Checkpoint incompatible")
    return info


def list_models() -> list[dict]:
    ready = (DATA / "items.parquet").is_file() and (DATA / "split_manifest.json").is_file()
    out = [
        {
            "id": "popularity",
            "model": "Popularity",
            "mode": MODE,
            "status": "ready" if ready else "unavailable",
            "parameters": None,
            "seed": None,
            "seconds": None,
            "ready": ready,
        }
    ]
    for entry in sorted((ART / "runs").glob("*/manifest.json")):
        try:
            info = manifest(entry.parent.name)
            summary = {
                k: info.get(k) for k in ("model", "mode", "parameters", "seed", "seconds", "version")
            }
            out.append({**summary, "id": info["run_id"], "status": "trained", "ready": True})
        except (KeyError, TypeError, ValueError, OSError):
            continue
    if len(out) > 1:
        base = next((m for m in out[1:] if m["model"] == "E2"), out[1])
        out.append({**base, "id": "greedy:" + base["id"], "model": "Greedy"})
    return out


@router.get("/models")
def models():
    return list_models()


@router.get("/models/{run_id}/architecture")
def architecture(run_id: str):
    if run_id == "popularity":
        return {
            "model": "Popularity",
            "mode": MODE,
            "architecture": {"train_count": 0},
            "parameters": 0,
            "config": {},
            "version": 1,
            "code_hash": None,
        }
    try:
        m = manifest(run_id.removeprefix("greedy:"))
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(503, "Checkpoint non disponible ou incompatible") from exc
    keys = (
        "model",
        "mode",
        "parameters",
        "architecture",
        "config",
        "version",
        "code_hash",
        "feature_hash",
        "split_hash",
    )
    forward = None
    try:
        trace = read(safe_file(ART, "forwards", m["run_id"], "summary.json"))
        if (
            trace["run_id"] == m["run_id"]
            and trace["checkpoint"] == m["best_sha256"]
            and trace["mode"] == MODE
            and trace["split_hash"] == m["split_hash"]
            and trace["split"] == "val"
        ):
            forward = {
                k: trace[k]
                for k in ("shapes", "p50_ms", "p95_ms", "first_ms", "repeats", "checkpoint_bytes")
            }
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {**{k: m.get(k) for k in keys}, "forward": forward}


@router.get("/evaluation/readiness")
def readiness():
    """Only return aggregate judge errors attached to matching local validation artifacts."""
    output = []
    for path in sorted((ART / "diagnostics").glob("*/readiness.json")):
        try:
            report = read(safe_file(ART, "diagnostics", path.parent.name, "readiness.json"))
            if (
                report["mode"] != MODE
                or report["split"] != "val"
                or report["split_hash"] != checksum(DATA / "split_manifest.json")
                or not report["judges"]
                or any(manifest(j["run_id"])["best_sha256"] != j["checkpoint"] for j in report["judges"])
            ):
                continue
            output.append(
                dict(
                    id=path.parent.name,
                    coverage=report["coverage"],
                    judges=[
                        {k: j[k] for k in ("run_id", "seed", "train_n", "val_n", "by_event", "macro_mae")}
                        for j in report["judges"]
                    ],
                )
            )
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return output


def evaluation_rows(export_id: str) -> list[dict]:
    if not ID_PATTERN.fullmatch(export_id):
        return []
    try:
        meta = read(safe_file(ART, "exports", export_id, "manifest.json"))
        if meta["mode"] != MODE:
            return []
        simulator = meta["simulator"]
        split = {"static_replay": "small_eval", "next_item": "val"}[simulator]
        files = meta["checksums"]
        if simulator == "next_item":
            protocol = meta["protocol"]
            if (
                not {"results.json", "aggregate.json", "traces.jsonl"} <= files.keys()
                or protocol["mode"] != MODE
                or protocol["split"] != split
                or protocol["simulator"] != simulator
                or not {"train_n", "val_n", "candidates", "seeds", "bootstrap"} <= protocol.keys()
                or not {"users", "reference"} <= meta.keys()
                or hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
                != meta["protocol_hash"]
            ):
                return []
        for name, expected in files.items():
            if name not in {
                "results.json",
                "results.csv",
                "aggregate.json",
                "traces.jsonl",
                "users.json",
                "validation.json",
            }:
                return []
            if checksum(safe_file(ART, "exports", export_id, name)) != expected:
                return []
        rows = read(safe_file(ART, "exports", export_id, "results.json"))
        if (
            not rows
            or not isinstance(rows, list)
            or any(
                r["mode"] != MODE
                or r["protocol_hash"] != meta["protocol_hash"]
                or r.get("split", split) != split
                or r.get("simulator", simulator) != simulator
                for r in rows
            )
        ):
            return []
        ids = {row["run_id"].removeprefix("greedy:") for row in rows}
        ids.discard("popularity")
        if not ids:
            return []
        checkpoints = {run_id: manifest(run_id) for run_id in ids}
        if (simulator == "next_item" or "checkpoints" in meta) and meta["checkpoints"] != {
            rid: m["best_sha256"] for rid, m in checkpoints.items()
        }:
            return []
        if any(
            r["seed"] != checkpoints[r["run_id"].removeprefix("greedy:")]["seed"]
            for r in rows
            if r["run_id"] != "popularity"
        ):
            return []
        keys = (
            "model",
            "run_id",
            "seed",
            "mode",
            "metric",
            "value",
            "n",
            "lower_ci",
            "upper_ci",
            "protocol_hash",
        )
        return [
            {
                **{k: r.get(k) for k in keys},
                "export_id": export_id,
                "dataset": MODE,
                "split": split,
                "simulator": simulator,
            }
            for r in rows
        ]
    except (AttributeError, KeyError, ValueError, OSError, TypeError):
        return []


@router.get("/evaluation/compare")
def compare():
    return [
        row
        for file in sorted((ART / "exports").glob("*/results.json"))
        for row in evaluation_rows(file.parent.name)
    ]


@router.get("/evaluation/aggregates")
def aggregates():
    """User-paired Big validation summaries, kept separate from replay results."""
    summaries = []
    for file in sorted((ART / "exports").glob("*/aggregate.json")):
        eid = file.parent.name
        rows = evaluation_rows(eid)
        if not rows or rows[0]["simulator"] != "next_item":
            continue
        meta = read(safe_file(ART, "exports", eid, "manifest.json"))
        protocol = meta["protocol"]
        summaries.append(
            {
                "export_id": eid,
                "mode": MODE,
                "protocol_hash": meta["protocol_hash"],
                "split": "val",
                "reference": meta["reference"],
                "users": meta["users"],
                **{k: protocol[k] for k in ("train_n", "val_n", "candidates", "seeds", "bootstrap")},
                "metrics": read(safe_file(ART, "exports", eid, "aggregate.json")),
            }
        )
        if eid == "pilot-main" and MODE == "real":
            try:
                sequential, _ = verified(ART, meta)
                summaries.append(sequential)
            except (OSError, ValueError, TypeError, KeyError):
                # A missing or incompatible optional control never invalidates the main export.
                continue
    return summaries


@router.get("/evaluation/export")
def export(format: Literal["json", "csv"] = "csv"):
    rows = compare()
    if not rows:
        raise HTTPException(404, "Aucun résultat exportable pour ce jeu de données")
    if format == "json":
        return rows
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="reclab.csv"'},
    )
