"""Apply reviewed CSV after file, duration and provenance checks."""

import csv
import json
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import imageio_ffmpeg as ffmpeg
from PIL import Image
from sqlalchemy.dialects.postgresql import insert

from .config import ID_PATTERN, MEDIA, engine, safe_file
from .schema_v1 import videos


def inspect(row: dict) -> dict:
    if row.pop("approved") != "yes" or not all(row.values()):
        raise ValueError("Vérification des droits obligatoire pour chaque clip")
    if not ID_PATTERN.fullmatch(row["id"]):
        raise ValueError("Identifiant de clip invalide")
    for key in ("storage_key", "thumbnail_key"):
        value = row[key]
        if "/" in value or "\\" in value or ":" in value:
            raise ValueError("Utiliser un simple nom de fichier")
    path = safe_file(MEDIA, row["storage_key"])
    thumb = safe_file(MEDIA, row["thumbnail_key"])
    if path.suffix not in (".webm", ".mp4") or path.stat().st_size > 50_000_000:
        raise ValueError("Format vidéo invalide ou taille supérieure à 50 Mo")
    if thumb.suffix not in (".jpg", ".png") or thumb.stat().st_size > 2_000_000:
        raise ValueError("Vignette invalide")
    with Image.open(thumb) as image:
        image.verify()
    if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("SHA-256 du média incorrect")
    row["duration_ms"] = int(row["duration_ms"])
    count, seconds = ffmpeg.count_frames_and_secs(str(path))
    if count <= 0 or abs(row["duration_ms"] - 1000 * seconds) > 100:
        raise ValueError("Durée incohérente")
    row["category_paths"] = json.loads(row["category_paths"])
    if not row["category_paths"] or not all(
        isinstance(p, list) and p and all(isinstance(c, str) and c.strip() for c in p)
        for p in row["category_paths"]
    ):
        raise ValueError("Chemins thématiques invalides")
    row["rights_verified_at"] = datetime.fromisoformat(row["rights_verified_at"])
    for key in ("source_url", "license_url"):
        if not (row[key].startswith("https://") or row[key] == "local:scripts/media.py"):
            raise ValueError("URL de provenance invalide")
    return {**row, "status": "approved"}


def seed(catalog: Path) -> None:
    with catalog.open(encoding="utf-8-sig", newline="") as file:
        rows = [inspect(row) for row in csv.DictReader(file)]
    with engine.begin() as db:
        for row in rows:
            stmt = insert(videos).values(**row).on_conflict_do_nothing(index_elements=["id"])
            db.execute(stmt)
            if (
                db.scalar(
                    videos.select().where(videos.c.id == row["id"]).with_only_columns(videos.c.sha256)
                )
                != row["sha256"]
            ):
                raise ValueError("Média modifié, créer un autre identifiant")
    print(len(rows), "clips vérifiés")


if __name__ == "__main__":
    seed(Path(sys.argv[1]) if len(sys.argv) > 1 else MEDIA / "catalog.csv")
