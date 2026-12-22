"""Rebuild the reviewed offline live catalogue from pinned Commons sources."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg as ffmpeg

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from ai_engine.rec_lab.common import ART, fingerprint, read, save  # noqa: E402
from ai_engine.rec_lab.data.acquire import digest  # noqa: E402
from ai_engine.rec_lab.data.encoder import encode  # noqa: E402

CACHE = Path(".local/sources/full")
MEDIA = Path(os.getenv("MEDIA_ROOT", "media"))
CONFIG = Path("configs/films.json")
LIVE = ART / "live"


def source(row: dict, download: bool) -> Path:
    path = CACHE / f"{int(row['cache_id'])}.webm"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} absent. Acquérir le catalogue avec --download.")
        if not row["download_url"].startswith("https://upload.wikimedia.org/"):
            raise ValueError("Hôte non approuvé")
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsS",
                "--retry",
                "2",
                "--max-time",
                "120",
                "--max-filesize",
                str(row["bytes"]),
                "-A",
                "RecLabEducational/1.0 (academic project)",
                "-o",
                str(tmp),
                row["download_url"],
            ],
            check=True,
        )
        if digest(tmp) != row["sha256"]:
            raise ValueError("Source modifiée. Réexaminer la fiche Commons et ses droits.")
        tmp.rename(path)
        time.sleep(6)
    if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
        raise ValueError(f"Source incohérente {path}")
    return path


def render(r: dict, download: bool) -> dict:
    src = source(r, download)
    key = r["id"]
    path = MEDIA / (key + ".webm")
    thumb = MEDIA / (key + ".jpg")
    marker = CACHE / (key + ".json")
    recipe = fingerprint([r, "vp9-540-30-v1"])
    cmd = [
        ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-filter_threads",
        "1",
    ]
    if marker.exists():
        if read(marker) != [recipe, digest(path), digest(thumb)]:
            raise ValueError(f"Extrait existant différent, changer l’identifiant de {key}")
    else:
        if path.exists() or thumb.exists():
            raise FileExistsError(f"Collision de noms pour {key}")
        temp = CACHE / path.name
        poster = CACHE / thumb.name
        subprocess.run(
            cmd
            + [
                "-y",
                "-ss",
                str(r["start"]),
                "-i",
                str(src),
                "-t",
                str(r["length"]),
                "-map_metadata",
                "-1",
                "-vf",
                r["crop"]
                + "fps=30,scale=540:960:force_original_aspect_ratio=increase,crop=540:960,setsar=1",
                "-c:v",
                "libvpx-vp9",
                "-threads",
                "2",
                "-deadline",
                "good",
                "-cpu-used",
                "5",
                "-g",
                "60",
                "-crf",
                "30",
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
                *(["-c:a", "libopus", "-b:a", "64k"] if r["sound"] else ["-an"]),
                str(temp),
            ],
            check=True,
        )
        subprocess.run(
            cmd
            + [
                "-y",
                "-ss",
                str(r["length"] * 0.38),
                "-i",
                str(temp),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(poster),
            ],
            check=True,
        )
        temp.rename(path)
        poster.rename(thumb)
        save(marker, [recipe, digest(path), digest(thumb)])
    count, seconds = ffmpeg.count_frames_and_secs(str(path))
    if abs(count - r["length"] * 30) > 4:
        raise ValueError(f"Durée inattendue pour {key}")
    changes = "Extrait vertical recadré et réencodé, vignette extraite"
    if not r["sound"]:
        changes += ", sans son"
    credit = f"{r['original']} · {r['author']} · Wikimedia Commons. {changes}. Adaptation sous {r['license_name']}."
    return dict(
        id=key,
        title=r["title"],
        description=r["description"],
        category_paths=json.dumps(r["category_paths"], ensure_ascii=False),
        duration_ms=round(seconds * 1000),
        storage_key=path.name,
        thumbnail_key=thumb.name,
        source_url=r["source_url"],
        author=r["author"],
        license_name=r["license_name"],
        license_url=r["license_url"],
        attribution=credit,
        rights_verified_at="2026-12-22T00:00:00+00:00",
        approved="yes",
        sha256=digest(path),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--import-db", action="store_true")
    parser.add_argument(
        "--verify", action="store_true", help="Contrôler les fichiers sans rendu ni import"
    )
    args = parser.parse_args()
    if args.verify:
        if args.download or args.import_db:
            parser.error("--verify s’utilise seul")
        validate_existing()
        return
    for directory in (CACHE, MEDIA, LIVE):
        directory.mkdir(parents=True, exist_ok=True)
    films = read(CONFIG)
    rows = []
    for film in films:
        print(film["id"], film["license_name"], flush=True)
        rows.append(render(film, args.download))
    catalog = MEDIA / "films.csv"
    with catalog.with_suffix(".tmp").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    catalog.with_suffix(".tmp").replace(catalog)
    embeddings = LIVE / "titles.npy"
    meta = LIVE / "manifest.json"
    if not meta.exists():
        text = encode([r["title"] for r in rows], embeddings)
        save(meta, dict(version="live-v1", source=digest(CONFIG), catalogue=digest(catalog), text=text))
    m = read(meta)
    if (
        m["source"] != digest(CONFIG)
        or m["text"]["sha256"] != digest(embeddings)
        or m["catalogue"] != digest(catalog)
    ):
        raise ValueError("Catalogue Live modifié, versionner à nouveau les vecteurs.")
    if args.import_db:
        from sqlalchemy.dialects.postgresql import insert

        from backend.app.config import engine
        from backend.app.schema_v1 import embeddings as table
        from backend.app.seed import seed

        seed(catalog)
        with engine.begin() as db:
            for i, r in enumerate(rows):
                db.execute(
                    insert(table)
                    .values(
                        demo_video_id=r["id"],
                        encoder_version=m["text"]["revision"],
                        taxonomy_version=m["version"],
                        artifact_key=f"live/titles.npy#{i}",
                    )
                    .on_conflict_do_nothing()
                )


def validate_existing() -> None:
    from PIL import Image

    films = read(CONFIG)
    info = CACHE.parent / "info.json"
    commons = read(info) if info.exists() else None
    m = read(LIVE / "manifest.json")
    catalog = MEDIA / "films.csv"
    if (
        m["source"] != digest(CONFIG)
        or m["catalogue"] != digest(catalog)
        or m["text"]["sha256"] != digest(LIVE / "titles.npy")
    ):
        raise ValueError("Empreintes du catalogue ou du texte incorrectes")
    with catalog.open(encoding="utf8", newline="") as f:
        clips = list(csv.DictReader(f))
    for r, clip in zip(films, clips, strict=True):
        source(r, False)
        marker = CACHE / (r["id"] + ".json")
        if not marker.exists():
            raise ValueError("Marqueur de conversion absent")
        if commons is not None:
            meta = commons["File:" + r["original"]]["extmetadata"]
            if (
                r["license_name"] != meta["LicenseShortName"]["value"]
                or r["license_url"] != meta["LicenseUrl"]["value"]
                or r["author"] not in meta["Artist"]["value"]
            ):
                raise ValueError("Attribution incohérente pour " + r["id"])
        if any(
            clip[k] != r[k]
            for k in ("id", "source_url", "author", "license_name", "license_url", "title")
        ):
            raise ValueError("Crédits ou ordre des clips incohérents")
        movie = MEDIA / clip["storage_key"]
        cover = MEDIA / clip["thumbnail_key"]
        if read(marker) != [fingerprint([r, "vp9-540-30-v1"]), digest(movie), digest(cover)] or clip[
            "sha256"
        ] != digest(movie):
            raise ValueError("Extrait ou vignette modifié")
        with Image.open(cover) as img:
            if img.size != (540, 960):
                raise ValueError("Dimensions incorrectes")
            img.verify()
        count, seconds = ffmpeg.count_frames_and_secs(str(movie))
        if abs(int(clip["duration_ms"]) - 1000 * seconds) > 100 or abs(count - r["length"] * 30) > 4:
            raise ValueError("Durée de l’extrait incorrecte")
    print(
        len(films),
        "films vérifiés,",
        sum(r["bytes"] for r in films),
        "octets sources,",
        sum(bool(r["sound"]) for r in films),
        "pistes prévues. Métadonnées Commons locales contrôlées",
        commons is not None,
    )


if __name__ == "__main__":
    main()
