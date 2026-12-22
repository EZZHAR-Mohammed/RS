"""Verified KuaiRec v2.0 download. Only extract whitelisted public tables."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

URL = "https://zenodo.org/records/18164998/files/"
FILES = {
    "KuaiRec.zip": (431964858, "261550d472c48eff4990fb13c0e5bcf7"),
    "kuairec_caption_category.csv": (1964578, "31bc38cdccdf75a71df137779035f8cb"),
    "video_raw_categories_multi.csv": (1724451, "d05eea147135d2cdf7759fba5c0d70d4"),
}
RAW = Path(os.getenv("DATA_ROOT", "data")) / "raw"


def digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for name in reversed(FILES):
        size, md5 = FILES[name]
        dest = RAW / name
        tmp = dest.with_suffix(".part")
        if not dest.exists():
            if not tmp.exists() or tmp.stat().st_size < size:
                subprocess.run(
                    [
                        "curl",
                        "-sS",
                        "-L",
                        "-f",
                        "--retry",
                        "5",
                        "--retry-delay",
                        "6",
                        "--connect-timeout",
                        "30",
                        "-C",
                        "-",
                        "-o",
                        str(tmp),
                        URL + name,
                    ],
                    check=True,
                )
            if tmp.stat().st_size != size or digest(tmp, "md5") != md5:
                raise ValueError(f"{name}: fichier partiel ou MD5 différent de Zenodo")
            tmp.rename(dest)
        if dest.stat().st_size != size or digest(dest, "md5") != md5:
            raise ValueError(f"Archive locale non conforme, conservée : {name}")
        inventory[name] = dict(url=URL + name, size=size, md5=md5, sha256=digest(dest))
        print(name, inventory[name], flush=True)
    with ZipFile(RAW / "KuaiRec.zip") as archive:
        listing = {i.filename: i.file_size for i in archive.infolist()}
        for name in ("big_matrix.csv", "small_matrix.csv", "item_categories.csv"):
            entries = [
                i
                for i in archive.infolist()
                if Path(i.filename).name == name and not i.filename.startswith("__MACOSX")
            ]
            if len(entries) != 1 or entries[0].file_size > 2_000_000_000:
                raise ValueError(f"Entrée non conforme {name}")
            dest = RAW / name
            tmp = dest.with_suffix(".extract")
            with archive.open(entries[0]) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, 1024**2)
            if dest.exists():
                if digest(dest) != digest(tmp):
                    raise ValueError(f"Conflit dans raw : {name}")
                tmp.unlink()
            else:
                tmp.rename(dest)
            inventory[name] = dict(sha256=digest(dest), size=dest.stat().st_size)
    record = dict(
        dataset="KuaiRec",
        version="2.0",
        record=18164998,
        license="CC-BY-4.0 (Zenodo)",
        inventory=inventory,
        archive=listing,
    )
    path = RAW / "manifest.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf8"))
        if any(current.get(k) != v for k, v in record.items()):
            raise ValueError("Manifeste brut en conflit. Fichier existant conservé.")
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(**record, archive_license="CC-BY-SA-4.0 (KuaiRec 2.0/LICENSE)"), f, indent=2)
    print("Mentions de licence divergentes entre Zenodo et l’archive. Voir docs/protocol.md.")


if __name__ == "__main__":
    download()
