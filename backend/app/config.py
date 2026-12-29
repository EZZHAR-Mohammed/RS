"""Local settings. Environment overrides the project and generated cluster files."""

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
if not os.getenv("DATABASE_URL"):
    load_dotenv(ROOT / ".local" / "reclab.env", override=True)
URL = os.getenv("DATABASE_URL", "")
if not URL and os.getenv("RECLAB_DB_PASSWORD_FILE"):
    from urllib.parse import quote

    password = Path(os.environ["RECLAB_DB_PASSWORD_FILE"]).read_text(encoding="ascii").strip()
    URL = f"postgresql+psycopg://reclab:{quote(password, safe='')}@db:5432/reclab"
REAL = os.getenv("FIXTURE_MODE", "true").lower() in ("0", "false", "no")
MODE = "real" if REAL else "fixture"
REPLAY = not REAL or os.getenv("REPLAY_UNLOCKED") == "1"
FINAL_REPORT = REAL and os.getenv("RECLAB_FINAL_REPORT") == "small-v04"
MEDIA = (ROOT / os.getenv("MEDIA_ROOT", "media")).resolve()
ART = (ROOT / os.getenv("ARTIFACT_ROOT", "artifacts")).resolve()
DATA = ROOT / os.getenv("DATA_ROOT", "data") / "processed" / MODE
ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,96}")


def safe_file(base: Path, *parts: str) -> Path:
    path = base.joinpath(*parts).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("Fichier hors du répertoire autorisé")
    return path


# Use the installed PostgreSQL client where Windows policy restricts binary Python extensions.
if os.name == "nt":
    pg = Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "PostgreSQL" / "17" / "bin"
    if (pg / "libpq.dll").exists():
        os.environ["PATH"] = str(pg) + os.pathsep + os.environ["PATH"]
        os.environ.setdefault("PSYCOPG_IMPL", "python")

if not URL.startswith("postgresql+psycopg://"):
    raise RuntimeError("Définir DATABASE_URL=postgresql+psycopg://… ou lancer python scripts/pg.py start")
engine = create_engine(
    URL,
    pool_pre_ping=True,
    pool_size=4,
    max_overflow=3,
    pool_timeout=10,
    connect_args={"connect_timeout": 5},
    hide_parameters=True,
)
