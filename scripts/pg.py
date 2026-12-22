"""Cluster PostgreSQL local consacré à la démo. Ne touche à aucun service installé."""

import argparse
import os
import secrets
import shutil
import socket
import subprocess
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1] / ".local"
CLUSTER = LOCAL / "pgdata"
PORT = "55432"


def run(tool: str, *args: str, check: bool = True) -> int:
    binary = shutil.which(tool)
    if not binary and os.name == "nt":
        base = Path(os.getenv("ProgramFiles", r"C:\Program Files")) / "PostgreSQL" / "17" / "bin"
        binary = str(base / (tool + ".exe"))
    if not binary:
        raise SystemExit("Ajouter les binaires PostgreSQL 17 au PATH.")
    return subprocess.run([binary, "-D", str(CLUSTER), *args], check=check).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status"], default="start", nargs="?")
    action = parser.parse_args().action
    env = LOCAL / "reclab.env"
    if action != "start":
        raise SystemExit(run("pg_ctl", action, check=False))
    LOCAL.mkdir(exist_ok=True)
    if (CLUSTER / "PG_VERSION").exists() and not run("pg_ctl", "status", check=False):
        return
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", int(PORT))) == 0:
            raise SystemExit(f"Port {PORT} occupé, arrêt pour protéger le cluster existant.")
    if not CLUSTER.exists():
        secret = secrets.token_urlsafe(30)
        if env.exists():
            raise SystemExit("Conserver le fichier de connexion du cluster précédent.")
        key = LOCAL / "new.password"
        with key.open("x", encoding="ascii") as file:
            key.chmod(0o600)
            file.write(secret)
        try:
            run(
                "initdb",
                "-A",
                "scram-sha-256",
                "-U",
                "reclab",
                "-E",
                "UTF8",
                "--locale=C",
                "--pwfile=" + str(key),
            )
            with env.open("x", encoding="ascii") as file:
                env.chmod(0o600)
                file.write(
                    f"DATABASE_URL=postgresql+psycopg://reclab:{secret}@127.0.0.1:{PORT}/postgres\n"
                )
        finally:
            key.unlink()
    if not env.exists():
        raise SystemExit("Fichier de connexion absent, vérifier le cluster local.")
    run(
        "pg_ctl",
        "start",
        "-w",
        "-l",
        str(LOCAL / "pg.log"),
        "-o",
        f"-p {PORT} -h 127.0.0.1 -c shared_buffers=24MB -c max_connections=25",
    )


if __name__ == "__main__":
    main()
