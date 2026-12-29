"""Local RecLab commands. No downloads, test labels or full dataset training."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(*args: str) -> None:
    subprocess.run([PYTHON, *args], cwd=ROOT, check=True)


def experiment(real: bool) -> None:
    artifacts = ROOT / os.getenv("ARTIFACT_ROOT", "artifacts")
    data = ROOT / os.getenv("DATA_ROOT", "data")
    mode = "real" if real else "fixture"
    processed = data / "processed" / mode
    cli = ["-m", "ai_engine.rec_lab.cli"]
    flags = ["--real"] if real else []
    if not (processed / "split_manifest.json").exists():
        if real:
            raise SystemExit("Préparer KuaiRec et les embeddings avant le pilote.")
        if processed.exists() or (data / "fixture").exists():
            raise SystemExit("Fixture partielle conservée. Vérifier DATA_ROOT avant de continuer.")
        run(*cli, "prepare")
    run(*cli, "verify", *flags)

    def train(model: str, seed: int) -> str:
        name = f"pilot-{model}-{seed}" if real else {"E2": "demo-cql", "E7": "demo-ahsa"}[model]
        path = artifacts / "runs" / name
        if not (path / "manifest.json").exists():
            if path.exists():
                raise SystemExit(f"Run interrompu {name}. Vérifier le checkpoint avant --resume.")
            run(*cli, "train", *flags, "--run-id", name, "--model", model, "--seed", str(seed))
        info = json.loads((path / "manifest.json").read_text(encoding="utf8"))
        if (info["mode"], info["model"], info["seed"]) != (mode, model, seed):
            raise SystemExit(f"Version du run {name} incompatible. Données conservées.")
        return name

    def export(name: str, models: list[str]) -> None:
        if not (artifacts / "exports" / name / "manifest.json").exists():
            run(*cli, "validate" if real else "evaluate", *flags, "--output", name, "--runs", *models)

    if real:
        export("pilot-main", [train(model, seed) for seed in (42, 73, 101) for model in ("E2", "E7")])
        export("pilot-ablations", [train(f"E{i}", 42) for i in range(1, 9)])
    else:
        export("demo", [train("E2", 42), train("E7", 42)])
        media = ROOT / os.getenv("MEDIA_ROOT", "media")
        if not (media / "catalog.csv").exists():
            run("scripts/media.py")
        run("-m", "backend.app.seed")
    if real:
        judges = [f"pilot-E2-{seed}" for seed in (42, 73, 101)]
        if not (artifacts / "sequential/pilot-e0").exists():
            run("-m", "ai_engine.rec_lab.baselines.sequential", "--real", "--output", "pilot-e0")
        if not (artifacts / "diagnostics/pilot-v1/readiness.json").exists():
            run(*cli, "readiness", "--real", "--runs", *judges, "--output", "pilot-v1")
        models = [f"pilot-E{i}-42" for i in range(1, 9)]
        models += [f"pilot-{model}-{seed}" for seed in (73, 101) for model in ("E2", "E7")]
    else:
        models = ["demo-cql", "demo-ahsa"]
    run(*cli, "inspect", *flags, "--runs", *models)
    run("-m", "backend.app.index")
    # Validate existing outputs too. Never silently reuse stale exports.
    from backend.app.artifacts import evaluation_rows

    for name in ["pilot-main", "pilot-ablations"] if real else ["demo"]:
        rows = evaluation_rows(name)
        if not rows:
            raise SystemExit(f"Export {name} absent ou incompatible avec les modèles et les données.")
        print(f"{mode} / {name} : {len(rows)} mesures vérifiées", flush=True)
    if real:
        from ai_engine.rec_lab.baselines.report import verified

        source = artifacts / "exports/pilot-main/manifest.json"
        verified(artifacts, json.loads(source.read_text(encoding="utf8")))


def serve(real: bool, check: bool = False, e2e: bool = False, final: bool = False) -> None:
    api_port, web_port = (8002, 5174) if real else (8000, 5173)
    if final:
        api_port, web_port = 8003, 5175
        os.environ.update(RECLAB_FINAL_REPORT="small-v04", REPLAY_UNLOCKED="0")
    if check:
        # Use separate transient ports to leave any running demo untouched.
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            second.bind(("127.0.0.1", 0))
            api_port, web_port = first.getsockname()[1], second.getsockname()[1]
    api = f"http://127.0.0.1:{api_port}"
    web = f"http://127.0.0.1:{web_port}"
    os.environ.update(API_PROXY=api, ALLOWED_ORIGINS=web + f",http://localhost:{web_port}")
    vite = ROOT / "frontend/node_modules/vite/bin/vite.js"
    node = shutil.which("node")
    if not node or not vite.exists():
        raise SystemExit("Installer Node et lancer npm ci --prefix frontend.")
    for port in (api_port, web_port):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(
                    f"Port {port} occupé. Vérifier les services existants sur {web} et {api}."
                )
    children = []
    try:
        children.append(
            subprocess.Popen(
                [
                    PYTHON,
                    "-m",
                    "uvicorn",
                    "backend.app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(api_port),
                    "--no-access-log",
                ],
                cwd=ROOT,
            )
        )
        for _ in range(60):
            if children[0].poll() is not None:
                raise SystemExit("Démarrage de l’API impossible.")
            try:
                with urlopen(api + "/health", timeout=2) as response:
                    health = json.load(response)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("API indisponible. Vérifier PostgreSQL et les migrations.")
        if not health["worker"]:
            children.append(subprocess.Popen([PYTHON, "-m", "backend.app.worker"], cwd=ROOT))
        children.append(
            subprocess.Popen(
                [node, str(vite), "--host", "127.0.0.1", "--port", str(web_port)], cwd=ROOT / "frontend"
            )
        )
        print(f"RecLab {health['mode']} · {web} · Ctrl+C pour arrêter", flush=True)
        if check:
            for _ in range(60):
                try:
                    with urlopen(web + "/health", timeout=2) as response:
                        status = json.load(response)
                    if (
                        status["worker"]
                        and status["dataset_ready"]
                        and status["mode"] == ("real" if real else "fixture")
                    ):
                        with urlopen(web + "/api/v1/evaluation/compare", timeout=10) as response:
                            rows = json.load(response)
                        if not rows or not all(row["mode"] == status["mode"] for row in rows):
                            raise SystemExit("Résultats absents ou environnement incompatible.")
                        print(
                            f"API, proxy Vite, PostgreSQL, worker et {len(rows)} lignes vérifiés.",
                            flush=True,
                        )
                        if e2e:
                            runner = ROOT / "frontend/node_modules/@playwright/test/cli.js"
                            if not runner.is_file():
                                raise SystemExit("Playwright absent. Lancer npm ci --prefix frontend.")
                            subprocess.run(
                                [node, str(runner), "test"],
                                cwd=ROOT / "frontend",
                                env=dict(
                                    os.environ,
                                    RECLAB_E2E="pilot" if real else "fixture",
                                    RECLAB_TEST_PORT=str(web_port),
                                ),
                                check=True,
                            )
                        return
                except OSError:
                    pass
                time.sleep(0.5)
            raise SystemExit("Services non prêts.")
        while all(child.poll() is None for child in children):
            time.sleep(1)
        raise SystemExit("Un service s’est arrêté.")
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "pilot", "serve", "check"])
    parser.add_argument("--real", action="store_true", help="Serve the local KuaiRec pilot")
    parser.add_argument("--final", action="store_true", help="Serve the audited final summary on 5175")
    parser.add_argument("--e2e", action="store_true", help="Run Playwright on temporary check ports")
    args = parser.parse_args()
    if args.final and (not args.real or args.action != "serve"):
        parser.error("--final requires serve --real")
    if args.e2e and args.action != "check":
        parser.error("--e2e requires check")
    if args.real and args.action not in ("serve", "check"):
        parser.error(
            "--real is only used with serve or check. Use pilot to train the bounded KuaiRec models."
        )
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    load_dotenv(ROOT / ".env")
    real = args.real or args.action == "pilot"
    os.environ["FIXTURE_MODE"] = "false" if real else "true"
    if not (os.getenv("DATABASE_URL") or os.getenv("RECLAB_DB_PASSWORD_FILE")):
        run("scripts/pg.py", "start")
    if args.action in ("serve", "check"):
        serve(real, args.action == "check", args.e2e, args.final)
    else:
        run("-m", "alembic", "-c", "backend/alembic.ini", "upgrade", "head")
        experiment(real)


if __name__ == "__main__":
    main()
