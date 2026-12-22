"""Run paired full Big train/validation fits locally, sequentially and resumably."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ["FIXTURE_MODE"] = "false"
from ai_engine.rec_lab.common import ART, config, folder, read, save  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pause", action="store_true")
    args = p.parse_args()
    status = ART / "campaign.json"
    prior = read(status) if status.exists() else {}
    if prior.get("state") == "running" and psutil.pid_exists(prior["pid"]):
        owner = psutil.Process(prior["pid"])
        if owner.create_time() == prior["started"]:
            if args.pause:
                (folder(prior["run_id"]) / "cancel.flag").touch()
                return
            raise SystemExit("Une campagne est déjà en cours.")
    if args.pause:
        raise SystemExit("Aucune campagne active.")
    jobs = [
        (f"full-{model}-{seed}", model, seed)
        for seed in config("evaluation")["seeds"]
        for model in ("E7", "E2")
    ]
    info = dict(
        pid=os.getpid(),
        started=psutil.Process().create_time(),
        jobs=[key for key, _, _ in jobs],
        completed=[],
    )
    try:
        for rid, model, seed in jobs:
            path = folder(rid)
            path.mkdir(exist_ok=True, parents=True)
            info.update(state="running", run_id=rid)
            save(status, info)
            if not (path / "manifest.json").exists():
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "ai_engine.rec_lab.cli",
                    "train",
                    "--real",
                    "--model",
                    model,
                    "--seed",
                    str(seed),
                    "--run-id",
                    rid,
                    "--preset",
                    "full",
                ]
                if (path / "checkpoint_last.pt").exists():
                    cmd.append("--resume")
                print(" ".join(cmd), flush=True)
                with (path / "training.log").open("a", encoding="utf8") as log:
                    result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode == 2 and (path / "cancel.flag").exists():
                    save(status, dict(info, state="paused"))
                    return
                result.check_returncode()
            meta = read(path / "manifest.json")
            if not (
                meta["config"].get("stream")
                and meta["model"] == model
                and meta["seed"] == seed
                and meta["mode"] == "real"
                and meta["run_id"] == rid
            ):
                raise ValueError("Run incompatible")
            info["completed"].append(rid)
            # Training can continue offline while the PostgreSQL service is stopped.
            if subprocess.run([sys.executable, "-m", "backend.app.index"]).returncode:
                print("Relancer python -m backend.app.index dès que PostgreSQL est disponible.")
        save(status, dict(info, state="completed"))
    except BaseException:
        save(status, dict(info, state="interrupted"))
        raise


if __name__ == "__main__":
    main()
