"""Run Big validation exactly once after all expected fits. Never train, freeze or replay."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_engine.rec_lab.common import ART, config, folder, read, root, save  # noqa: E402
from ai_engine.rec_lab.data.acquire import digest  # noqa: E402


def campaign_state(record: dict, jobs: list[str]) -> str:
    if record["jobs"] != jobs or record["completed"] != jobs[: len(record["completed"])]:
        raise ValueError("Séquence de campagne différente")
    if record["state"] == "completed" and record["completed"] == jobs:
        return "completed"
    if record["state"] != "running":
        raise RuntimeError("Campagne arrêtée ou incomplète")
    proc = psutil.Process(record["pid"])
    if not proc.is_running() or proc.create_time() != record["started"]:
        raise RuntimeError("Ancien PID de campagne")
    return "waiting"


def validate_inputs(jobs: list[str]) -> None:
    data = root(True) / "split_manifest.json"
    split = read(data)["split"]
    for rid in jobs:
        path = folder(rid)
        m = read(path / "manifest.json")
        if not (
            m["mode"] == "real"
            and m["run_id"] == rid
            and f"full-{m['model']}-{m['seed']}" == rid
            and m["config"].get("stream")
            and all(m[s + "_n"] == split[s]["n"] for s in ("train", "val"))
            and m["split_hash"] == digest(data)
            and m["best_sha256"] == digest(path / "checkpoint_best.pt")
        ):
            raise ValueError(f"Checkpoint incompatible {rid}")


def plan(jobs: list[str]) -> list[list[str]]:
    models = sorted(jobs, key=lambda rid: (int(rid.split("-")[2]), rid))
    judges = [r for r in models if r.startswith("full-E2-")]
    return [
        ["ai_engine.rec_lab.cli", "validate", "--real", "--runs", *models, "--output", "full-main"],
        ["ai_engine.rec_lab.cli", "readiness", "--real", "--runs", *judges, "--output", "full-v1"],
        ["ai_engine.rec_lab.cli", "inspect", "--real", "--runs", *models],
        ["backend.app.index"],
    ]


def follow(check: bool) -> None:
    jobs = [f"full-{model}-{seed}" for seed in config("replay")["seeds"] for model in ("E7", "E2")]
    status = ART / "after_campaign.json"
    campaign = ART / "campaign.json"
    info = read(campaign)
    identity = (info["pid"], info["started"])
    if check:
        # A stopped campaign is a valid observation, never permission to run validation.
        state = info["state"]
        if state not in ("paused", "interrupted"):
            state = campaign_state(info, jobs)
        print(state, info["run_id"], len(info["completed"]), "/", len(jobs))
        if status.is_file():
            print(read(status))
        return
    state = campaign_state(info, jobs)
    if folder("full-main", "exports").exists() or folder("full-v1", "diagnostics").exists():
        raise FileExistsError("Export complet déjà présent ou partiel. Aucun écrasement.")

    def report(step: str) -> None:
        print(step, flush=True)
        save(status, dict(state=step, campaign_pid=identity[0], pid=os.getpid(), updated=time.time()))

    try:
        if state == "waiting":
            report(state)
        while state == "waiting":
            time.sleep(60)
            current = read(campaign)
            if (current["pid"], current["started"]) != identity:
                raise RuntimeError("Changement de campagne")
            state = campaign_state(current, jobs)
        validate_inputs(jobs)
        for command in plan(jobs):
            report(command[1] if len(command) > 1 else "index")
            subprocess.run([sys.executable, "-u", "-m", *command], check=True)
        report("completed")
    except BaseException:
        report("interrupted")
        raise


if __name__ == "__main__":
    os.chdir(ROOT)
    os.environ["FIXTURE_MODE"] = "false"
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Lecture seule")
    if parser.parse_args().check:
        follow(True)
    else:
        try:
            with FileLock(str(ART / "after_campaign.lock"), timeout=0):
                follow(False)
        except Timeout:
            raise SystemExit("Un suivi est déjà actif") from None
