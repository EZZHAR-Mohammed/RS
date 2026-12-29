"""Extend the original Big simulation with E3, E6 and E8. Common E2 judge and E7 diagnostic."""

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.context_contract import protocol_hash
from ai_engine.rec_lab.evaluation.context_summary import check_trace
from ai_engine.rec_lab.evaluation.contextual import FIELDS, SCENARIOS, initial, rollout
from scripts import ablation_ranks as ranks
from scripts.context_rollout_probe import check_inputs


class E6WithCommonDiagnostic:
    """Select using the independent E6 time constants. Report F from the same E7 as other policies."""

    def __init__(self, net, diagnostic):
        self.encoder = net.encoder
        self.critic = net.critic
        self.head = net.ahsa
        self.diagnostic = diagnostic

    def ahsa(self, s, ids, z, e, h):
        pen = self.diagnostic(s, ids, z, e, h)[1]
        return None, pen, ranks.exposure(self.head, s, ids, z)


def simulate(cat, group, model, panels, start, horizon, gap):
    if model == "E3":
        # E3 has an identical judge to E2 and uses zero exposure in Q.
        return rollout(cat, group["E3"], group["E7"], "E2", panels, start, horizon, gap)
    if model == "E6":
        scorer = E6WithCommonDiagnostic(group["E6"], group["E7"].ahsa)
    elif model == "E8":
        # load_pairs verifies the complete AHSA state matches E7.
        scorer = group["E8"]
    else:
        raise ValueError("Ablation non prévue")
    return rollout(cat, group["E2"], scorer, "E7", panels, start, horizon, gap)


@torch.inference_mode()
def run(dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    source = folder("colab-v1", "contextual")
    p = check_inputs(source)
    old, metas, nets = ranks.load_pairs()
    cat = catalogue(True)
    torch.set_num_threads(2)
    if (
        p["checkpoints"] != old["checkpoints"]
        or p["users"] != old["users"]
        or p["train_catalogue"] != len(cat.available)
        or p["gap_seconds"] != 2
        or any(p[k] != old["protocol"][k] for k in ("feature_hash", "split_hash", "code_hash"))
    ):
        raise ValueError("Références non appariées")
    with np.load(source / "profiles.npz", allow_pickle=False) as f:
        warm = dict(f)
    users = warm.pop("users")
    if len(users) != p["users"] or not np.all(np.diff(users) > 0):
        raise ValueError("Profils incompatibles")
    base = read(source / "manifest.json")
    pairs = {str(seed): {key: f"colab-full-{key}-{seed}" for key in ranks.MODELS} for seed in ranks.SEEDS}
    info = dict(
        p,
        policies=list(ranks.MODELS),
        pairs=pairs,
        checkpoints={m["run_id"]: m["best_sha256"] for m in metas},
        inherited=["E2", "E7"],
        parent=base["protocol_hash"],
        source=digest(source / "manifest.json"),
        script=digest(Path(__file__)),
        scoring=digest(Path(ranks.__file__)),
        torch_version=str(torch.__version__),
    )
    dest.mkdir(exist_ok=False, parents=True)
    save(dest / "protocol.json", info)
    shutil.copyfile(source / "profiles.npz", dest / "profiles.npz")
    duration = np.array([(item["duration_ms"] or 0) / 1000 for item in cat.items])
    available = cat.available.numpy() - 1
    files = {
        "protocol.json": digest(dest / "protocol.json"),
        "profiles.npz": digest(dest / "profiles.npz"),
    }
    if files["profiles.npz"] != base["checksums"]["profiles.npz"]:
        raise ValueError("Profils de référence différents")
    for seed, group in nets.items():
        panel = None
        for scenario in SCENARIOS:
            start = initial(warm, scenario)
            for model in ranks.MODELS:
                file = dest / f"{seed}-{scenario}-{model}.npz"
                if model in info["inherited"]:
                    shutil.copyfile(source / file.name, file)
                    if digest(file) != base["checksums"][file.name]:
                        raise ValueError("Trace de référence différente")
                    with np.load(file, allow_pickle=False) as f:
                        trace = {k: f[k] for k in FIELDS}
                        current = f["panels"]
                    if panel is None:
                        panel = current
                        if (
                            panel.shape != (len(users), p["catalogue"])
                            or not np.isin(panel, available).all()
                            or np.any(np.diff(np.sort(panel, axis=1), axis=1) == 0)
                        ):
                            raise ValueError("Panneau incorrect")
                    if not np.array_equal(panel, current):
                        raise ValueError("Candidats différents")
                else:
                    chunks = []
                    for i in range(0, len(users), p["batch"]):
                        if (dest / "cancel.flag").exists():
                            raise SystemExit(2)
                        part = slice(i, i + p["batch"])
                        chunks.append(
                            simulate(
                                cat,
                                group,
                                model,
                                torch.tensor(panel[part] + 1),
                                {k: v[part] for k, v in start.items()},
                                p["horizon"],
                                p["gap_seconds"],
                            )
                        )
                    trace = {k: np.concatenate([c[k] for c in chunks]) for k in FIELDS}
                    np.savez_compressed(file, panels=panel, **trace)
                check_trace(trace, panel, start["hist"].numpy(), duration, p["gap_seconds"])
                files[file.name] = digest(file)
                print(seed, scenario, model, round(time.perf_counter() - started, 1), "s", flush=True)
    decisions = len(users) * len(ranks.SEEDS) * len(SCENARIOS) * p["horizon"]
    save(
        dest / "manifest.json",
        dict(
            protocol_hash=protocol_hash(info),
            seconds=time.perf_counter() - started,
            decisions=decisions * len(ranks.MODELS),
            new_decisions=decisions * 3,
            checksums=files,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    run(folder(parser.parse_args().output, "contextual"))
