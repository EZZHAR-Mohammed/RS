"""Check that the half-exposure replication and its paired metrics match the saved Big traces."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.common import folder, read
from ai_engine.rec_lab.data.acquire import digest
from scripts import replicate_half_exposure as run


def check(dest):
    torch.set_num_threads(2)
    p = run.p
    protocol = read(dest / "protocol.json")
    files = {"users.npz", "ranks.npz", "report.json", "protocol.json"} | {
        f"{s}-{k}.npz" for s in p.SEEDS for k in run.MODELS
    }
    p.ablation_report.verify_files(dest, files, read(dest / "manifest.json")["checksums"])
    ranks = folder("full-ablations-v1", "ablation_ranks")
    sim = folder("full-ablations", "contextual")
    previous = folder("tau-decay-v1", "tau_evaluations")
    if (
        protocol["script"] != digest(Path(run.__file__))
        or protocol["implementation"] != digest(Path(p.__file__))
        or protocol["split"] != "val"
        or protocol["feedback"] != "predicted"
        or protocol["scenario"] != "warm"
        or protocol["source_ranks"] != digest(ranks / "manifest.json")
        or protocol["source_sim"] != digest(sim / "manifest.json")
        or protocol["prior"] != digest(previous / "manifest.json")
        or protocol["score_scale"] != 0.5
    ):
        raise ValueError("Provenance incompatible")
    for src, context in ((ranks, False), (sim, True)):
        _, cfg = p.ablation_report.verified(src, context)
        if protocol["weights"] != cfg["checkpoints"]:
            raise ValueError("Poids différents")
    profiles = p.ablation_report.load_npz(sim / "profiles.npz")
    if digest(previous / "profiles.npz") != read(previous / "manifest.json")["checksums"]["profiles.npz"]:
        raise ValueError("Pilote différent")
    with np.load(previous / "profiles.npz", allow_pickle=False) as f:
        pick = run.select(profiles["users"], f["users"])
    users = profiles["users"][pick]
    np.testing.assert_array_equal(users, p.ablation_report.load_npz(dest / "users.npz")["users"])
    data = p.ablation_report.load_npz(dest / "ranks.npz")
    np.testing.assert_array_equal(users, np.unique(data["user"]))
    offset = 0
    for i in range(1, 33):
        part = p.ablation_report.load_npz(ranks / f"part-{i:02d}.npz")
        keep = np.isin(part["user"], users)
        stop = offset + keep.sum()
        for key in data:
            if not key.endswith("_half"):
                np.testing.assert_array_equal(part[key][keep], data[key][offset:stop])
        offset = stop
    if offset != len(data["user"]):
        raise ValueError("Événements supplémentaires")
    cat = p.catalogue(True)
    duration = np.array([(item["duration_ms"] or 0) / 1000 for item in cat.items])
    history = p.initial({k: profiles[k][pick] for k in ("hist", "feedback", "elapsed")}, "warm")[
        "hist"
    ].numpy()
    for seed in p.SEEDS:
        with np.load(sim / f"{seed}-warm-E7.npz", allow_pickle=False) as f:
            panels = f["panels"][pick]
        for label in run.MODELS:
            log = p.ablation_report.load_npz(dest / f"{seed}-{label}.npz")
            p.check_trace(log, panels, history, duration, 2.0)
            if label != "E7_half":
                with np.load(sim / f"{seed}-warm-{label}.npz", allow_pickle=False) as f:
                    np.testing.assert_array_equal(panels, f["panels"][pick])
                    for key in p.FIELDS:
                        np.testing.assert_array_equal(log[key], f[key][pick])
    report = run.summarize(dest, data)
    if read(dest / "report.json") != report:
        raise ValueError("Synthèse non reproductible")
    print(
        report["profiles"], report["events"], report["per_policy_decisions"], digest(dest / "report.json")
    )


if __name__ == "__main__":
    check(folder(run.ID, "tau_evaluations"))
