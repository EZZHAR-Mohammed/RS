"""Post-hoc score diagnostic on saved E7 states. No training and no change to future states."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import catalogue, engine
from ai_engine.rec_lab.common import folder, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.context_contract import protocol_hash
from ai_engine.rec_lab.evaluation.contextual import initial, recent_root


@torch.inference_mode()
def probe(path: Path) -> None:
    m = read(path / "manifest.json")
    p = read(path / "protocol.json")
    if (
        p["simulator"] != "contextual"
        or p["feedback"] != "predicted"
        or protocol_hash(p) != m["protocol_hash"]
        or digest(path / "protocol.json") != m["checksums"]["protocol.json"]
        or p["seeds"] != [42, 73, 101]
        or p["scenarios"] != ["cold", "warm"]
    ):
        raise ValueError("Protocole incorrect")
    target = path / "exposure_probe.json"
    if target.exists():
        raise FileExistsError(target)

    def trace(name):
        if digest(path / name) != m["checksums"][name]:
            raise ValueError("Trace incohérente")
        with np.load(path / name, allow_pickle=False) as x:
            return {k: x[k] for k in x.files}

    cat = catalogue(True)
    torch.set_num_threads(p["threads"])
    profiles = trace("profiles.npz")
    users = profiles.pop("users")
    out = []
    for seed in p["seeds"]:
        rid = p["pairs"][str(seed)]["E7"]
        net, meta = engine(True, rid)
        if meta["seed"] != seed or meta["model"] != "E7" or meta["best_sha256"] != p["checkpoints"][rid]:
            raise ValueError("Poids incohérents")
        for scenario in p["scenarios"]:
            original = trace(f"{seed}-{scenario}-E7.npz")
            init = initial(profiles, scenario)
            totals = np.zeros(7, dtype=np.int64)
            for i in range(0, len(users), p["batch"]):
                part = slice(i, i + p["batch"])
                panels = torch.tensor(original["panels"][part] + 1)
                hist, fb, elapsed = (init[k][part] for k in ("hist", "feedback", "elapsed"))
                mask = (panels[:, :, None] != hist[:, None, -20:]).all(-1)
                n = len(hist)
                rows = torch.arange(n)
                for t in range(p["horizon"]):
                    s = dict(
                        hist=hist, feedback=fb, elapsed=elapsed.float(), step=torch.full((n,), float(t))
                    )
                    z, e, _, logits, _ = net.encoder(s, panels)
                    pre = net.ahsa(s, panels, z, e, logits)[2]
                    q = net.critic(z, e, pre)
                    neutral = net.critic(z, e, torch.zeros_like(pre))
                    index = q.masked_fill(~mask, -torch.inf).argmax(1)
                    other = neutral.masked_fill(~mask, -torch.inf).argmax(1)
                    video = panels[rows, index]
                    alt = panels[rows, other]
                    if not np.array_equal(video.numpy() - 1, original["video_id"][part, t]):
                        raise ValueError("Impossible de reproduire la décision de départ")
                    mask[rows, index] = False
                    a = recent_root(cat.roots, s, video)
                    b = recent_root(cat.roots, s, alt)
                    if not np.array_equal(a.numpy(), original["recent_root"][part, t]):
                        raise ValueError("Historique incohérent")
                    ok = (a >= 0) & (b >= 0)
                    totals += [
                        n,
                        int((video != alt).sum()),
                        int(ok.sum()),
                        int(a[ok].sum()),
                        int(b[ok].sum()),
                        int(((a > b) & ok).sum()),
                        int(((b > a) & ok).sum()),
                    ]
                    # Keep the original trajectory, even when the counterfactual action differs.
                    dt = torch.from_numpy(original["elapsed_seconds"][part, t, None])
                    watch = torch.from_numpy(original["normalized"][part, t, None])
                    hist = torch.cat((hist[:, 1:], video[:, None]), 1)
                    fb = torch.cat((fb[:, 1:], watch), 1)
                    elapsed = torch.cat((elapsed[:, 1:] + dt, dt), 1) * (hist > 0)
            row = dict(
                seed=seed,
                scenario=scenario,
                weights=net.critic.exposure.weight.flatten().tolist(),
                **dict(
                    zip(
                        (
                            "decisions",
                            "changed",
                            "comparable",
                            "recent",
                            "neutral_recent",
                            "added_recent",
                            "avoided_recent",
                        ),
                        totals.tolist(),
                        strict=True,
                    )
                ),
            )
            out.append(row)
            print(row, flush=True)
    save(
        target,
        dict(
            source=digest(path / "manifest.json"),
            script=digest(Path(__file__)),
            diagnostic="remove_direct_Q_exposure_at_fixed_E7_states",
            results=out,
        ),
    )


if __name__ == "__main__":
    probe(folder(sys.argv[1], "contextual"))
