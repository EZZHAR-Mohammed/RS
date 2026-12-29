"""Paired contextual rollouts from Big only. No training, replay or test feedback."""

import platform
import time
from pathlib import Path

import duckdb
import numpy as np
import torch

from ..bridge import catalogue, engine, support
from ..common import config, fingerprint, folder, root, save
from ..data.acquire import digest
from ..training.stream import Split
from .validation import plan, shared_encoder, validation_split

POLICIES = ("E2", "E7", "Greedy", "Popularity")
SCENARIOS = ("cold", "warm")
FIELDS = ("video_id", "normalized", "elapsed_seconds", "ahsa_f", "recent_root")
WINDOW = 60
BATCH = 96


def profiles(manifests: list[dict]) -> tuple[np.ndarray, dict]:
    """Validation supplies IDs only. Right-align up to 20 events of the last training session."""
    val = validation_split(True, manifests)
    train = Split(root(True), "train", manifests[0]["config"])
    if not train.hashes or any(
        train.hashes != m["partitions"]["train"] or train.n != m["train_n"] for m in manifests
    ):
        raise ValueError("Train incompatible")
    with duckdb.connect(config={"threads": 1, "memory_limit": "128MB"}) as db:
        users = (
            db.execute(
                "select distinct user_id from read_parquet(?) order by user_id",
                [list(map(str, val.files))],
            )
            .fetchnumpy()["user_id"]
            .astype(np.int64)
        )
        if len(users) != val.users:
            raise ValueError("Profils de validation incomplets")
        position = {int(u): i for i, u in enumerate(users)}
        hist = np.zeros((len(users), 100), dtype=np.int64)
        feedback = np.zeros_like(hist, dtype=np.float32)
        elapsed = np.zeros_like(hist, dtype=np.float64)
        cat = catalogue(True)
        gap = config("evaluation")["gap_seconds"]
        for file in train.files:
            rows = db.execute(
                """
                with ends as (select user_id, max(idx) last_idx, max(session_start) last_session
                              from read_parquet(?) group by user_id)
                select t.user_id, video_id, normalized, ts from read_parquet(?) t join ends using(user_id)
                where idx >= greatest(last_session, last_idx - 19) order by t.user_id, idx
            """,
                [str(file), str(file)],
            ).fetchnumpy()
            uids, start, sizes = np.unique(rows["user_id"], return_index=True, return_counts=True)
            for user, first, n in zip(uids, start, sizes, strict=True):
                if user not in position:
                    continue
                i = position[user]
                if n > 20 or hist[i, -1]:
                    raise ValueError("Historique fragmenté")
                part = slice(first, first + n)
                hist[i, -n:] = rows["video_id"][part] + 1
                feedback[i, -n:] = rows["normalized"][part]
                ts = rows["ts"][part]
                duration = cat.items[hist[i, -1] - 1]["duration_ms"] / 1000
                elapsed[i, -n:] = ts[-1] - ts + duration * float(feedback[i, -1]) + gap
    if not hist[:, -1].all() or not np.all(elapsed[hist > 0] > 0):
        raise ValueError("Historique train manquant")
    return users, dict(hist=hist, feedback=feedback, elapsed=elapsed)


def initial(warm: dict, scenario: str) -> dict:
    if scenario not in SCENARIOS:
        raise ValueError("Scénario inconnu")
    return {k: torch.from_numpy(x if scenario == "warm" else np.zeros_like(x)) for k, x in warm.items()}


def recent_root(roots: torch.Tensor, s: dict, chosen: torch.Tensor) -> torch.Tensor:
    """A repeated root within 60 s in the last 20 events. -1 marks unknown support."""
    previous = roots[s["hist"][:, -20:]]
    current = roots[chosen]
    known = current.any(-1) & previous.any(-1).any(-1)
    overlap = (current[:, None] * previous).sum(-1) > 0
    recent = (overlap & (s["elapsed"][:, -20:] <= WINDOW)).any(-1)
    return torch.where(known, recent.long(), -1)


@torch.inference_mode()
def rollout(
    cat, e2, e7, policy: str, panels: torch.Tensor, start: dict, horizon: int, gap: float
) -> dict:
    """Batched equivalent of bridge.decide, with a separate common diagnostic after selection."""
    if policy not in POLICIES or not 1 <= horizon <= 20 or gap < 0:
        raise ValueError("Scénario invalide")
    if not torch.all(panels > 0) or torch.any(panels.sort(1).values.diff(dim=1) == 0):
        raise ValueError("Candidats invalides")
    n = len(panels)
    hist, feedback, elapsed = (start[k] for k in ("hist", "feedback", "elapsed"))
    mask = (panels[:, :, None] != hist[:, None, -20:]).all(-1)
    if (mask.sum(1) < horizon).any():
        raise ValueError("Support insuffisant")
    logs = {k: [] for k in FIELDS}
    rows = torch.arange(n)
    for t in range(horizon):
        state = dict(
            hist=hist, feedback=feedback, elapsed=elapsed.float(), step=torch.full((n,), float(t))
        )
        # The fitted encoders are checked for exact equality before sharing their outputs.
        net = e7 if policy == "E7" else e2
        z, e, _, logits, _ = net.encoder(state, panels)
        if policy == "E7":
            _, pen, pre, *_ = e7.ahsa(state, panels, z, e, logits)
            scores = e7.critic(z, e, pre)
        elif policy == "E2":
            scores = e2.critic(z, e, logits.new_zeros((*panels.shape, 3)))
        elif policy == "Greedy":
            scores = logits.sigmoid()
        else:
            scores = cat.pop[panels].float()
        if not scores.isfinite().all():
            raise ValueError("Score non fini")
        # argmax picks the first maximum in the deterministic panel, as in stable argsort.
        j = scores.masked_fill(~mask, -torch.inf).argmax(1)
        video = panels[rows, j]
        mask[rows, j] = False
        watch = e2.judge(state, video[:, None]).squeeze(1)
        if policy == "E7":
            penalty = pen[rows, j]
        else:
            # Diagnostics cannot change the selected action or the judge feedback.
            penalty = e7.ahsa(state, video[:, None], z, e[rows, j][:, None], logits[rows, j][:, None])[1][
                :, 0
            ]
        duration = torch.tensor(
            [cat.items[i - 1]["duration_ms"] for i in video.tolist()], dtype=torch.float64
        )
        dt = duration / 1000 * watch.double() + gap
        repeat = recent_root(cat.roots, state, video)
        for key, value in zip(FIELDS, (video - 1, watch, dt, penalty, repeat), strict=True):
            logs[key].append(value)
        hist = torch.cat((hist[:, 1:], video[:, None]), 1)
        feedback = torch.cat((feedback[:, 1:], watch[:, None]), 1)
        elapsed = torch.cat((elapsed[:, 1:] + dt[:, None], dt[:, None]), 1) * (hist > 0)
    out = {key: torch.stack(values, 1).numpy() for key, values in logs.items()}
    for key in ("normalized", "ahsa_f"):
        if not ((out[key] >= 0) & (out[key] <= 1)).all():
            raise ValueError("Prédiction hors bornes")
    return out


def run(runs: list[str], output: str) -> None:
    """Run the three paired experiments. Refuse to overwrite any previous output."""
    dest = folder(output, "contextual")
    if dest.exists():
        raise FileExistsError(dest)
    started = time.perf_counter()
    cfg = config("evaluation")
    manifests = [engine(True, rid)[1] for rid in runs]
    groups = plan(manifests)
    if (
        not manifests
        or list(groups) != cfg["seeds"]
        or cfg["seeds"] != [42, 73, 101]
        or cfg["horizon"] != 20
        or cfg["catalogue"] != 128
        or any(set(g) != set(POLICIES) or shared_encoder(True, g) is None for g in groups.values())
        or any(
            not m["config"].get("stream")
            or m["config"]["short"] != 20
            or m["config"]["long"] != 100
            or m["mode"] != "real"
            for m in manifests
        )
    ):
        raise ValueError("Trois paires complètes et compatibles requises")
    cat = catalogue(True)
    users, warm = profiles(manifests)
    torch.set_num_threads(2)
    here = Path(__file__).resolve()
    sources = [
        here,
        here.with_name("validation.py"),
        here.parent.parent / "bridge.py",
        *sorted((here.parent.parent / "models").glob("*.py")),
    ]
    protocol = dict(
        mode="real",
        simulator="contextual",
        feedback="predicted",
        profile_ids="Big val",
        warm_history="last_train_session_tail_20",
        scenarios=SCENARIOS,
        policies=POLICIES,
        reference="E2",
        seeds=list(groups),
        pairs=groups,
        judge="E2 of matching seed",
        diagnostic="E7 F, same seed",
        window_seconds=WINDOW,
        horizon=cfg["horizon"],
        catalogue=cfg["catalogue"],
        gap_seconds=cfg["gap_seconds"],
        bootstrap=cfg["bootstrap"],
        users=len(users),
        train_catalogue=len(cat.available),
        batch=BATCH,
        threads=torch.get_num_threads(),
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            duckdb=duckdb.__version__,
        ),
        code={f.name: digest(f) for f in sources},
        checkpoints={m["run_id"]: m["best_sha256"] for m in manifests},
        **{
            k: manifests[0][k]
            for k in ("code_hash", "config_hash", "feature_hash", "split_hash", "data_hash")
        },
    )
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "protocol.json", protocol)
    np.savez_compressed(dest / "profiles.npz", users=users, **warm)
    checksums = {k: digest(dest / k) for k in ("profiles.npz", "protocol.json")}
    for seed, group in groups.items():
        e2, e7 = (engine(True, group[k])[0] for k in ("E2", "E7"))
        panels = torch.tensor([support(True, int(u), "contextual", seed) for u in users])
        if panels.shape != (len(users), cfg["catalogue"]) or not (cat.pop[panels] > 0).all():
            raise ValueError("Panneaux incompatibles")
        for scenario in SCENARIOS:
            inputs = initial(warm, scenario)
            for policy in POLICIES:
                chunks = []
                for i in range(0, len(users), BATCH):
                    if (dest / "cancel.flag").exists():
                        raise SystemExit(2)
                    part = slice(i, i + BATCH)
                    chunks.append(
                        rollout(
                            cat,
                            e2,
                            e7,
                            policy,
                            panels[part],
                            {k: v[part] for k, v in inputs.items()},
                            cfg["horizon"],
                            cfg["gap_seconds"],
                        )
                    )
                    if i % (BATCH * 10) == 0 or i + BATCH >= len(users):
                        save(
                            dest / "progress.json",
                            dict(
                                seed=seed,
                                scenario=scenario,
                                policy=policy,
                                completed=min(i + BATCH, len(users)),
                                users=len(users),
                            ),
                        )
                file = dest / f"{seed}-{scenario}-{policy}.npz"
                np.savez_compressed(
                    file,
                    panels=panels.numpy() - 1,
                    **{k: np.concatenate([x[k] for x in chunks]) for k in FIELDS},
                )
                checksums[file.name] = digest(file)
                print(
                    seed,
                    scenario,
                    policy,
                    len(users),
                    round(time.perf_counter() - started, 1),
                    "s",
                    flush=True,
                )
    save(
        dest / "manifest.json",
        dict(
            protocol_hash=fingerprint(protocol),
            checksums=checksums,
            seconds=time.perf_counter() - started,
            decisions=len(users) * cfg["horizon"] * len(groups) * len(POLICIES) * len(SCENARIOS),
        ),
    )
