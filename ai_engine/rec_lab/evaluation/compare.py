import csv
import json
import time
from collections.abc import Iterator
from pathlib import Path

import duckdb

from ..bridge import engine, support
from ..common import config, fingerprint, folder, read, root, save
from ..data.acquire import digest
from ..simulator.environment import Research
from .metrics import ci, session
from .protocol import checked
from .validation import historical


def supported_series(rows: dict, reference: dict, *, include_delta: bool) -> Iterator[tuple[str, list]]:
    """Each absolute series has its own support. A difference uses the paired intersection."""
    for metric in sorted({k for row in rows.values() for k in row}):
        yield metric, [row[metric] for row in rows.values() if metric in row]
        if include_delta:
            pairs = [
                row[metric] - reference[u][metric]
                for u, row in rows.items()
                if metric in row and metric in reference[u]
            ]
            if pairs:
                yield "delta_" + metric, pairs


def evaluate(real: bool, runs: list[str], output: str) -> None:
    path = folder(output, "exports")
    if path.exists():
        raise FileExistsError("Export existant")
    cfg = config("evaluation")
    manifests = [engine(real, k)[1] for k in runs]
    if len({m["seed"] for m in manifests}) != 1:
        raise ValueError("Comparer les politiques à seed identique")
    seed = manifests[0]["seed"]
    protocol = root(real) / "frozen.json"
    if real and not protocol.is_file():
        raise ValueError("Replay final fermé. Utiliser validate pour le pilote sur la validation Big.")
    key = digest(protocol) if real else fingerprint(cfg)
    if real:
        lock, mask = checked()
        if sorted(runs) != sorted(lock["paired"].get(str(seed), {}).values()):
            raise ValueError("Paire E2 et E7 gelée requise")
        for m in manifests:
            if lock["checkpoints"].get(m["run_id"]) != m["best_sha256"]:
                raise ValueError("Modèle absent du protocole")
        if (
            digest(Path("docs/evaluation_protocol.md")) != lock["protocol_hash"]
            or cfg != lock["evaluation"]
        ):
            raise ValueError("Protocole modifié")
    if real:
        users = sorted(mask)
    else:
        with duckdb.connect(config={"threads": 1}) as db:
            users = [
                r[0]
                for r in db.execute(
                    "select user_id from read_parquet(?) where replay_n>=20 order by hash(user_id,2026) limit ?",
                    [str(root(real) / "users.parquet"), cfg["users"]],
                ).fetchall()
            ]
    names = {m["run_id"]: m["model"] for m in manifests}
    base = next((r for r in runs if names[r] == "E2"), runs[0])
    names.update({"popularity": "Popularity", "greedy:" + base: "Greedy"})
    summary = []
    records = {}
    profiles = {}
    measures = {}
    start = time.perf_counter()
    path.mkdir(exist_ok=False, parents=True)
    with (path / "traces.jsonl").open("x", encoding="utf8") as f:
        for user in users:
            if len(support(real, user, "replay", seed)) < cfg["horizon"]:
                if real:
                    raise ValueError("Profil gelé sans support suffisant")
                continue
            for rid in names:
                if (path / "cancel.flag").exists():
                    raise SystemExit(2)
                env = Research()
                env.reset(user, [], seed, cfg["horizon"], "replay", real)
                while True:
                    hist, row, done, _ = env.step(rid)
                    if row:
                        f.write(
                            json.dumps(dict(user_id=user, run_id=rid, seed=seed, step=len(hist), **row))
                            + "\n"
                        )
                    if done:
                        break
                assert len(hist) == cfg["horizon"]
                records.setdefault(rid, {})[user] = session(hist)
                profiles.setdefault(rid, set()).update(r["video_id"] for r in hist)
    if not records:
        raise ValueError("Aucun profil avec suffisamment de candidats admissibles")
    for rid, model in names.items():
        rows = records[rid]
        if rid in runs and not real:
            measures[rid] = historical(real, rid, "val")
        for field, series in supported_series(rows, records[base], include_delta=rid != base):
            mean, lo, hi = ci(series, 2026, cfg["bootstrap"])
            summary.append(
                dict(
                    model=model,
                    run_id=rid,
                    seed=seed,
                    mode=root(real).name,
                    metric=field,
                    value=mean,
                    n=len(series),
                    lower_ci=lo,
                    upper_ci=hi,
                    protocol_hash=key,
                )
            )
    if real:
        measures = read(folder(lock["validation"], "exports") / "validation.json")[str(seed)]
    save(path / "users.json", records)
    save(path / "validation.json", measures)
    with (path / "results.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    save(path / "results.json", summary)
    save(
        path / "manifest.json",
        dict(
            seed=seed,
            mode=root(real).name,
            protocol_hash=key,
            simulator="static_replay",
            users=list(records[base]),
            users_considered=users,
            reference=base,
            checkpoints={m["run_id"]: m["best_sha256"] for m in manifests},
            unique_items={k: len(v) for k, v in profiles.items()},
            support=lock["support"] if real else None,
            checksums={
                r: digest(path / r)
                for r in ["traces.jsonl", "validation.json", "users.json", "results.json", "results.csv"]
            },
            seconds=time.perf_counter() - start,
        ),
    )
    print(path, len(summary), "rows")
