"""The frozen branch uses invented IDs and metadata only. No real replay is opened."""

import duckdb
import pytest
from fastapi import HTTPException

from ai_engine.rec_lab.evaluation import protocol
from backend.app import artifacts, dataset, replay, simulation


def test_no_real_replay_report_without_opt_in(monkeypatch):
    monkeypatch.setattr(artifacts, "REPLAY", False)
    monkeypatch.setattr(artifacts, "MODE", "real")
    assert artifacts.replay_summaries() == []


def test_colab_contextual_judge_is_shared_and_seed_matched():
    names = ["colab-full-E2-73", "colab-full-E7-73"]
    ready = [
        dict(model=m, id=rid, provider="Colab", ready=True, seed=73)
        for m, rid in zip(("E2", "E7"), names, strict=True)
    ]
    assert simulation.contextual_judge(names, 73, ready) == names[0]
    assert simulation.contextual_judge(["popularity"], 73, ready, "colab") == names[0]
    assert simulation.contextual_judge(["greedy:" + names[0], names[1]], 73, ready) == names[0]
    assert simulation.contextual_judge(["pilot-E2-42"], 42, ready) is None
    extra = [dict(model=k, id=f"colab-full-{k}-73", provider="Colab", ready=True, seed=73)
             for k in ("E3","E6","E8")]
    assert simulation.contextual_judge([x["id"] for x in extra], 73, ready+extra) == names[0]
    with pytest.raises(HTTPException):
        simulation.contextual_judge(["colab-full-E8-42"], 73, ready+extra)
    for choices, seed in [(names, 42), ([names[0], "pilot-E7-73"], 73), (["greedy:" + names[1]], 73)]:
        with pytest.raises(HTTPException) as err:
            simulation.contextual_judge(choices, seed, ready)
        assert err.value.status_code == 422


@pytest.fixture
def panel(monkeypatch):
    seeds = [42, 73, 101]
    pairs = {str(s): {m: f"example-{m}-{s}" for m in ("E2", "E7")} for s in seeds}
    mask = {8: tuple(range(25)), 2: tuple(range(20))}
    weights = {rid: f"hash-{rid}" for pair in pairs.values() for rid in pair.values()}
    lock = dict(
        support={"rules": dict(seeds=seeds, horizon=20, expected_profiles=2)},
        split_hash="split",
        feature_hash="features",
        paired=pairs,
        checkpoints=weights,
    )
    manifests = {
        rid: dict(
            model=m,
            seed=int(seed),
            config={"stream": True},
            split_hash="split",
            feature_hash="features",
            best_sha256=weights[rid],
        )
        for seed, group in pairs.items()
        for m, rid in group.items()
    }
    monkeypatch.setattr(protocol, "checked", lambda: (lock, mask))
    monkeypatch.setattr(replay, "manifest", manifests.__getitem__)
    monkeypatch.setattr(replay, "REAL", True)
    monkeypatch.setattr(replay, "REPLAY", True)
    return lock, manifests


def test_opt_in_and_lock_required(panel, monkeypatch):
    monkeypatch.setattr(replay, "REPLAY", False)
    monkeypatch.setattr(protocol, "checked", lambda: pytest.fail("read without opt-in"))
    assert replay.panel() is None
    monkeypatch.setattr(replay, "REPLAY", True)

    def closed():
        raise ValueError("no lock")

    monkeypatch.setattr(protocol, "checked", closed)
    with pytest.raises(HTTPException) as err:
        replay.require()
    assert err.value.status_code == 403


@pytest.mark.parametrize("action", ["run", "step", "worker"])
def test_recheck_before_any_advance(action, panel, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.setattr(simulation, "REAL", True)
    row = dict(mode="replay", kuai_user_ref=2, seed=42, horizon=20, config={"models": ["example-E7-42"]})
    monkeypatch.setattr(simulation, "load", lambda *args: row)
    monkeypatch.setattr(simulation, "engine", SimpleNamespace(begin=nullcontext))
    replay.validate(2, 42, row["config"]["models"], 20)
    panel[1]["example-E7-42"]["best_sha256"] = "changed-since-creation"
    with pytest.raises(HTTPException) as err:
        if action == "run":
            simulation.status(None, "id", 1, "active", "running")
        else:
            simulation.advance("id", 1, action == "worker")
    assert err.value.status_code == 403


def test_only_paired_policies(panel):
    lock, manifests = panel
    assert replay.require()[0] == dict(paired=lock["paired"], horizon=20)
    for seed, pair in lock["paired"].items():
        replay.validate(2, int(seed), [pair["E2"], pair["E7"], "popularity", "greedy:" + pair["E2"]], 20)
    manifests["example-E2-42"]["best_sha256"] = "changed"
    assert replay.panel() is None
    lock["paired"].pop("42")
    assert replay.panel() is None


@pytest.mark.parametrize(
    "uid,seed,models,horizon",
    [
        (1, 42, ["popularity"], 20),
        (2, 2026, ["popularity"], 20),
        (2, 42, ["popularity"], 19),
        (2, 42, ["example-E2-42", "example-E7-73"], 20),
        (2, 42, ["greedy:example-E7-42"], 20),
        (2, 42, ["popularity", "popularity"], 20),
    ],
)
def test_refuse_out_of_scope(panel, uid, seed, models, horizon):
    with pytest.raises(HTTPException) as err:
        replay.validate(uid, seed, models, horizon)
    assert err.value.status_code == 422


def test_frozen_profiles_have_exact_counts(panel, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "REAL", True)
    monkeypatch.setattr(dataset, "DATA", tmp_path)
    (tmp_path / "split_manifest.json").write_text("{}")
    with duckdb.connect() as db:
        db.sql(
            "select * from (values (1,10,50),(2,19,67),(8,28,35)) t(user_id,n,replay_n)"
        ).write_parquet(str(tmp_path / "users.parquet"))

    def page(cursor):
        return dataset.users(frozen=True, cursor=cursor, limit=1)

    assert page(0) == dict(items=[dict(user_id=2, n=19, replay_n=20)], next_cursor=1)
    assert page(1) == dict(items=[dict(user_id=8, n=28, replay_n=25)], next_cursor=None)
    assert page(2) == dict(items=[], next_cursor=None)
    replay.require()[1][9] = tuple(range(30))
    panel[0]["support"]["rules"]["expected_profiles"] = 3
    with pytest.raises(HTTPException) as err:
        page(2)
    assert err.value.status_code == 503
