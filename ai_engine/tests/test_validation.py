from pathlib import Path

import numpy as np
import pytest
import torch

from ai_engine.rec_lab import common
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.validation import by_user, historical, plan, summarize, validate
from ai_engine.rec_lab.training import engine


def test_resume_stream_mid_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ART", tmp_path)
    calls = 0
    objective = engine.objective

    def stop(stage, net, *args):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise InterruptedError
        return objective(stage, net, *args)

    with monkeypatch.context() as mp:
        mp.setattr(engine, "objective", stop)
        with pytest.raises(InterruptedError):
            engine.train(False, "E7", 73, "restart", preset="full")
    ck = torch.load(common.folder("restart") / "checkpoint_last.pt", weights_only=True)
    assert ck["partial"]["seen"] == 192
    engine.train(False, "E7", 73, "restart", True, "full")
    engine.train(False, "E7", 73, "complete", preset="full")
    a, b = [
        torch.load(common.folder(key) / "checkpoint_best.pt", weights_only=True)
        for key in ("restart", "complete")
    ]
    assert all(torch.equal(a[key], b[key]) for key in a)
    assert common.read(common.folder("restart") / "manifest.json")["train_n"] == 768
    from ai_engine.rec_lab.evaluation.validation import assess, validation_split

    m = common.read(common.folder("restart") / "manifest.json")
    val = validation_split(False, [m])
    assert val.data is None
    users, diagnostic, panels, sample = assess(False, "restart", val, 24, 73)
    assert len(users) == 8 and diagnostic["n"] == 96 and len(panels) == len(sample) == 64
    with pytest.raises(ValueError, match="Partitions"):
        validation_split(False, [dict(m, partitions={"val": {}})])


def test_macro_users_and_paired_bootstrap():
    rows = by_user(
        dict(
            user=np.array([1, 1, 1, 2]),
            rank=np.array([1, 1, 1, 21]),
            truth=np.zeros(4),
            pred=np.array([0.0, 0.0, 0.0, 1.0]),
        )
    )
    assert rows[1]["NDCG@5"] == 1 and rows[2]["Recall@20"] == 0
    assert rows[2]["RMSE"] == rows[2]["MAE"] == 1
    values = [row["MAE"] for row in rows.values()]
    result = summarize(np.array([values, values[::-1]]), 1000)
    assert result["lower_ci"] == result["upper_ci"] == result["value"] == 0.5
    assert result["n"] == 2 and result["seed_std"] == 0
    assert summarize(np.array([values]), 100)["seed_std"] is None


def test_guard_partitions_and_budgets():
    with pytest.raises(ValueError, match="validation Big"):
        historical(True, "absent", "test")
    ref = dict(
        config={"batch": 64},
        code_hash="a",
        split_hash="b",
        feature_hash="c",
        model="E2",
        seed=42,
        train_n=8,
        val_n=2,
        run_id="cql",
    )
    other = dict(ref, model="E7", run_id="ahsa")
    assert plan([ref, other])[42]["Greedy"] == "greedy:cql"
    for invalid in [
        ref,
        dict(other, seed=73),
        dict(other, val_n=3),
        dict(other, split_hash="d"),
        dict(other, config={"batch": 16}),
    ]:
        with pytest.raises(ValueError):
            plan([ref, invalid])


def test_resume_and_validation_are_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ART", tmp_path)
    objective = engine.objective

    def interrupt(stage, net, *args):
        if stage == "judge" and not net.judge.training:
            raise InterruptedError
        return objective(stage, net, *args)

    with monkeypatch.context() as mp:
        mp.setattr(engine, "objective", interrupt)
        with pytest.raises(InterruptedError):
            engine.train(False, "E2", 42, "resumed")
    run = common.folder("resumed")
    before = digest(run / "config.yaml")
    with pytest.raises(ValueError, match="Reprise incompatible"):
        engine.train(False, "E2", 42, "resumed", True, "ahsa_cql")
    assert before == digest(run / "config.yaml")
    engine.train(False, "E2", 42, "resumed", True)
    engine.train(False, "E2", 42, "reference")
    assert len((run / "logs.jsonl").read_text().splitlines()) == 6
    assert len(list(run.glob("interrupted-*.jsonl"))) == 1

    def weights(folder: Path):
        return torch.load(folder / "checkpoint_best.pt", weights_only=True)

    expected = weights(common.folder("reference"))
    actual = weights(run)
    assert actual.keys() == expected.keys()
    assert all(torch.equal(tensor, expected[k]) for k, tensor in actual.items())

    # Validation must work with both replay and historical test completely unavailable.
    original = common.root
    directory = tmp_path / "fixture"
    directory.mkdir()
    from shutil import copy2, copytree

    for name in ("split_manifest.json", "feature_manifest.json", "items.parquet", "text.npy"):
        copy2(original(False) / name, directory / name)
    copytree(original(False) / "transitions" / "val", directory / "transitions" / "val")
    from ai_engine.rec_lab.evaluation import validation

    monkeypatch.setattr(validation, "root", lambda real: directory)
    for output in ("a", "b"):
        validate(False, ["resumed"], output)
    a, b = [common.folder(key, "exports") for key in ("a", "b")]
    meta = common.read(a / "manifest.json")
    assert meta["checksums"] == common.read(b / "manifest.json")["checksums"]
    assert all(digest(a / file) == checksum for file, checksum in meta["checksums"].items())
    assert meta["split"] == "val" and meta["protocol"]["candidates"] == 24
    assert {r["model"] for r in common.read(a / "aggregate.json")} == {"E2", "Greedy", "Popularity"}
    with pytest.raises(FileExistsError):
        validate(False, ["resumed"], "a")
