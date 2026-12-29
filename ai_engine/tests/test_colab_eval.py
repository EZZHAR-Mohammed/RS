"""No private input, GPU or training required."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ai_engine.rec_lab import common
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import validation as v
from scripts.import_colab import publish, unpack
from scripts.judge_support import profile_errors


def test_catalogue_errors_exclude_unsupported_profiles():
    users = np.array([8, 8, 3, 2, 3])
    errors = np.array([[0.0, 0.2], [0.4, 0.2], [0.1, 0.8], [1, 0.2], [0.2, 0]])
    result = profile_errors(users, errors, users != 2)
    np.testing.assert_allclose(result, [[0.15, 0.2], [0.4, 0.2]])
    assert profile_errors(users, errors, users < 0).shape == (2, 0)


def test_unknown_zip_rejected_before_extraction(tmp_path):
    bad = tmp_path / "unknown.zip"
    bad.write_bytes(b"not the audited archive")
    with pytest.raises(ValueError, match="Archive"):
        unpack(bad, tmp_path / "not-created", [])
    assert not (tmp_path / "not-created").exists()


def test_import_idempotent_conflict_preflight(tmp_path):
    runs, stage = tmp_path / "runs", tmp_path / "stage"
    runs.mkdir()

    def prepare():
        for name in ("one", "two"):
            common.save(stage / name / "manifest.json", dict(name=name))

    prepare()
    common.save(runs / "two/manifest.json", dict(name="user"))
    with pytest.raises(FileExistsError):
        publish(stage, runs, ["one", "two"])
    assert not (runs / "one").exists()
    assert common.read(runs / "two/manifest.json")["name"] == "user"
    publish(stage, runs, ["one"])
    first = digest(runs / "one/manifest.json")
    prepare()
    publish(stage, runs, ["one"])
    assert first == digest(runs / "one/manifest.json")


def test_shared_validation_matches_four_independent_scores(tmp_path: Path, monkeypatch):
    # Construct a pair from fixture weights without modifying the cached networks.
    from copy import deepcopy

    samples = {
        key: deepcopy(v.engine(False, run)[0]) for key, run in (("E2", "demo-cql"), ("E7", "demo-ahsa"))
    }
    e2, e7 = samples.values()
    e2.encoder = deepcopy(e7.encoder)
    e2.judge = deepcopy(e7.judge)
    val = v.validation_split(False, [v.engine(False, "demo-ahsa")[1]])
    monkeypatch.setattr(v, "engine", lambda real, rid: (samples[rid], dict(model=rid)))
    group = dict(E2="E2", E7="E7", Greedy="greedy:E2", Popularity="popularity")
    assert v.shared_encoder(False, group) is e2
    a, b = io.StringIO(), io.StringIO()
    grouped = dict(v.assess_group(False, group, val, 24, 42, a, tmp_path))
    for key, rid in group.items():
        assert grouped[key] == v.assess(False, rid, val, 24, 42, b)
    assert list(map(json.loads, a.getvalue().splitlines())) == list(
        map(json.loads, b.getvalue().splitlines())
    )
    with torch.no_grad():
        next(e2.judge.parameters()).add_(1)
    assert v.shared_encoder(False, group) is None
