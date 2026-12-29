"""Synthetic checks only. No access to held-out labels."""

import json

import pytest

from backend.app import artifacts
from scripts.review_final import session_checks


def test_final_view_does_not_authorize_access_to_raw_exports(monkeypatch, tmp_path):
    monkeypatch.setattr(artifacts, "ART", tmp_path)
    monkeypatch.setattr(artifacts, "MODE", "real")
    monkeypatch.setattr(artifacts, "FINAL_REPORT", True)
    monkeypatch.setattr(artifacts, "REPLAY", False)
    meta = dict(mode="real", simulator="static_replay")
    for kind, name in (("exports", "sample"), ("replays", "another")):
        path = tmp_path / kind / name
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps(meta))
    monkeypatch.setattr(artifacts, "checksum", lambda *_: pytest.fail("Private file opened"))
    assert artifacts.evaluation_rows("sample") == []
    monkeypatch.setattr(artifacts, "read", lambda *_: pytest.fail("Wrong report"))
    assert artifacts.replay_summaries() == []


def example():
    return [
        dict(
            video_id=i,
            source="observed",
            judge_run=None,
            candidates=4 - i,
            step=i,
            watch_ratio=1.5,
            normalized=0.5,
            category_paths=paths,
        )
        for i, paths in enumerate(([["a"], ["b"]], [["b"]], []), start=1)
    ]


def test_independent_audit():
    known = {}
    rows = example()
    assert session_checks(rows, (1, 2, 3), 3, known) == dict(watch_raw=1.5, ILD=0.5, repeat_level_1=1)
    rows[0]["watch_ratio"] = 0.5
    with pytest.raises(ValueError):
        session_checks(rows, (1, 2, 3), 3, known)


@pytest.mark.parametrize(
    "change",
    [
        {"video_id": 1},
        {"video_id": 4},
        {"step": 4},
        {"source": "predicted"},
        {"normalized": 5},
        {"watch_ratio": float("nan")},
        {"judge_run": "fake"},
        {"candidates": 3},
    ],
)
def test_detect_bad_decision(change):
    rows = example()
    rows[1].update(change)
    with pytest.raises(ValueError):
        session_checks(rows, (1, 2, 3), 3, {})
