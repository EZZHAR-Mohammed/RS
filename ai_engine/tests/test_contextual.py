"""Offline checks for contextual rollouts and independent metrics, without reading Small."""

import numpy as np
import pytest
import torch

from ai_engine.rec_lab import bridge
from ai_engine.rec_lab.common import fingerprint
from ai_engine.rec_lab.evaluation.context_contract import protocol_hash
from ai_engine.rec_lab.evaluation.context_summary import check_trace, paired, session_metrics
from ai_engine.rec_lab.evaluation.contextual import initial, recent_root, rollout
from ai_engine.rec_lab.evaluation.metrics import session


def test_context_protocol_roundtrip_integer_seed_order():
    import json

    original = {"seeds": [42, 73, 101], "pairs": {s: {"E2": f"E2-{s}"} for s in [42, 73, 101]}}
    parsed = json.loads(json.dumps(original))
    assert protocol_hash(parsed) == fingerprint(original)
    parsed["pairs"]["73"]["E2"] = "other"
    assert protocol_hash(parsed) != fingerprint(original)
    parsed["pairs"]["073"] = parsed["pairs"].pop("73")
    with pytest.raises(ValueError):
        protocol_hash(parsed)


def test_repeat_is_pre_action_at_sixty_seconds_and_unknown_is_missing():
    roots = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    s = dict(
        hist=torch.tensor([[0, 1], [0, 1], [2, 1], [0, 0], [1, 2]]),
        elapsed=torch.tensor([[0, 60], [0, 60.1], [20, 10], [0, 0], [9, 4]]),
    )
    assert recent_root(roots, s, torch.tensor([3, 1, 2, 2, 0])).tolist() == [1, 0, 1, -1, -1]


def test_metrics_against_reference_multilabel_and_missing():
    labels = [[], [["a", "x"], ["b"]], [["a", "y"]], [], [["b"]]]
    nodes = np.zeros((5, 3, 2), int)
    nodes[1, :2] = [[1, 2], [3, 0]]
    nodes[2, :2] = [[1, 0], [4, 0]]
    nodes[4, 0, 0] = 2
    roots = np.array([[0, 0], [1, 1], [1, 0], [0, 0], [0, 1]])
    traces = dict(
        video_id=np.array([[0, 1, 2, 3]]),
        normalized=np.full((1, 4), 0.25),
        elapsed_seconds=np.full((1, 4), 4.0),
        ahsa_f=np.zeros((1, 4)),
        recent_root=np.array([[-1, 1, -1, 0]]),
    )
    got = session_metrics(nodes, roots, traces)
    expected = session(
        [
            dict(
                video_id=i, normalized=0.25, watch_ratio=None, latency_ms=0, category_paths=labels[i + 1]
            )
            for i in range(4)
        ]
    )
    for k in (
        "ILD",
        "entropy_bits",
        "repeat_level_1",
        "repeat_level_2",
        "watch_normalized",
        "item_repeat",
    ):
        assert got[k].item() == pytest.approx(expected[k])
    assert np.isnan(got["repeat_level_3"].item())
    assert got["recent_root"].item() == 0.5
    assert got["known_pairs"].item() == 3
    assert got["ahsa_f"].item() == 0


def test_paired_support_does_not_impute_missing():
    stats = paired(np.array([[1, np.nan, 2], [2, 99, 1], [3, 99, 0]]), 1000)
    assert stats["n"] == 2 and stats["value"] == 1.5
    assert stats["by_seed"] == [1.5] * 3
    assert paired(np.full((3, 4), np.nan), 100)["value"] is None


@pytest.mark.parametrize("policy", ["E2", "E7", "Greedy", "Popularity"])
def test_batched_policy_matches_simulator(policy, monkeypatch):
    from copy import deepcopy

    def forbidden(*args, **kwargs):
        raise AssertionError("No replay allowed")

    monkeypatch.setattr(bridge, "observed", forbidden)
    cat = bridge.catalogue(False)
    e2 = bridge.engine(False, "demo-cql")[0]
    e7 = deepcopy(bridge.engine(False, "demo-ahsa")[0])
    e7.encoder = e2.encoder
    e7.judge = e2.judge
    monkeypatch.setattr(
        bridge,
        "engine",
        lambda real, rid: (e7, dict(model="E7")) if rid == "demo-ahsa" else (e2, dict(model="E2")),
    )
    panels = torch.tensor([bridge.support(False, u, "contextual", 42) for u in [1, 2]])
    data = dict(
        hist=np.zeros((2, 100), dtype=np.int64),
        feedback=np.zeros((2, 100), dtype=np.float32),
        elapsed=np.zeros((2, 100), dtype=float),
    )
    start = initial(data, "cold")
    out = rollout(cat, e2, e7, policy, panels, start, 6, 2)
    again = rollout(cat, e2, e7, policy, panels, start, 6, 2)
    for k, values in out.items():
        np.testing.assert_array_equal(values, again[k])
    rid = dict(Popularity="popularity", E7="demo-ahsa", E2="demo-cql", Greedy="greedy:demo-cql")[policy]
    hist = []
    for j in range(6):
        row = bridge.decide(False, rid, 1, hist, 42, "contextual", judge_run="demo-cql")
        assert row["video_id"] == out["video_id"][0, j]
        assert row["normalized"] == pytest.approx(out["normalized"][0, j], abs=1e-5)
        if policy == "E7":
            assert row["saturation"] == pytest.approx(out["ahsa_f"][0, j], abs=1e-5)
        hist.append(row)
    assert np.all(out["ahsa_f"][:, 0] == 0)
    duration = np.array([(x["duration_ms"] or 0) / 1000 for x in cat.items])
    check_trace(out, panels.numpy() - 1, data["hist"], duration, 2)
    data["hist"][:, -1] = out["video_id"][:, 0] + 1
    data["elapsed"][:, -1] = 5
    warm = rollout(cat, e2, e7, policy, panels, initial(data, "warm"), 6, 2)
    check_trace(warm, panels.numpy() - 1, data["hist"], duration, 2)
    with pytest.raises(ValueError):
        check_trace(out, panels.numpy() - 1, data["hist"], duration, 2)
    with pytest.raises(ValueError):
        rollout(cat, e2, e7, policy, panels[:, :5], start, 6, 2)
