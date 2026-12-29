"""Synthetic checks. No saved data, checkpoints, database, training or replay required."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ai_engine.rec_lab.models.saturation import AHSA
from scripts import exposure_lags, exposure_levels, exposure_tau, exposure_train
from scripts.review_exposure import decay_only


def test_weight_decay_illustration_in_log_space():
    np.testing.assert_allclose(decay_only(10, 180.0, 0.001, 0), [180, 180])
    log_scale = np.log(180.0)
    expected = []
    for lr in (0.001, 0.00095):
        for _ in range(50):
            log_scale -= lr * 0.01 * log_scale
        expected.append(np.exp(log_scale))
    np.testing.assert_allclose(decay_only(50, 180.0, 0.001, 0.01), expected)


def test_exact_attribution_averages_six_orders_with_interactions():
    x = np.random.default_rng(42).random((3, 5, 8))
    terms = np.zeros((3, 5, 3))
    for order in itertools.permutations(range(3)):
        mask = 0
        for i in order:
            new = mask | (1 << i)
            terms[..., i] += (x[..., new] - x[..., mask]) / 6
            mask = new
    actual = exposure_levels.shapley(x)
    np.testing.assert_allclose(actual, terms, rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual.sum(-1), x[..., 7] - x[..., 0], rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        exposure_levels.shapley(x[..., :7])


def test_conservative_direction_matches_finite_difference_and_ignores_constant():
    q = torch.tensor([[3.0, 1.0, 2.0], [1.0, 3.0, 4.0]], dtype=torch.float64)
    feature = torch.tensor([[0.5, 0.1, 0.3], [0.2, 0.8, 0.1]], dtype=q.dtype)
    cost, d = exposure_train.conservative(q, feature, 0.5)
    eps = 1e-5

    def f(t):
        scores = q + t * feature
        return -0.5 * scores.log_softmax(1)[:, 0]

    torch.testing.assert_close(f(0), cost)
    torch.testing.assert_close((f(eps) - f(-eps)) / (2 * eps), d)
    assert d[0] < 0 < d[1]
    torch.testing.assert_close(exposure_train.conservative(q, torch.ones_like(q), 0.5)[1], d * 0)


def test_multiple_labels_unknown_support_and_alternation():
    roots = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    got = exposure_levels.root_hits(roots, torch.tensor([1, 4]), torch.tensor([[2, 3, 4], [1, 2, 3]]))
    assert got.tolist() == [[0, 1, -1], [-1, -1, -1]]
    video = np.array([[0, 1, 0, 1], [3, 3, 0, 2]])
    np.testing.assert_equal(exposure_lags.lagged(roots.numpy(), video, 1), [0.0, 1.0])
    np.testing.assert_equal(exposure_lags.lagged(roots.numpy(), video, 2), [1.0, np.nan])
    with pytest.raises(ValueError):
        exposure_lags.lagged(roots.numpy(), video, 0)


def test_tau_counts_only_unique_known_active_nodes_and_handles_empty_history():
    nodes = torch.tensor([[[0, 0]], [[2, 3]], [[2, 0]], [[1, 0]]])
    past = torch.tensor([[0, 1, 2], [0, 0, 0], [0, 3, 3]])
    mask = exposure_tau.active_nodes(nodes, past, 4)
    assert mask.int().tolist() == [[0, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]]
    tau = torch.tensor([[15.0, 15.0, 15.000001, 3600.0], [15.0] * 4, [15.0] * 4])
    assert exposure_tau.tally(tau, mask).tolist() == [3, 2, 1, 2, 1]
    tau[2, 1] = float("nan")
    with pytest.raises(ValueError):
        exposure_tau.tally(tau, mask)


@torch.inference_mode()
def test_latest_only_does_not_remove_older_exposures_or_change_diagnostic():
    nodes = torch.zeros(3, 3, 1, dtype=torch.long)
    nodes[1, 0, 0], nodes[2, 0, 0] = 1, 2
    cat = SimpleNamespace(nodes=nodes, weights=(nodes > 0).float(), names=[(), (1,), (2,)])
    cfg = dict(d=2, tau=20.0, short=3, tau_min=15, tau_max=3600)
    head = AHSA(cat, cfg, "E5")
    net = SimpleNamespace(encoder=None, critic=None, ahsa=head)
    s = dict(hist=torch.tensor([[0, 1, 2]]), elapsed=torch.tensor([[0.0, 10.0, 2.0]]))
    args = (s, torch.tensor([[1, 2]]), torch.zeros(1, 2), torch.zeros(1, 2, 2), torch.zeros(1, 2))
    _, pen, pre, *_ = head(*args)
    _, f, x = exposure_lags.SkipLatest(net).ahsa(*args)
    torch.testing.assert_close(pen, f)
    assert pre[0, 1, 0] > 0 and x[0, 1, 0] == 0
    assert x[0, 0, 0] == pre[0, 0, 0] > 0
    assert s["hist"].tolist() == [[0, 1, 2]]
    assert s["elapsed"].tolist() == [[0.0, 10.0, 2.0]]


@pytest.mark.parametrize("module", [exposure_levels, exposure_train, exposure_lags, exposure_tau])
def test_existing_output_is_never_modified(module, tmp_path):
    marker = tmp_path / "original"
    marker.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        module.run(tmp_path)
    assert marker.read_bytes() == b"keep"
