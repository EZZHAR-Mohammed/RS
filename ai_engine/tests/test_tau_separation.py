"""Synthetic checks of the nested decomposition, train-only controls and disjoint Q probe."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ai_engine.rec_lab.models.saturation import AHSA
from scripts import replicate_half_exposure as half
from scripts import review_tau_separation as review
from scripts import tau_v2_separation as probe


def test_variance_profile_nested_in_category():
    # Category means 4 and 10, user means 2,6,8,12. Deviations within cell are +/-1.
    moments = torch.zeros((2, 2, 5), dtype=torch.float64)
    x = torch.tensor([[2.0, 8.0], [6.0, 12.0]])
    moments[:, :, 0] = 2
    for i in (1, 3):
        moments[:, :, i] = 2 * x
        moments[:, :, i + 1] = 2 * x.square() + 2
    result = review.variance(probe.collapse(moments), 3)
    assert result["variance"] == 14
    np.testing.assert_allclose(
        [result[k] for k in ("categories", "profiles_in_category", "states_in_profile_category")],
        [9 / 14, 4 / 14, 1 / 14],
    )


def test_matched_permutation_no_self_and_no_missing_history():
    count = torch.tensor([[0, 1, 2, 0], [0, 2, 0, 0], [0, 3, 0, 1], [0, 0, 0, 1]])
    sums = count.double() * torch.arange(4, dtype=torch.float64)[:, None]
    mu, total, valid, subject, other = probe.offsets(count, sums)
    assert total.tolist() == [0, 6, 2, 2]
    assert mu[1].item() == pytest.approx(8 / 6)
    assert not valid[:, 2].any()
    assert not other[~valid].any() and not subject[~valid].any()
    torch.testing.assert_close(subject.sort(dim=0).values, other.sort(dim=0).values)
    assert (subject[valid] != other[valid]).all()
    torch.testing.assert_close(probe.offsets(count, sums)[-1], other)


def test_matched_baseline_and_symmetric_offsets():
    mu = torch.tensor([-10.0, 3.0, 4.0, 11.0])
    a = probe.arms(mu + 0.7, mu, mu * 0, mu * 0)
    assert torch.all((a >= 15) & (a <= 3600))
    assert (a[:, 2:3] == a[:, 5:]).all()
    torch.testing.assert_close(a[:, 3].log() + a[:, 4].log(), 2 * a[:, 2].log())
    torch.testing.assert_close(
        a[:, 2], torch.tensor([30.0, 30.0, torch.exp(torch.tensor(4.0)).item(), 1800.0])
    )


@pytest.mark.parametrize("n", [5, 84, 137, 192])
@torch.inference_mode()
def test_batch_equivalence_and_missing_profiles(n):
    nodes = torch.tensor([[[0], [0], [0]], [[1], [2], [0]], [[1], [0], [0]]])
    cat = SimpleNamespace(
        names=["pad", "topic", "leaf"],
        parents=torch.tensor([[0, 0], [1, 0], [1, 2]]),
        nodes=nodes,
        weights=(nodes > 0).float(),
    )
    cfg = dict(tau=180, tau_min=15, tau_max=3600, d=2, short=20)
    with torch.random.fork_rng():
        torch.manual_seed(9)
        head = probe.rec.trial.Trial(AHSA(cat, cfg, "E7"), "v2")
        z, e, h = torch.randn(n, 2), torch.randn(n, 1, 2), torch.randn(n, 1)
    ids = torch.ones(n, 1, dtype=torch.long)
    hist = torch.full((n, 20), 2, dtype=torch.long)
    hist[0] = 0
    hist[1, -1] = 1
    elapsed = torch.arange(20, 0, -1).expand(n, -1).float() * 31
    s = dict(action=ids[:, 0], hist=hist, elapsed=elapsed, y=torch.zeros(n))
    mask = probe.rec.prior.active_nodes(nodes, hist, 3)
    x = probe.raw(head, z)[mask]
    t = probe.arms(x, torch.zeros_like(x), x * 0, x * 0)
    pred, delay, _, _ = probe.predict(head, (s, ids, z, e, h), mask, t)
    assert (pred[:, 2:3] == pred[:, 5:]).all()
    assert delay[0].isinf() and (delay[1:] == 31).all()
    torch.testing.assert_close(pred[:, 0], head(s, ids, z, e, h)[0][:, 0], rtol=0, atol=2e-7)


def test_q_probe_disjoint_from_pilot():
    users = np.arange(6884)
    pilot = users[half.p.select(users)]
    chosen = half.select(users, pilot)
    assert len(np.unique(chosen)) == 768 and np.intersect1d(pilot, chosen).size == 0
    np.testing.assert_array_equal(half.select(users, pilot), chosen)
    with pytest.raises(ValueError):
        half.select(users, pilot[::-1])
