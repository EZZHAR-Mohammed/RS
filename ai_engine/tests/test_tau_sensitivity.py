"""Synthetic checks of the frozen-time probe. No data files or optimization."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ai_engine.rec_lab.models.encoder import Interest
from ai_engine.rec_lab.models.saturation import AHSA
from scripts import review_tau_sensitivity as audit
from scripts import tau_offset_sources, tau_sensitivity


def fixture():
    nodes = torch.tensor(
        [
            [[0, 0], [0, 0], [0, 0]],
            [[1, 2], [3, 0], [0, 0]],
            [[1, 0], [3, 0], [0, 0]],
            [[2, 0], [0, 0], [0, 0]],
        ]
    )
    weights = (nodes != 0).float()
    weights /= weights.sum(-1, keepdim=True).clamp_min(1)
    cat = SimpleNamespace(
        nodes=nodes,
        names=["pad", "a", "b", "aa"],
        weights=weights,
        parents=torch.tensor([[0, 0], [1, 0], [2, 0], [1, 3]]),
        support=torch.tensor([0.0, 200.0, 8.0, 80.0]),
        text=torch.ones(4, 3),
        duration=torch.ones(4),
    )
    cfg = dict(d=4, long=20, short=20, horizon=20, tau=180, tau_min=15, tau_max=3600)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        enc = Interest(cat, cfg).eval()
        head = AHSA(cat, cfg, "E7").eval()
    past = torch.zeros((4, 20), dtype=torch.long)
    past[:, -2:] = torch.tensor([[0, 0], [1, 2], [0, 1], [0, 3]])
    s = dict(
        action=torch.tensor([1, 1, 2, 2]),
        hist=past,
        feedback=past.float() / 4,
        elapsed=(past != 0) * torch.arange(20, 0, -1).float() * 60,
        step=torch.arange(4).float(),
        y=torch.arange(4).float() / 4,
    )
    s["elapsed"][2, -1] = 61
    return enc, head, s


@torch.inference_mode()
def test_equivalence_and_bounds():
    enc, h, s = fixture()
    before = deepcopy(h.state_dict())
    args, parts = tau_sensitivity.encode(enc, h, s)
    assert not enc.fuse._forward_hooks
    errors, g, i, times, reachable = tau_sensitivity.evaluate(h, args, parts, args[2].mean(0))
    assert g[:, :4].tolist() == [[1, 0, 0, 1], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]]
    assert not reachable[[0, 3]].any() and reachable[1, 0] and reachable[2, 0]
    assert (times >= 15).all() and (times <= 3600).all() and len(i) == 7
    for k in tau_sensitivity.FIXED:
        fixed = deepcopy(h)
        fixed.variant = "E5"
        fixed.cfg["tau"] = k
        actual = fixed(*args)[0][:, 0] - s["y"]
        torch.testing.assert_close(
            actual, errors[:, tau_sensitivity.ARMS.index(f"fixed_{k}")], rtol=0, atol=2e-7
        )
    for arm, factor in (("half", 0.5), ("quarter", 0.25), ("no_user", 0.0)):
        copy = deepcopy(h)
        copy.user.weight.mul_(factor)
        actual = copy(*args)[0][:, 0] - s["y"]
        torch.testing.assert_close(actual, errors[:, tau_sensitivity.ARMS.index(arm)], rtol=0, atol=2e-7)
    assert all(torch.equal(before[k], v) for k, v in h.state_dict().items())


@torch.inference_mode()
def test_empty_and_saturated():
    enc, h, s = fixture()
    h.global_log.fill_(-30.0)
    for clear in (False, True):
        if clear:
            s["hist"].zero_()
        args, parts = tau_sensitivity.encode(enc, h, s)
        err, _, i, _, reachable = tau_sensitivity.evaluate(h, args, parts, None)
        assert not reachable.any()
        assert bool(len(i)) != clear
        assert torch.equal(err[:, 0], err[:, 1])


@torch.inference_mode()
def test_long_terms_projection():
    enc, h, s = fixture()
    gates = []
    handle = enc.fuse.register_forward_hook(lambda m, x, y: gates.append(y.sigmoid()))
    try:
        _, parts = tau_sensitivity.encode(enc, h, s)
    finally:
        handle.remove()
    terms = tau_offset_sources.long_terms(enc, h, s, gates[0])
    torch.testing.assert_close(sum(terms.values())[1:], parts[1:, 3])


def test_bootstrap_resamples_profiles_and_preserves_pairing():
    sums = np.array([[0.0, 1.0], [9.0, 12.0]])
    counts = np.array([1.0, 3.0])
    event, user = audit.bootstrap(sums, counts, 2026, 100)
    assert event[0, 0] == 2.25 and user[0, 0] == 1.5
    for x in (event, user):
        np.testing.assert_allclose(x[:, 1] - x[:, 0], 1)
    with pytest.raises(ValueError):
        audit.bootstrap(sums, counts * 0, 2026, 20)
