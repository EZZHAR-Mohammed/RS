"""Isolated checks of the experimental optimizer and the paired pilot."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ai_engine.rec_lab import bridge
from ai_engine.rec_lab.common import root
from ai_engine.rec_lab.data.batches import Catalogue
from ai_engine.rec_lab.training.stream import Split
from scripts import evaluate_tau_pilot as evaluation
from scripts import tau_pilot as pilot


def test_optimizer_only_exempts_log_time_in_arm_b():
    layer = nn.Module()
    layer.global_log = nn.Parameter(torch.tensor(4.0))
    layer.extra = nn.Linear(3, 2)
    cfg = {"lr": 0.001, "q_lr": 0.0001}
    for stage in ("ahsa", "cql"):
        for arm in ("A", "B"):
            opt = pilot.optimizer_for(layer, stage, arm, cfg)
            params = [p for g in opt.param_groups for p in g["params"]]
            assert len(params) == len(set(params)) == len(list(layer.parameters()))
            for g in opt.param_groups:
                for param in g["params"]:
                    excluded = arm == "B" and stage == "ahsa" and param is layer.global_log
                    assert g["weight_decay"] == (0 if excluded else 0.01)
                    assert g["lr"] == cfg["lr" if stage == "ahsa" else "q_lr"]
            if stage == "ahsa":
                old = layer.global_log.detach().clone()
                for param in params:
                    param.grad = torch.zeros_like(param)
                opt.step()
                assert bool(layer.global_log == old) == (arm == "B")
    with pytest.raises(ValueError):
        pilot.optimizer_for(layer, "other", "A", cfg)


def test_limits_and_no_overwrite(tmp_path: Path):
    assert pilot.tau_summary(np.array([15.0, 20.0, 100.0, 3600.0]))["floor"] == 0.25
    for data in ([], [np.nan], [0.0], [3601.0]):
        with pytest.raises(ValueError):
            pilot.tau_summary(np.array(data))
    with pytest.raises(FileExistsError):
        pilot.fit(tmp_path)
    with pytest.raises(ValueError):
        pilot.fit(tmp_path, True)
    with pytest.raises(FileExistsError):
        evaluation.run(tmp_path, tmp_path)


def test_score_control_changes_only_the_exposure_term():
    from ai_engine.rec_lab.models.cql import Critic

    net = nn.Module()
    net.critic = Critic(4)
    net.encoder = nn.Identity()
    z, e, x = torch.randn(3, 4), torch.randn(3, 5, 4), torch.rand(3, 5, 3)
    orig = x.clone()
    base = net.critic(z, e, torch.zeros_like(x))
    full = evaluation.Policy(net, net, False).critic(z, e, x)
    half = evaluation.Policy(net, net, True).critic(z, e, x)
    torch.testing.assert_close(full, net.critic(z, e, x))
    torch.testing.assert_close(half, (base + full) / 2)
    torch.testing.assert_close(x, orig)


def test_profile_selection_and_paired_effects():
    users = np.arange(6884)
    ids = evaluation.select(users)
    assert len(ids) == 384 and np.all(np.diff(ids) > 0)
    np.testing.assert_array_equal(ids, evaluation.select(users))
    with pytest.raises(ValueError):
        evaluation.select(users[::-1])
    a = np.array([[0.2, 0.5, 0.8]] * 3)
    b = a + 0.1
    b[0, 0] = np.nan
    out = evaluation.summarize({"A-x": a, "B-x": b}, ("x",), ("A", "B"), (("B", "A"),))["x"]
    assert out["A"]["n"] == 3
    assert out["B_minus_A"]["n"] == 2
    assert out["B_minus_A"]["value"] == pytest.approx(0.1)


def test_tau_fixture_reload_and_paired_sampling(tmp_path):
    # A previous serving test may have populated the cached catalogue in inference_mode.
    # Training needs ordinary tensors for the taxonomy indices saved by autograd.
    cat = Catalogue(root(False))
    assert not cat.parents.is_inference()
    source, meta = bridge.engine(False, "demo-ahsa")
    cfg = dict(meta["config"], epochs=2)
    splits = {s: Split(root(False), s, cfg) for s in ("train", "val")}
    pairs = []
    for arm in pilot.ARMS:
        net = pilot.fresh(cat, source, 42, cfg)
        path = tmp_path / arm
        path.mkdir()
        checks = [pilot.module_hash(net)]
        for stage in ("ahsa", "cql"):
            rows = pilot.fit_stage(path, net, stage, arm, 42, splits, "fixture")
            checks.extend(r["train"]["sampling"] for r in rows)
            assert all(r["val"]["n"] == splits["val"].n for r in rows)
            before = pilot.module_hash(net)
            assert rows == pilot.fit_stage(path, net, stage, arm, 42, splits, "fixture")
            assert before == pilot.module_hash(net)
        pairs.append(checks)
        for key in ("encoder", "judge"):
            assert pilot.module_hash(net[key]) == pilot.module_hash(source[key])
    assert pairs[0] == pairs[1]
