"""Tests of the post-hoc diagnostic with synthetic inputs and no checkpoints."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ai_engine.rec_lab.evaluation.contextual import rollout
from ai_engine.rec_lab.models.cql import Critic
from scripts.context_rollout_probe import NoDirectExposure, contrast, run


def test_only_the_direct_term_is_removed_without_changing_the_critic():
    critic = Critic(2).double().eval()
    with torch.no_grad():
        for p in critic.parameters():
            p.fill_(0.25)
    net = SimpleNamespace(encoder=object(), ahsa=object(), critic=critic)
    z = torch.ones(1, 2, dtype=torch.double)
    e = torch.tensor([[[1.0, 2.0], [2.0, 3.0]]], dtype=torch.double)
    pre = torch.tensor([[[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]], dtype=torch.double)
    original = critic(z, e, pre).detach().clone()
    probe = NoDirectExposure(net)
    assert probe.encoder is net.encoder and probe.ahsa is net.ahsa
    observed = probe.critic(z, e, pre)
    torch.testing.assert_close(original - observed, pre.sum(-1) * 0.25)
    torch.testing.assert_close(observed, critic(z, e, torch.zeros_like(pre)))
    torch.testing.assert_close(critic(z, e, pre), original)
    assert pre.sum() == 4


def test_modified_choices_update_history_and_preserve_diagnostics():
    # Synthetic scores. Candidate 2 would win the second step with direct exposure.
    # After choosing 3 instead, its predicted feedback makes candidate 4 win.
    cat = SimpleNamespace(
        items=[{"duration_ms": 10000} for _ in range(4)],
        roots=torch.tensor([[0, 0], [1, 0], [1, 0], [0, 1], [0, 1]]),
    )

    def encode(s, ids):
        base = torch.tensor([[5.0, 2.0, 3.0, 1.0]])
        base[:, 3] += (s["hist"][:, -1] == 3) * s["feedback"][:, -1] * 4
        return None, base, None, base, None

    def exposure(s, ids, z, e, logits):
        pre = (cat.roots[ids] * cat.roots[s["hist"][:, -1]][:, None]).sum(-1).float()
        return None, pre / 2, pre.unsqueeze(-1).expand(-1, -1, 3)

    e7 = SimpleNamespace(encoder=encode, ahsa=exposure, critic=lambda z, e, x: e + x.sum(-1))
    e2 = SimpleNamespace(judge=lambda s, ids: ids.float() / 4)
    start = dict(
        hist=torch.zeros(1, 20, dtype=torch.long),
        feedback=torch.zeros(1, 20),
        elapsed=torch.zeros(1, 20, dtype=torch.double),
    )
    panels = torch.tensor([[1, 2, 3, 4]])
    ref = rollout(cat, e2, e7, "E7", panels, start, 3, 2)
    alt = rollout(cat, e2, NoDirectExposure(e7), "E7", panels, start, 3, 2)
    assert ref["video_id"].tolist() == [[0, 1, 2]]
    assert alt["video_id"].tolist() == [[0, 2, 3]]
    assert alt["recent_root"].tolist() == [[-1, 0, 1]]
    assert alt["ahsa_f"].tolist() == [[0, 0, 0.5]]
    assert alt["elapsed_seconds"].tolist() == [[4.5, 9.5, 12.0]]
    assert not start["hist"].any()


def test_contrast_pairs_every_seed_and_excludes_missing_values_and_ties_from_counts():
    values = np.array([[1.0, 0.0, 3.0, 10.0], [1.0, 0.0, 1.0, 10.0], [1.0, 0.0, 2.0, np.nan]])
    ref = np.array([[0.0, 1.0, 2.0, 0.0]] * 3)
    result = contrast(values, ref, 100)
    assert result["n"] == 3 and result["value"] == pytest.approx(0)
    assert result["higher"] == result["lower"] == 1
    assert result["by_seed"] == pytest.approx([1 / 3, -1 / 3, 0])
    missing = contrast(values, np.full_like(ref, np.nan), 100)
    assert missing["n"] == missing["higher"] == missing["lower"] == 0
    assert missing["value"] is None


def test_existing_export_is_protected_before_source_access(tmp_path):
    with pytest.raises(FileExistsError):
        run(tmp_path / "missing", tmp_path)
