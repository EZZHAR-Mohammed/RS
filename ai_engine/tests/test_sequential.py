import pytest
import torch

from ai_engine.rec_lab.baselines.sequential import MODELS, Ranker, experiment
from ai_engine.rec_lab.bridge import catalogue
from ai_engine.rec_lab.common import config, read


@pytest.mark.parametrize("kind", MODELS)
def test_no_future_padding_or_target_input(kind):
    torch.manual_seed(2026)
    cat = catalogue(False)
    cfg = config("data") | config("smoke")
    net = Ranker(cat, cfg, kind).eval()
    h = torch.zeros((3, cfg["long"]), dtype=torch.long)
    h[1, -1] = 1
    h[2, -3:] = torch.tensor([1, 2, 3])
    state = dict(hist=h, feedback=h.float() * 0.1, elapsed=h.float(), action=torch.ones(3))
    ids = cat.available[:5].expand(3, -1)
    scores = net(state, ids)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, net(dict(state, action=torch.zeros(3)), ids))
    cold = net({k: v[:1] for k, v in state.items()}, ids[:1])
    torch.testing.assert_close(scores[:1], cold, atol=1e-5, rtol=1e-5)
    x, _ = net.sequence(state)
    changed = h.clone()
    changed[2, -1] = 4
    z, _ = net.sequence(dict(state, hist=changed))
    torch.testing.assert_close(x[2, :3], z[2, :3])
    assert not torch.allclose(x[2, 3], z[2, 3])
    scores.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_fixture_reload_and_protected_export(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_engine.rec_lab.common.ART", tmp_path)
    experiment(False, "small")
    d = tmp_path / "sequential/small"
    m = read(d / "manifest.json")
    assert len(m["runs"]) == 2
    assert len(read(d / "aggregate.json")) == 18
    with pytest.raises(FileExistsError):
        experiment(False, "small")
