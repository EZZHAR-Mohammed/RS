"""Offline, synthetic tests for the two ZIP layers, pairing, and frozen V2 diagnostics."""

import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from ai_engine.rec_lab.models.saturation import AHSA
from scripts import receive_tau_v2 as rec
from scripts import review_tau_v2 as review
from scripts.probe_tau_v2_profile import MeanTime
from scripts.tau_v2_within_category import variance


def archive(files):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return stream.getvalue()


@pytest.fixture
def sample(monkeypatch):
    contents = {k: k.encode() for k in [*rec.FILES, "comparison.json"]}
    checksums = {k: rec.prior.sha(v) for k, v in contents.items()}
    index = dict(
        version=2,
        mode="real",
        stage="ahsa",
        arms=list(rec.trial.ARMS),
        complete=True,
        checksums=checksums,
    )
    export = "tau-v2/exports/RecLab-Tau-V2-42-" + rec.fingerprint(index)[:12] + ".zip"
    contents["index.json"] = json.dumps(index).encode()
    monkeypatch.setattr(rec, "EXPORT", export)
    inner = archive(contents)
    monkeypatch.setattr(rec, "EXPORT_SHA", rec.prior.sha(inner))
    return contents, {"tau-v2/" + k: contents[k] for k in rec.FILES} | {export: inner}


def test_both_formats_and_duplicate_mismatch(sample, tmp_path, monkeypatch):
    expected, outer = sample
    path = tmp_path / "test.zip"
    path.write_bytes(outer[rec.EXPORT])
    assert rec.unpack(path) == expected
    path.write_bytes(archive(outer))
    monkeypatch.setattr(rec, "DRIVE_SHA", rec.digest(path))
    assert rec.unpack(path) == expected
    outer["tau-v2/fixed30/epochs.json"] = b"changed"
    path.write_bytes(archive(outer))
    monkeypatch.setattr(rec, "DRIVE_SHA", rec.digest(path))
    with pytest.raises(ValueError, match="divergentes"):
        rec.unpack(path)


def test_no_untrusted_files(sample, tmp_path, monkeypatch):
    inner, outer = sample
    path = tmp_path / "test.zip"
    path.write_bytes(archive(outer | {"../output": b"bad"}))
    monkeypatch.setattr(rec, "DRIVE_SHA", rec.digest(path))
    with pytest.raises(ValueError, match="Inventaire"):
        rec.unpack(path)
    path.write_bytes(archive(inner | {"v2/ahsa_best.pt": b"bad"}))
    with pytest.raises(ValueError, match="Empreinte"):
        rec.unpack(path)
    monkeypatch.setattr(rec, "EXPORT_SHA", rec.digest(path))
    with pytest.raises(ValueError, match="Index"):
        rec.unpack(path)
    assert list(tmp_path.iterdir()) == [path]


def test_profile_comparison_and_intervals():
    x = torch.tensor([[2.0, 1.0, 0.5], [1.0, 1.0, 1.0]], dtype=torch.float64)
    assert review.metrics(x) == dict(n=3, mae=2 / 3, mse=0.5, user_mae=0.75, user_mse=0.625)
    assert review.compare_profiles(x, x) == 0
    for other in (x.flip(0), x + torch.tensor([0.0, 0.1, 0.0])):
        with pytest.raises(ValueError):
            review.compare_profiles(x, other)
    interval = {"event_mse": [0.0, -0.001, 0.001]}
    rec.compare_intervals(interval, interval, 1e-12)
    with pytest.raises(ValueError):
        rec.compare_intervals({"event_mse": [np.nan, 0.0, 0.0]}, interval, 1e-6)


@torch.inference_mode()
def test_v2_cross_vs_shared():
    cat = SimpleNamespace(names=["pad", "a", "b"], parents=torch.tensor([[0, 0], [1, 0], [1, 2]]))
    cfg = dict(d=1, tau=180, tau_min=15, tau_max=3600)
    h = rec.trial.Trial(AHSA(cat, cfg, "E7"), "v2")
    h.profile.weight.zero_()
    h.profile.weight[0, 0] = 1
    h.node.weight.zero_()
    h.node.weight[1:, 0] = torch.tensor([-8.0, 8.0])
    z = torch.ones(2, 1)
    mask = torch.tensor([[0, 1, 1], [0, 0, 1]]).bool()
    fixed = MeanTime(h, torch.tensor([0.0]))
    torch.testing.assert_close(fixed.taus(z), h.taus(z * 0))
    assert not torch.equal(fixed.taus(z), h.taus(z))
    assert rec.core.same(fixed.head.state_dict(), h.head.state_dict())
    stats = rec.effects(h, z, mask, h.taus(z))
    assert stats["n"] == 3 and stats["no_user_low"] == 1 and stats["no_user_high"] == 2
    assert stats["no_cross_low"] == stats["no_cross_high"] == 0
    with pytest.raises(ValueError):
        rec.effects(h, z, mask, h.taus(z) + 1)


def test_within_category_variance():
    # Two categories each observed twice with log times (1, 3) and (3, 5).
    result = variance(torch.tensor([[0, 2, 2], [0, 4, 8], [0, 10, 34]], dtype=torch.float64))
    assert result == dict(nodes=2, pairs=4, total=2.0, within=1.0, fraction=0.5)
    with pytest.raises(ValueError):
        variance(torch.zeros(3, 4))


def test_counter_and_mae_mismatch():
    d = dict(
        n=100,
        states=10,
        lower=0,
        upper=0,
        all_lower=0,
        q05_median_q95_s=[30] * 3,
        errors={"all": dict(n=4, mae=0.1, bias=0.0)},
    )
    assert review.compare_stats(d, d)["lower"] == 0
    for field, value in (("n", 102), ("upper", 10), ("errors", {"all": dict(n=4, mae=0.15, bias=0.0)})):
        with pytest.raises(ValueError):
            review.compare_stats(d | {field: value}, d)
