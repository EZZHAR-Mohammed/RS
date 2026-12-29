"""Synthetic checks of the isolated tau-v1 review, without training or real files."""

import io
import json
from copy import deepcopy
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from ai_engine.rec_lab.models.saturation import AHSA
from scripts import probe_tau_offset
from scripts import review_colab_tau as review


def archive(files):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return stream.getvalue()


def test_drive_and_export_match_before_load(tmp_path, monkeypatch):
    files = {f: f.encode() for f in review.FILES}
    index = dict(
        run_id=review.tau.RUN,
        mode="real",
        stage="ahsa",
        complete=True,
        checksums={k: review.sha(v) for k, v in files.items()},
    )
    key = "tau-v1/exports/RecLab-Tau-E7-42-" + review.fingerprint(index)[:12] + ".zip"
    monkeypatch.setattr(review, "EXPORT", key)
    raw = files | {"index.json": json.dumps(index).encode()}
    export = archive(raw)
    monkeypatch.setattr(review, "EXPORT_SHA", review.sha(export))
    path = tmp_path / "mock.zip"
    path.write_bytes(export)
    assert review.unpack(path) == raw
    drive = {"tau-v1/" + review.tau.RUN + "/" + k: v for k, v in files.items()} | {key: export}
    for broken in (False, True):
        if broken:
            drive[next(iter(drive))] = b"corrupt"
        payload = archive(drive)
        path.write_bytes(payload)
        monkeypatch.setattr(review, "DRIVE_SHA", review.sha(payload))
        if broken:
            with pytest.raises(ValueError, match="divergentes"):
                review.unpack(path)
        else:
            assert review.unpack(path) == raw


def test_unrecognized_archive_and_unsafe_members_rejected(tmp_path):
    path = tmp_path / "fake.zip"
    path.write_bytes(archive({"../outside": b"test"}))
    with pytest.raises(ValueError, match="Empreinte"):
        review.run(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="Inventaire"):
        review.members(path.read_bytes(), ["index.json"])
    with pytest.raises(ValueError, match="Inventaire"):
        review.members(archive({"a": b"x" * (2**20 + 1)}), ["a"])


def test_output_directory_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "unpack", lambda p: {"protocol.json": b"{}"})
    monkeypatch.setattr(review, "signature", lambda: {})
    with pytest.raises(FileExistsError):
        review.run(tmp_path / "unused.zip", tmp_path)
    assert not list(tmp_path.iterdir())


@torch.inference_mode()
def test_decompose_only_active_including_parent():
    cat = SimpleNamespace(names=["pad", "parent", "leaf"], parents=torch.tensor([[0, 0], [1, 0], [1, 2]]))
    cfg = dict(tau=180, tau_min=15, tau_max=3600, d=1)
    head = AHSA(cat, cfg, "E7")
    head.user.weight.fill_(-2)
    head.profile.weight.zero_()
    head.profile.weight[0, 0] = 1
    head.node.weight.zero_()
    head.node.weight[2, 0] = -0.4
    head.delta.weight[1:, 0] = -0.1
    z = torch.tensor([[1.0], [0.0]])
    active = torch.tensor([[False, True, True], [False, False, False]])
    before = deepcopy(head.state_dict())
    trial = probe_tau_offset.without_offset(head)
    assert review.tau.same(before, head.state_dict())
    assert trial.cat is head.cat and torch.count_nonzero(trial.user.weight) == 0
    assert [k for k, v in trial.state_dict().items() if not torch.equal(v, before[k])] == ["user.weight"]
    assert trial.taus(z)[active].min() > 15.01
    totals = review.components(head, z, active)
    assert totals["active"] == 2 and totals["user"] == -4
    assert totals["category"] == pytest.approx(-0.3)
    assert totals["interaction"] == pytest.approx(-0.4)
    assert totals["floor_base_180"] == 1
    assert totals["floor_without_user"] == totals["floor_without_interaction"] == 0
    assert totals["floor_without_category"] == 0
    assert review.components(head, z, torch.zeros_like(active))["active"] == 0


@pytest.mark.parametrize("field", ["n", "lower", "upper", "all_lower", "recent"])
def test_validation_mismatch_refused(field):
    stats = dict(
        n=4,
        lower=4,
        upper=0,
        states=2,
        all_lower=2,
        q05_median_q95_s=[15] * 3,
        errors={"recent": dict(n=1, mae=0.2, bias=0.2)},
    )
    expected = deepcopy(stats)
    stats["errors"]["recent"]["mae"] += 1e-8
    review.compare(stats, expected)
    if field == "recent":
        stats["errors"]["recent"]["mae"] += 1e-3
    else:
        stats[field] += 1
    with pytest.raises(ValueError, match="Divergence"):
        review.compare(stats, expected)
