"""Ablation checks with isolated synthetic data only. No Big or test data required."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from ai_engine.rec_lab import bridge
from ai_engine.rec_lab.evaluation.contextual import rollout
from ai_engine.rec_lab.evaluation.validation import by_user
from scripts import ablation_context, ablation_ranks, ablation_report, import_ablations


def test_unrecognized_zip_is_refused_before_any_extraction(tmp_path):
    zipfile = tmp_path / "other.zip"
    zipfile.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Archive"):
        import_ablations.unpack(zipfile, tmp_path / "dest", {})
    assert not (tmp_path / "dest").exists()
    assert len(set(import_ablations.RUNS)) == 9
    assert all("E2-" not in rid and "E7-" not in rid for rid in import_ablations.RUNS)


def test_verifier_refuses_missing_extra_and_altered_files(tmp_path):
    (tmp_path / "file").write_bytes(b"synthetic")
    files = {"file": hashlib.sha256(b"synthetic").hexdigest()}
    ablation_report.verify_files(tmp_path, {"file"}, files)
    for names in (set(), {"file", "extra"}):
        with pytest.raises(ValueError):
            ablation_report.verify_files(tmp_path, names, files)
    (tmp_path / "file").write_bytes(b"different")
    with pytest.raises(ValueError):
        ablation_report.verify_files(tmp_path, {"file"}, files)


def test_paired_component_effects_exclude_incomplete_profiles():
    # One user is missing for E6 on seed 73. Restrict only the paired contrast involving E6.
    data = {(k, "ILD"): np.array([[0.1, 0.3], [0.2, 0.3], [0.3, 0.6]]) for k in ablation_ranks.MODELS}
    data["E6", "ILD"][1, 1] = np.nan
    data["E7", "ILD"] += 0.15
    results = ablation_report.differences(data, ["ILD"], 50)
    assert len(results) == 5
    r = next(x for x in results if x["reference"] == "E6")
    assert r["n"] == 1 and r["value"] == pytest.approx(0.15)
    assert r["by_seed"] == pytest.approx([0.15] * 3)
    assert all(x["n"] == 2 for x in results if x["reference"] != "E6")


def test_compact_traces_keep_event_order_profile_weights_and_missing_strata(tmp_path):
    files = []
    for i, user in enumerate((7, 2)):
        part = tmp_path / f"part-{i}.npz"
        ranks = {f"{s}-{m}": [1, 12, 128] for s in ablation_ranks.SEEDS for m in ablation_ranks.MODELS}
        np.savez(
            part,
            user=[user] * 3,
            index=[1, 2, 3],
            item=[6, 9, 3],
            recent=[i == 0, False, False],
            new=[False, True, False],
            **ranks,
        )
        files.append(part)
    dest = tmp_path / "traces.jsonl"
    users, groups = ablation_report.compact_traces(dest, files)
    assert users.tolist() == [2, 7]
    assert json.loads(dest.read_text().splitlines()[0])["73-E3"] == [1, 12, 128]
    expected = by_user(dict(user=np.array([7, 7, 7]), rank=np.array([1, 12, 128])))[7]
    for key in ("HR@5", "HR@10", "HR@20", "NDCG@5", "NDCG@10", "NDCG@20"):
        np.testing.assert_allclose(groups["all"]["E6", key], expected[key])
    assert np.isnan(groups["recent"]["E8", "HR@10"][:, 0]).all()
    assert (groups["recent"]["E8", "HR@10"][:, 1] == 1).all()
    with pytest.raises(ValueError, match="fragment"):
        ablation_report.compact_traces(tmp_path / "bad.jsonl", [files[0]] * 2)


@torch.inference_mode()
def test_fixture_ranks_and_trajectories_use_true_policy_but_common_diagnostics(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("replay forbidden")

    monkeypatch.setattr(bridge, "observed", forbidden)
    cat = bridge.catalogue(False)
    net = bridge.engine(False, "demo-ahsa")[0]
    group = {k: deepcopy(net) for k in ablation_ranks.MODELS}
    for k, v in group.items():
        v.ahsa.variant = k
    group["E6"].ahsa.global_log.fill_(3.0)
    assert not ablation_ranks.same_weights(group["E6"].ahsa, group["E7"].ahsa)
    assert ablation_ranks.same_weights(group["E8"].ahsa, group["E7"].ahsa)
    panels = torch.tensor([bridge.support(False, u, "contextual", 42) for u in (1, 2)])
    state = dict(
        hist=torch.zeros(2, 100, dtype=torch.long),
        feedback=torch.zeros(2, 100),
        elapsed=torch.zeros(2, 100, dtype=torch.float64),
    )
    state["hist"][:, -1] = panels[:, 0]
    state["elapsed"][:, -1] = 20
    state["feedback"][:, -1] = 0.75
    s = dict(state, elapsed=state["elapsed"].float(), step=torch.zeros(2))
    scores = ablation_ranks.batch_ranks(group, s, panels, torch.zeros_like(panels), verify=True)
    assert set(scores) == set(ablation_ranks.MODELS)
    for model in ("E3", "E6", "E8"):
        alt = ablation_context.simulate(cat, group, model, panels, state, 6, 2)
        policy = "E2" if model == "E3" else "E7"
        ref = rollout(cat, group[model], group[model], policy, panels, state, 6, 2)
        for key in ("video_id", "normalized", "elapsed_seconds", "recent_root"):
            np.testing.assert_array_equal(ref[key], alt[key])
        z, e, _, logits, _ = net.encoder(s, panels)
        pen = net.ahsa(s, panels, z, e, logits)[1]
        for i in range(2):
            j = (panels[i] == 1 + alt["video_id"][i, 0]).nonzero().item()
            assert alt["ahsa_f"][i, 0] == pytest.approx(pen[i, j].item())
