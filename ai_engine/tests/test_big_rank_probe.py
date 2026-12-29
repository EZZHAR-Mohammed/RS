"""Synthetic and fixture tests. No external data or training."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ai_engine.rec_lab.data.batches import candidates
from ai_engine.rec_lab.evaluation import validation
from scripts.big_rank_probe import rank, reference, run, score_pair
from scripts.context_rollout_probe import NoDirectExposure
from scripts.summarize_rank_probe import collect, profile_measures, read_ranks, summarize


def test_tie_break_uses_priority_of_target_and_rejects_nonfinite():
    x = torch.tensor([[5.0, 5.0, 5.0, 6.0], [1.0, 1.0, 2.0, 2.0]])
    ties = torch.tensor([[0.4, 0.2, 0.8, 0.1], [0.9, 0.8, 0.7, 0.1]])
    assert rank(x, ties).tolist() == [3, 3]
    x[0, 0] = torch.nan
    with pytest.raises(ValueError):
        rank(x, ties)


def test_profile_means_handle_missing_groups_and_byte_ranks():
    users = np.array([5, 2, 2, 2, 8])
    ranks = np.array([128, 10, 1, 11, 3], dtype=np.uint8)
    mask = np.array([True, True, True, False, False])
    stats = profile_measures(users, ranks, mask, validation.KS)
    orig = validation.by_user(dict(user=users[mask], rank=ranks[mask].astype(int)))
    for name, values in stats.items():
        np.testing.assert_allclose(
            values, [orig[2][name], orig[5][name], np.nan], atol=1e-14, equal_nan=True
        )
    assert stats["NDCG@10"][0] == pytest.approx((1 + 1 / np.log2(11)) / 2)
    with pytest.raises(ValueError):
        profile_measures(users, np.zeros_like(ranks), mask, (10,))


@pytest.mark.parametrize("invalid", ["seed", "run_id", "user", "item", "index", "rank"])
def test_pairing_refuses_changed_target_or_control_rank(invalid):
    data = dict(user=np.array([3]), index=np.array([0]), item=np.array([4]), E2_42=np.array([8]))
    record = dict(seed=42, run_id="colab-full-E2-42", user=3, index=0, item=4, rank=8)
    assert read_ranks(iter([json.dumps(record)]), data, 42, "E2").tolist() == [8]
    record[invalid] = 7
    with pytest.raises(ValueError):
        read_ranks(iter([json.dumps(record)]), data, 42, "E2")


def test_validation_only_and_no_overwrite(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(protocol={}, mode="real", split="test", simulator="next_item", reference="E2")),
        encoding="utf8",
    )
    with pytest.raises(ValueError):
        reference(tmp_path)
    with pytest.raises(FileExistsError):
        run(tmp_path / "missing", tmp_path)
    (tmp_path / "summary").mkdir()
    with pytest.raises(FileExistsError):
        summarize(tmp_path)


def test_collect_aligns_shards_by_profile_across_seeds_and_verifies_trace_hash(tmp_path):
    seeds = (42, 73, 101)
    files = []
    for uid in (7, 2):
        path = tmp_path / f"part-{uid}.npz"
        data = dict(user=[uid], index=[0], item=[23], new_item=[uid == 2], recent=[uid == 7])
        for seed in seeds:
            data[f"E2_{seed}"] = [12]
            data[f"probe_{seed}"] = [1 if uid == 2 else 11]
        np.savez(path, **data)
        files.append(path)
    lines = []
    for seed in seeds:
        for uid in (7, 2):
            for model, value in (("E2", 12), ("E7", 11)):
                record = dict(
                    user=uid, index=0, item=23, rank=value, seed=seed, run_id=f"colab-full-{model}-{seed}"
                )
                lines.append(json.dumps(record))
            lines.extend(["{}", "{}"])
    trace = ("\n".join(lines) + "\n").encode()
    (tmp_path / "traces.jsonl").write_bytes(trace)
    users, series, sizes, changed = collect(tmp_path, files, hashlib.sha256(trace).hexdigest())
    assert users.tolist() == [2, 7]
    assert sizes == dict(all=2, recent=1, other=1, seen=1, new=1)
    assert changed == {s: 1 for s in seeds}
    np.testing.assert_array_equal(series["all", "NDCG@10", "probe"], [[1, 0]] * 3)
    assert np.isnan(series["recent", "HR@10", "E7"][:, 0]).all()
    with pytest.raises(ValueError, match="altérées"):
        collect(tmp_path, files, "wrong")


@torch.inference_mode()
def test_rank_probe_fixture_matches_full_validation_with_real_exposure_inputs(monkeypatch):
    e7, meta = validation.engine(False, "demo-ahsa")
    e2 = validation.engine(False, "demo-cql")[0]
    alt = NoDirectExposure(e7)
    full = SimpleNamespace(encoder=e7.encoder, ahsa=e7.ahsa, judge=e7.judge, critic=alt.critic)
    split = validation.validation_split(False, [meta])
    cat = validation.catalogue(False)
    monkeypatch.setattr(validation, "engine", lambda real, rid: (full, meta))
    rng, ties = validation.panel_generators()
    width = min(len(cat.available), 24)
    for ds in validation.partitioned(split):
        expected, _ = validation.predictions(False, "demo-ahsa", ds, width, paired_e2=e2)
        rows = []
        for idx in torch.arange(ds.n).split(ds.cfg["batch"]):
            state = ds.state(idx)
            ids = candidates(cat.available, state["action"], width, rng)
            rows.append(score_pair(state, ids, torch.rand(ids.shape, generator=ties), e2, alt))
        for j, key in enumerate(("E2", "rank")):
            np.testing.assert_array_equal(torch.cat([r[j] for r in rows]).numpy(), expected[key])
