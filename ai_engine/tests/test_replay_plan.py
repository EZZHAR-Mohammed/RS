"""Synthetic Big manifests and fake bytes. Never create or read real replay observations."""

from pathlib import Path

import pytest

from ai_engine.rec_lab import common
from ai_engine.rec_lab.common import fingerprint, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import protocol


@pytest.fixture
def rules(tmp_path, monkeypatch):
    replay = common.config("replay")
    evaluation = common.config("evaluation")
    monkeypatch.setattr(common, "ART", tmp_path / "artifacts")
    monkeypatch.setattr(protocol, "root", lambda real: tmp_path)
    monkeypatch.setattr(protocol, "config", {"evaluation": evaluation, "replay": replay}.__getitem__)
    save(
        tmp_path / "split_manifest.json",
        dict(val_end=replay["after_ts"], split={"train": {"n": 4}, "val": {"n": 2}}),
    )
    save(tmp_path / "feature_manifest.json", {"synthetic": True})
    return replay


def test_same_size_catalogue_with_changed_pair_is_rejected(tmp_path, rules, monkeypatch):
    mask = {1: tuple(range(20)), 2: tuple(range(21))}
    rules.update(
        expected_profiles=2,
        expected_pairs=41,
        expected_minimum=20,
        expected_maximum=21,
        expected_mask_sha256=fingerprint(mask),
    )
    monkeypatch.setattr(protocol, "eligible", lambda *_: mask)
    assert protocol.panel_summary(tmp_path)[1]["pairs"] == 41
    mask[1] = tuple(range(1, 21))
    with pytest.raises(ValueError, match="empreinte"):
        protocol.panel_summary(tmp_path)


def test_cutoff_checked_before_access(tmp_path, rules, monkeypatch):
    rules["after_ts"] += 1
    monkeypatch.setattr(protocol, "eligible", lambda *_: pytest.fail("Unexpected catalogue access"))
    with pytest.raises(ValueError, match="Fin de validation"):
        protocol.panel_summary(tmp_path)


def test_plan_checks_six_selected_files_without_panel_or_freeze(tmp_path, rules, monkeypatch):
    monkeypatch.setattr(protocol, "eligible", lambda *_: pytest.fail("Unexpected catalogue access"))
    cfg = dict(stream=True)
    identity = dict(
        split_hash=digest(tmp_path / "split_manifest.json"),
        feature_hash=digest(tmp_path / "feature_manifest.json"),
        train_n=4,
        val_n=2,
        code_hash="test",
    )
    weights = {}
    for seed in rules["seeds"]:
        for model in rules["models"]:
            rid = f"colab-full-{model}-{seed}"
            directory = common.folder(rid)
            directory.mkdir(parents=True)
            path = directory / "checkpoint_best.pt"
            path.write_bytes(rid.encode())
            weights[rid] = digest(path)
            save(
                directory / "manifest.json",
                dict(
                    **identity,
                    model=model,
                    seed=seed,
                    run_id=rid,
                    mode="real",
                    config=cfg,
                    config_hash=fingerprint(cfg),
                    criterion="min val loss per stage",
                    best_sha256=weights[rid],
                ),
            )
    p = dict(
        **identity,
        seeds=rules["seeds"],
        models=["E2", "E7", "Greedy", "Popularity"],
        evaluator=digest(Path(protocol.__file__).with_name("validation.py")),
        metrics=digest(Path(protocol.__file__).with_name("metrics.py")),
        config_hashes={k: fingerprint(cfg) for k in rules["models"]},
    )
    file = common.folder(rules["validation"], "exports") / "manifest.json"
    save(
        file,
        dict(
            mode="real",
            split="val",
            reference="E2",
            protocol=p,
            protocol_hash=fingerprint(p),
            checkpoints=weights,
        ),
    )
    rules["validation_sha256"] = digest(file)
    before = set(tmp_path.rglob("*"))
    report = protocol.review_plan()
    assert report["checkpoints"] == weights
    assert report["small_checked"] is False and report["frozen_file_present"] is False
    assert set(tmp_path.rglob("*")) == before
    with pytest.raises(ValueError, match="six checkpoints"):
        protocol.freeze(list(weights)[:-1], rules["validation"])
    assert not (tmp_path / "frozen.json").exists()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Poids"):
        protocol.review_plan()
    rules["validation_sha256"] = "different"
    with pytest.raises(ValueError, match="Export Big"):
        protocol.review_plan()
