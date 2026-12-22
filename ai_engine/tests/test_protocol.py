from pathlib import Path

import duckdb
import numpy as np
import pytest

from ai_engine.rec_lab import common
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation import protocol, validation
from ai_engine.rec_lab.evaluation.metrics import ci
from ai_engine.rec_lab.evaluation.readiness import coverage, judge_report


def test_mask_uses_strict_timestamps_and_train_only(tmp_path: Path):
    items = tmp_path / "items.parquet"
    small = tmp_path / "interactions/small_eval/part.parquet"
    small.parent.mkdir(parents=True)
    # No feedback columns exist in these files.
    with duckdb.connect(config={"threads": 1}) as db:
        db.sql("select * from (values(1,3),(2,1),(3,0),(4,1)) t(video_id,popularity)").write_parquet(
            str(items)
        )
        db.sql("""select * from (values(0,1,10),(0,2,11),(0,3,12),(0,4,null),
          (1,1,11),(1,2,12),(1,4,13),(2,1,9)) s(user_id,video_id,ts)""").write_parquet(str(small))
    common.save(tmp_path / "feature_manifest.json", {"items": digest(items)})
    common.save(
        tmp_path / "split_manifest.json",
        dict(split={"small_eval": {"sha256": digest(small), "n": 8}}, train_end=8, val_end=10),
    )
    assert protocol.eligible(tmp_path, 1, 3) == {0: (2,), 1: (1, 2, 4)}
    assert protocol.eligible(tmp_path, 2, 3) == {1: (1, 2, 4)}
    assert len(protocol.eligible(tmp_path, 2, 2)[1]) == 2
    report = coverage(tmp_path, 2, 3)
    assert report["missing_ts"] == 1 and report["after_validation"]["users_horizon"] == 1
    assert report["after_validation"]["pairs"] == 4
    common.save(tmp_path / "feature_manifest.json", {"items": "mismatch"})
    with pytest.raises(ValueError, match="incompatible"):
        protocol.eligible(tmp_path, 1, 2)


def test_locked_access(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "root", lambda real: tmp_path)
    with pytest.raises(ValueError, match="fermé"):
        protocol.checked()


def test_changed_validation_invalidates_cached_replay(tmp_path, monkeypatch):
    # Synthetic metadata only, with no prepared feedback or real frozen file.
    for name in (
        "split_manifest.json",
        "feature_manifest.json",
        "items.parquet",
        "interactions/small_eval/part.parquet",
    ):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    report = tmp_path / "exports/example/manifest.json"
    common.save(report, {"example": 1})
    common.save(tmp_path / "frozen.json", dict(validation="example", validation_hash=digest(report)))
    monkeypatch.setattr(protocol, "root", lambda real: tmp_path)
    monkeypatch.setattr(common, "ART", tmp_path)
    monkeypatch.setattr(protocol, "panel_summary", lambda data: ({2: (1, 3)}, {}))
    monkeypatch.setattr(protocol, "contract", lambda data, summary: {})
    assert protocol.checked()[1] == {2: (1, 3)}
    import os

    modified = report.stat().st_mtime_ns + 2_000_000_000
    common.save(report, {"example": 2})
    os.utime(report, ns=(modified, modified))
    with pytest.raises(ValueError, match="Rapport modifié"):
        protocol.checked()


def test_chunked_ci_is_identical():
    x = np.arange(200) / 100
    rng = np.random.default_rng(2026)
    old = x[rng.integers(0, len(x), size=(1000, len(x)))].mean(1)
    assert ci(x, 2026, 1000) == (x.mean(), *np.quantile(old, [0.025, 0.975]))


def test_combined_errors_and_calibration():
    a = dict(
        rank=np.array([1, 3, 21]),
        user=np.arange(3),
        pred=np.array([0.11, 0.13, 0.85]),
        truth=np.array([0.5, 0.2, 0.8]),
        base=np.array([0.1, 0.2, 0.3]),
        judge=np.array([0.6, 0.7, 0.8]),
        support=np.array([10, 110, np.inf]),
        delay=np.array([0, 70, np.inf]),
        cold=np.array([True, False, False]),
        depth=np.array([2, 3, 0]),
    )
    expected = validation.diagnostics(a)
    parts = [validation.diagnostics({k: v[s] for k, v in a.items()}) for s in [slice(1), slice(1, None)]]
    merged = validation.combine(parts)
    assert merged["all"]["error"] == pytest.approx(expected["all"]["error"])
    assert merged["new_item"] == expected["new_item"]
    assert merged["calibration"][0] == pytest.approx(expected["calibration"][0])
    assert merged["depth_1"] == {"n": 0}
    assert merged["NDCG@10"] == pytest.approx(expected["NDCG@10"])


def test_judge_compares_fitted_static_reference():
    report = judge_report(False, "demo-cql")
    assert sum(report["train_bucket_counts"]) == report["train_n"]
    assert report["macro_mae"]["users"] == 8
    for name in ("static", "contextual"):
        assert sum(r["n"] for r in report["calibration"][name]) == report["val_n"]
        assert 0 <= report["by_event"]["all"][name]["mae"] <= 1
