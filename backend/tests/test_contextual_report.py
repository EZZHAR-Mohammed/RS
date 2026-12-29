"""Contextual summaries must not leak profiles or depend on replay access."""

import pytest

from ai_engine.rec_lab.common import fingerprint, save
from backend.app import artifacts


@pytest.mark.parametrize("ablations", [False, True])
def test_contextual_report_uses_only_intact_predicted_traces(tmp_path, monkeypatch, ablations):
    monkeypatch.setattr(artifacts, "ART", tmp_path)
    monkeypatch.setattr(artifacts, "DATA", tmp_path)
    monkeypatch.setattr(artifacts, "MODE", "real")
    monkeypatch.setattr(artifacts, "REPLAY", False)
    store = tmp_path / "contextual" / "test"
    save(tmp_path / "split_manifest.json", {})
    save(tmp_path / "feature_manifest.json", {})
    models = {}
    base = {
        "mode": "real",
        "simulator": "contextual",
        "feedback": "predicted",
        "users": 2,
        "horizon": 20,
        "seeds": [42, 73, 101],
    }
    p = dict(
        **base,
        policies=list(artifacts.ABLATIONS) if ablations else ["E2", "E7", "Greedy", "Popularity"],
        scenarios=["cold", "warm"],
        reference="E2",
        pairs={},
        checkpoints={},
        split_hash=artifacts.checksum(tmp_path / "split_manifest.json"),
        feature_hash=artifacts.checksum(tmp_path / "feature_manifest.json"),
    )
    if ablations:
        p.update(inherited=["E2", "E7"], judge="E2 of matching seed", diagnostic="E7 F, same seed")
    for s in p["seeds"]:
        pair = {}
        for k in artifacts.ABLATIONS if ablations else ("E2", "E7"):
            rid = f"{k}-{s}"
            models[rid] = dict(seed=s, model=k, best_sha256=rid)
            p["checkpoints"][rid] = rid
            pair[k] = rid
        p["pairs"][str(s)] = (
            pair if ablations else dict(**pair, Greedy="greedy:" + pair["E2"], Popularity="popularity")
        )
    monkeypatch.setattr(artifacts, "manifest", models.__getitem__)
    save(store / "protocol.json", p)
    names = ["profiles.npz"] + [
        f"{s}-{a}-{k}.npz" for s in p["seeds"] for a in p["scenarios"] for k in p["policies"]
    ]
    for name in names:
        (store / name).write_bytes(b"private trace")
    key = fingerprint(dict(p, pairs={int(s): pair for s, pair in p["pairs"].items()}))
    save(
        store / "manifest.json",
        dict(
            protocol_hash=key,
            checksums={k: artifacts.checksum(store / k) for k in names + ["protocol.json"]},
        ),
    )
    report = dict(**base, metrics=[], protocol_hash=key)
    if ablations:
        report.update(
            decisions=1200,
            new_decisions=720,
            metrics=[dict(model=k, scenario=a) for k in p["policies"] for a in p["scenarios"]],
        )
    save(store / "summary/aggregate.json", report)
    save(
        store / "summary/manifest.json",
        dict(
            source=artifacts.checksum(store / "manifest.json"),
            checksums={"aggregate.json": artifacts.checksum(store / "summary/aggregate.json")},
        ),
    )
    assert artifacts.contextual_reports() == [dict(report, export_id="test")]
    if ablations:
        models["E6-73"]["best_sha256"] = "wrong"
        assert artifacts.contextual_reports() == []
        models["E6-73"]["best_sha256"] = "E6-73"
    monkeypatch.setattr(artifacts, "MODE", "fixture")
    assert artifacts.contextual_reports() == []
    monkeypatch.setattr(artifacts, "MODE", "real")
    (store / names[-1]).write_bytes(b"tampered")
    assert artifacts.contextual_reports() == []
