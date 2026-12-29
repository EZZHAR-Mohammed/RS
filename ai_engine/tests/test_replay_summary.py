"""Only synthetic exports. No real labels or trained checkpoints are needed."""

import numpy as np
import pytest

from ai_engine.rec_lab.common import fingerprint, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.compare import supported_series
from ai_engine.rec_lab.evaluation.metrics import session
from ai_engine.rec_lab.evaluation.replay_summary import FILES, aggregate, joint_reading, primary_effect


def test_per_seed_metric_keeps_observed_support_and_pairs_only():
    a = {1: {"ILD": 0.5}, 2: {"ILD": 0.0}, 3: {}}
    b = {1: {}, 2: {"ILD": 0.25}, 3: {"ILD": 0.8}}
    assert dict(supported_series(a, b, include_delta=True)) == {"ILD": [0.5, 0.0], "delta_ILD": [-0.25]}
    assert dict(supported_series(a, a, include_delta=False)) == {"ILD": [0.5, 0.0]}


def test_primary_bootstrap_uses_paired_profiles_and_adjusted_quantiles():
    rng = np.random.default_rng(7)
    e2 = rng.uniform(0.1, 0.5, (3, 90))
    e7 = e2 + rng.uniform(-0.02, 0.04, (3, 90))
    result = primary_effect(e7, e2, 1000)
    rng = np.random.default_rng(2026)
    delta = (e7 - e2).mean(axis=0)
    means = [rng.choice(delta, 90, replace=True).mean() for _ in range(1000)]
    lo, hi = np.percentile(means, [1.25, 98.75])
    assert result["n"] == 90
    assert result["lower_ci"] == pytest.approx(lo)
    assert result["upper_ci"] == pytest.approx(hi)
    assert result["value"] == pytest.approx(delta.mean())
    assert result["relative_pct"] == pytest.approx(100 * delta.mean() / e2.mean())


@pytest.mark.parametrize(
    "watch,ild,reading",
    [
        (1, 1, "both_higher"),
        (-1, -1, "both_lower"),
        (1, -1, "trade_off"),
        (-1, 1, "trade_off"),
        (0, 1, "inconclusive"),
        (-1, 0, "inconclusive"),
        (0, 0, "inconclusive"),
    ],
)
def test_joint_reading_from_raw_unrounded_intervals(watch, ild, reading):
    e2 = np.full((3, 5), 0.5)
    effects = {
        k: primary_effect(e2 + d * 1e-8, e2, 1000) for k, d in (("watch_raw", watch), ("ILD", ild))
    }
    assert joint_reading(effects) == reading


def test_no_relative_change_against_zero_or_conclusion_without_support():
    e2 = np.zeros((3, 4))
    assert primary_effect(e2 + 0.2, e2, 1000)["relative_pct"] is None
    for n in (0, 1):
        effect = primary_effect(e2[:, :n], e2[:, :n], 1000)
        assert effect["direction"] == "insufficient" and effect["lower_ci"] is None


def test_exhausting_catalogue_only_changes_order_sensitive_outcomes():
    """Synthetic static replay with as many distinct admissible items as decisions."""
    rows = [
        dict(
            video_id=i,
            category_paths=[["a" if i < 10 else "b"]],
            watch_ratio=(i + 1) / 20,
            normalized=(i + 1) / 20,
            latency_ms=1,
        )
        for i in range(20)
    ]
    grouped = session(rows)
    alternating = session([rows[i + offset] for i in range(10) for offset in (0, 10)])
    for key in ("watch_raw", "ILD"):
        assert alternating[key] == pytest.approx(grouped[key])
    assert grouped["ILD"] == pytest.approx(100 / 190)
    assert grouped["repeat_level_1"] == pytest.approx(18 / 19)
    assert alternating["repeat_level_1"] == 0


@pytest.fixture
def example(tmp_path):
    mask = {2: (0, 1, 2), 8: (1, 2, 3)}
    seeds = [42, 73, 101]
    pairs = {str(s): {k: f"{k}-{s}" for k in ("E2", "E7")} for s in seeds}
    support = dict(profiles=2, mask_sha256=fingerprint(mask), rules=dict(horizon=2, seeds=seeds))
    lock = dict(
        paired=pairs,
        support=support,
        evaluation=dict(bootstrap=1000, horizon=2, seeds=seeds),
        checkpoints={rid: f"hash-{rid}" for p in pairs.values() for rid in p.values()},
    )
    paths = []
    for i, s in enumerate(seeds):
        pair = pairs[str(s)]
        policies = [pair["E2"], pair["E7"], "popularity", "greedy:" + pair["E2"]]
        profiles = [8, 2] if i == 1 else [2, 8]
        folder = tmp_path / str(s)
        paths.append(folder)
        for name in FILES:
            save(folder / name, [{"synthetic": True}])
        users = {}
        for rid in policies:
            users[rid] = {}
            for uid in profiles:
                v = uid / 10
                if rid == pair["E7"]:
                    v += (i + 1) / 10
                values = dict(horizon=2, watch_raw=v, watch_normalized=v / 2, item_repeat=0)
                if uid == 2:
                    values["ILD"] = 0.0
                users[rid][uid] = values
        save(folder / "users.json", users)
        save(
            folder / "manifest.json",
            dict(
                mode="fixture",
                seed=s,
                protocol_hash="lock",
                simulator="static_replay",
                reference=pair["E2"],
                users=profiles,
                users_considered=profiles,
                support=support,
                unique_items={rid: 3 for rid in policies},
                checkpoints={r: lock["checkpoints"][r] for r in pair.values()},
                checksums={f: digest(folder / f) for f in FILES},
            ),
        )
    return paths, lock, mask


def test_matched_profiles_before_bootstrap(example):
    report = aggregate(*example, "lock", mode="fixture")
    by_key = {(r["model"], r["metric"]): r for r in report["metrics"]}
    diff = by_key["E7", "delta_watch_raw"]
    assert diff["value"] == pytest.approx(0.2)
    assert diff["lower_ci"] == pytest.approx(0.2)
    assert diff["upper_ci"] == pytest.approx(0.2)
    assert diff["seed_std"] == pytest.approx(0.1)
    assert diff["by_seed"] == pytest.approx([0.1, 0.2, 0.3])
    assert diff["n"] == 2
    main = report["primary"]
    assert main["reading"] == "insufficient"
    assert main["effects"]["watch_raw"]["value"] == pytest.approx(diff["value"])
    assert main["effects"]["ILD"]["n"] == 1
    assert main["interval_level"] == 0.975
    assert by_key["E7", "ILD"]["n"] == 1 and by_key["E7", "ILD"]["value"] == 0
    assert by_key["E7", "repeat_level_3"]["n"] == 0 and by_key["E7", "repeat_level_3"]["value"] is None
    assert report["coverage"]["E7"]["mean"] == 0.75
    assert report["catalogue"] == 4
    assert aggregate(*example, "lock", mode="fixture") == report


def test_primary_no_ild_support_and_raw_ratio_above_one(example):
    paths, _, _ = example
    for path in paths:
        users = read(path / "users.json")
        for records in users.values():
            for row in records.values():
                row.pop("ILD", None)
                row["watch_raw"] += 1
        save(path / "users.json", users)
        meta = read(path / "manifest.json")
        meta["checksums"]["users.json"] = digest(path / "users.json")
        save(path / "manifest.json", meta)
    report = aggregate(*example, "lock", mode="fixture")
    assert report["primary"]["reading"] == "insufficient"
    assert report["primary"]["effects"]["ILD"]["value"] is None
    assert report["primary"]["effects"]["watch_raw"]["e2"] > 1


def test_all_three_exports_can_report_a_trade_off_without_reordering_seeds(example):
    paths, lock, mask = example
    for path in paths:
        users = read(path / "users.json")
        for policy, records in users.items():
            for row in records.values():
                row["ILD"] = 0.25 if policy.startswith("E7-") else 0.75
        save(path / "users.json", users)
        meta = read(path / "manifest.json")
        meta["checksums"]["users.json"] = digest(path / "users.json")
        save(path / "manifest.json", meta)
    report = aggregate(paths[::-1], lock, mask, "lock", mode="fixture")
    assert report["seed_order"] == [42, 73, 101]
    assert report["primary"]["reading"] == "trade_off"
    effects = report["primary"]["effects"]
    assert effects["watch_raw"]["relative_pct"] == pytest.approx(40)
    assert effects["ILD"]["value"] == -0.5
    assert effects["ILD"]["n"] == 2
    assert report["profiles_exhausting_catalogue"] == 0


@pytest.mark.parametrize(
    "change",
    [
        "seed",
        "reference",
        "support",
        "protocol_hash",
        "mode",
        "simulator",
        "checkpoints",
        "missing",
        "tampered",
        "nan",
        "horizon",
        "unsupported",
    ],
)
def test_reject_mixed_or_incomplete(example, change):
    paths, lock, mask = example
    path = paths[1]
    m = read(path / "manifest.json")
    if change in ("missing", "nan", "horizon", "unsupported", "tampered"):
        data = read(path / "users.json")
        row = data["E7-73"]["8"]
        if change == "missing":
            del data["E7-73"]["8"]
        elif change == "nan":
            row["watch_raw"] = "NaN"
        elif change == "horizon":
            row["horizon"] = 1
        elif change == "unsupported":
            row.pop("watch_raw")
        else:
            row["watch_raw"] = 0.12
        save(path / "users.json", data)
        if change != "tampered":
            m["checksums"]["users.json"] = digest(path / "users.json")
    else:
        m[change] = 42 if change == "seed" else "invalid"
    save(path / "manifest.json", m)
    with pytest.raises(ValueError):
        aggregate(paths, lock, mask, "lock", mode="fixture")
