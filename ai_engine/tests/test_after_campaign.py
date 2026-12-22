import os

import psutil
import pytest

from scripts import after_campaign as follow


def test_monitor_uses_original_process_and_complete_pairs():
    jobs = ["full-E7-42", "full-E2-42"]
    record = dict(
        pid=os.getpid(), started=psutil.Process().create_time(), jobs=jobs, completed=[], state="running"
    )
    assert follow.campaign_state(record, jobs) == "waiting"
    with pytest.raises(RuntimeError):
        follow.campaign_state(dict(record, started=0), jobs)
    with pytest.raises(RuntimeError):
        follow.campaign_state(dict(record, state="paused"), jobs)
    with pytest.raises(RuntimeError):
        follow.campaign_state(dict(record, state="completed"), jobs)
    with pytest.raises(ValueError):
        follow.campaign_state(dict(record, completed=jobs[::-1]), jobs)
    assert follow.campaign_state(dict(record, state="completed", completed=jobs), jobs) == "completed"


def test_monitor_validation_only():
    steps = follow.plan(["full-E7-42", "full-E2-42", "full-E7-101", "full-E2-101"])
    assert [step[1] for step in steps[:-1]] == ["validate", "readiness", "inspect"]
    assert steps[0][4:-2] == ["full-E2-42", "full-E7-42", "full-E2-101", "full-E7-101"]
    assert steps[1][4:-2] == ["full-E2-42", "full-E2-101"]
    assert steps[-1] == ["backend.app.index"]


@pytest.mark.parametrize("state", ["paused", "interrupted"])
def test_check_stopped_campaign_is_read_only(state, tmp_path, monkeypatch, capsys):
    jobs = [f"full-{model}-{seed}" for seed in (42, 73, 101) for model in ("E7", "E2")]
    monkeypatch.setattr(follow, "ART", tmp_path)
    campaign = tmp_path / "campaign.json"
    follow.save(campaign, dict(pid=0, started=0, run_id=jobs[0], state=state, jobs=jobs, completed=[]))
    original = campaign.read_bytes()
    follow.follow(True)
    assert f"{state} full-E7-42 0 / 6" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        follow.follow(False)
    assert campaign.read_bytes() == original
    assert list(tmp_path.iterdir()) == [campaign]


def test_monitor_refuses_existing_exports(monkeypatch, tmp_path):
    jobs = [f"full-{m}-{s}" for s in (42, 73, 101) for m in ("E7", "E2")]
    monkeypatch.setattr(follow, "ART", tmp_path)
    monkeypatch.setattr(follow, "folder", lambda name, sub: tmp_path / sub / name)
    follow.save(
        tmp_path / "campaign.json", dict(pid=0, started=0, jobs=jobs, completed=jobs, state="completed")
    )
    (tmp_path / "exports/full-main").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        follow.follow(False)
    assert not (tmp_path / "after_campaign.json").exists()
