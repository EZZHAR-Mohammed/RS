"""Offline notebook checks with synthetic control files. No GPU, external service or training."""

import base64
import hashlib
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from scripts import colab_ablations as app
from scripts.build_colab_ablations import CODE, CONFIG, OUTPUT


@pytest.fixture
def bundled(tmp_path):
    doc = json.loads(OUTPUT.read_bytes())
    assert doc["metadata"]["accelerator"] == "GPU" and doc["nbformat"] == 4
    code = ["".join(x["source"]) for x in doc["cells"] if x["cell_type"] == "code"]
    for cell in code:
        compile(cell, "notebook", "exec")
    assert Path(app.__file__).read_text(encoding="utf8").strip() in code[1]
    data = base64.b64decode(re.search('b64decode\\("""(.*?)"""', code[2], re.S)[1])
    assert hashlib.sha256(data).hexdigest() in code[2]
    with ZipFile(io.BytesIO(data)) as z:
        assert len(z.namelist()) == 18
        for name in z.namelist():
            assert name.startswith(("ai_engine/rec_lab/", "configs/")) or name == "reference.json"
            assert (tmp_path / name).resolve().is_relative_to(tmp_path)
        z.extractall(tmp_path)
    return app.read_json(tmp_path / "reference.json")


def test_standalone_code_and_data_allowlist(tmp_path, bundled):
    app.check_engine(tmp_path, bundled)
    assert (bundled["code_hash"], bundled["config_hash"]) == (CODE, CONFIG)
    assert set(bundled["partitions"]) == {"train", "val"}
    assert len(bundled["inputs"]) == 68
    assert all("test" not in k and "small" not in k for k in bundled["inputs"])
    archive = tmp_path / "extra.zip"
    with ZipFile(archive, "x") as z:
        z.writestr("data/processed/real/transitions/test/0.parquet", b"synthetic")
    with pytest.raises(ValueError, match="ZIP inattendu"):
        app.prepare_big(archive, tmp_path, bundled)
    assert not list((tmp_path / "data").rglob("*.parquet"))
    (tmp_path / "configs/full.yaml").write_text("batch: 32")
    with pytest.raises(ValueError):
        app.check_engine(tmp_path, bundled)


def test_nine_jobs_no_previous_models_and_unique():
    assert app.select_jobs("E8, E3, E6", "42,73,101", 0) == list(app.ALL)
    assert len({app.run_id(*pair) for pair in app.ALL}) == 9
    assert app.select_jobs("e6", "101", 1) == [("E6", 101)]
    for names, seeds, limit in (
        ("E7", "42", 1),
        ("E2", "73", 0),
        ("E8", "42,42", 0),
        ("E3", "2026", 0),
        ("E6", "42", -1),
    ):
        with pytest.raises(ValueError):
            app.select_jobs(names, seeds, limit)


def synthetic_outputs(storage, ref, model, seed):
    """Tiny test doubles for metadata and checkpoint validation, only within pytest's tmp_path."""
    sig = dict(app.signature(ref, model, seed), runtime=ref["runtime"])
    folder = storage / "runs" / sig["run_id"]
    folder.mkdir(parents=True)
    for name in app.run_files(model):
        (folder / name).write_bytes(b"synthetic test only")
    (folder / "config.yaml").write_text(json.dumps(ref["config"]))
    stages = ["pretrain", "judge"] + ([] if model == "E3" else ["ahsa"]) + ["cql"]
    logs = [
        dict(stage=s, epoch=ep, split=g, value=1.0)
        for s in stages
        for ep in (1, 2)
        for g in ("train", "val")
    ]
    (folder / "logs.jsonl").write_text("\n".join(map(json.dumps, logs)))
    net = {"test": torch.zeros(1)}
    torch.save(net, folder / "checkpoint_best.pt")
    torch.save(
        dict(
            signature=sig,
            optimizer={},
            scheduler={},
            target={},
            net=net,
            rng=None,
            cuda_rng=None,
            partial={},
            step=len(logs),
            epoch=1,
            phase=len(stages) - 1,
        ),
        folder / "checkpoint_last.pt",
    )
    summary = {k: ref[k] for k in ("train_n", "val_n", "train_users", "val_users")}
    summary.update(seconds=1, best_loss=1.0)
    progress = dict(run_id=sig["run_id"], stage="cql", split="val", epoch=2, seen=ref["val_n"])
    m = dict(
        **sig,
        **summary,
        config=ref["config"],
        sources=ref["sources"],
        epochs=2,
        device="cuda",
        peak_cuda_bytes=1,
        best_sha256=app.sha(folder / "checkpoint_best.pt"),
    )
    for name, data in (("manifest", m), ("summary", summary), ("progress", progress)):
        (folder / f"{name}.json").write_text(json.dumps(data))
    return folder


def test_resumption_and_corruption_guards(tmp_path, bundled):
    pair = ("E6", 42)
    assert app.inspect_run(tmp_path, bundled, *pair) == "nouveau"
    folder = synthetic_outputs(tmp_path, bundled, *pair)
    assert app.inspect_run(tmp_path, bundled, *pair) == "terminé"
    (folder / "checkpoint_best.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        app.export_runs(tmp_path, bundled)
    (folder / "manifest.json").rename(folder / "interrupted.json")
    assert app.inspect_run(tmp_path, bundled, *pair, for_resume=False) == "reprise"
    ck = folder / "checkpoint_last.pt"
    state = torch.load(ck, weights_only=True, map_location="cpu")
    state["signature"]["runtime"]["torch"] = "incompatible"
    torch.save(state, ck)
    with pytest.raises(ValueError, match="environnement"):
        app.inspect_run(tmp_path, bundled, *pair)
    (folder / "checkpoint_last.pt").rename(folder / "other.pt")
    with pytest.raises(ValueError, match="incomplet"):
        app.inspect_run(tmp_path, bundled, *pair)


def test_partial_and_complete_exports_are_isolated(tmp_path, bundled):
    storage = tmp_path / "storage"
    assert app.export_runs(storage, bundled) is None
    for i, pair in enumerate(app.ALL):
        synthetic_outputs(storage, bundled, *pair)
        if i == 0:
            partial = app.export_runs(storage, bundled)
            with ZipFile(partial) as z:
                assert not json.loads(z.read("index.json"))["complete"]
    (storage / "runs/colab-full-E7-42").mkdir()
    complete = app.export_runs(storage, bundled)
    assert partial.is_file() and complete != partial and app.export_runs(storage, bundled) == complete
    with ZipFile(complete) as z:
        index = json.loads(z.read("index.json"))
        assert index["complete"] and len(index["runs"]) == 9 and len(z.namelist()) == 106
        assert all("E2-" not in f and "E7-" not in f for f in z.namelist())
        assert sum(f.endswith("/ahsa.pt") for f in z.namelist()) == 6
        assert all(hashlib.sha256(z.read(f)).hexdigest() == h for f, h in index["checksums"].items())


def test_launcher_skips_finished_resumes_and_limits_session(tmp_path, bundled, monkeypatch):
    storage = tmp_path / "storage"
    args = (tmp_path, storage, bundled, list(app.ALL), 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU"):
        app.launch(*args)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    statuses = iter(["terminé", "reprise", "terminé", "nouveau"])
    monkeypatch.setattr(app, "inspect_run", lambda *args: next(statuses))
    calls = []

    def worker(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["cwd"] == tmp_path
        assert kwargs["env"]["RECLAB_DEVICE"] == "cuda"
        assert kwargs["env"]["ARTIFACT_ROOT"] == str(storage)
        assert kwargs["env"]["DATA_ROOT"] == str(tmp_path / "data")
        assert "'full'" in cmd[3]
        out = storage / "runs" / cmd[-2]
        out.mkdir(parents=True)
        (out / "manifest.json").write_text(
            json.dumps(dict(hardware="fixture", seconds=1, peak_cuda_bytes=1))
        )
        return SimpleNamespace(stdout=io.StringIO(), wait=lambda: 0, poll=lambda: 0)

    monkeypatch.setattr(app.subprocess, "Popen", worker)
    app.launch(*args)
    assert len(calls) == 1
    assert calls[0][-4:] == ["E8", "73", "colab-full-E8-73", "reprise"]
