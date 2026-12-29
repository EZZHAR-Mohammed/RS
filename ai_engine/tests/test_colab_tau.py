"""Offline contract tests for the weight-free E7-42 notebook."""

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from scripts import colab_ablations, colab_tau
from scripts.build_colab_tau import OUTPUT
from scripts.tau_pilot import optimizer_for


@pytest.fixture
def bundle(tmp_path):
    doc = json.loads(OUTPUT.read_bytes())
    assert doc["nbformat"] == 4 and doc["metadata"]["accelerator"] == "GPU"
    cells = ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 6
    for src in cells:
        compile(src, "notebook", "exec")
    data = base64.b64decode(re.search(r'b64decode\("""(.*?)"""', cells[2], re.S)[1])
    assert hashlib.sha256(data).hexdigest() in cells[2]
    with ZipFile(io.BytesIO(data)) as z:
        assert z.testzip() is None and len(z.namelist()) == 19
        for k in z.namelist():
            assert (tmp_path / k).resolve().is_relative_to(tmp_path)
            assert k.endswith((".py", ".yaml", ".json"))
        z.extractall(tmp_path)
    return cells


def test_notebook_only_contains_the_audited_big_engine_and_tau_worker(bundle, tmp_path):
    ref = colab_ablations.read_json(tmp_path / "reference.json")
    colab_ablations.check_engine(tmp_path, ref)
    assert ref["parent_sha256"] == colab_tau.PARENT_SHA
    assert set(ref["partitions"]) == {"train", "val"}
    assert len(ref["inputs"]) == 68
    assert (tmp_path / "run_tau.py").read_text(encoding="utf8") == Path(colab_tau.__file__).read_text(
        encoding="utf8"
    )
    assert 'ACTION = "Entraîner"' in bundle[0]
    assert 'run_tau("fit")' in bundle[4]
    assert 'run_tau("export")' in bundle[5]
    assert "colab-artifacts/runs/colab-full-E7-42/checkpoint_best.pt" in bundle[3]


def test_exemption_identical_to_the_pilot():
    layer = torch.nn.Module()
    layer.global_log = torch.nn.Parameter(torch.tensor(4.0))
    layer.rest = torch.nn.Linear(2, 2)
    cfg = {"lr": 0.001}
    assert colab_tau.adam(layer, cfg).state_dict() == optimizer_for(layer, "ahsa", "B", cfg).state_dict()


def test_unknown_parent_refused_before_loading(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise AssertionError("Unexpected deserialization")

    monkeypatch.setattr(torch, "load", fail)
    p = tmp_path / "parent.pt"
    p.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="Empreinte"):
        colab_tau.safe_load(p, colab_tau.PARENT_SHA)


def test_recovery_summary_counts_active_nodes_only():
    acc = colab_tau.counter()
    t = np.array([[20.0, 15.0, 3600.0], [50.0, 15.0, 15.0], [42.0, 42.0, 42.0]])
    active = np.array([[False, True, True], [False, True, False], [False] * 3])
    errors = np.array([0.1, 0.2, -0.3])
    colab_tau.add_stats(acc, t, active, errors, errors < 0, errors > 0)
    m = colab_tau.finish(acc)
    assert (m["n"], m["states"], m["all_lower"]) == (3, 2, 1)
    assert m["floor"] == pytest.approx(2 / 3)
    assert m["q05_median_q95_s"] == [15.0, 15.0, 3600.0]
    assert m["errors"]["all"]["mae"] == pytest.approx(0.2)
    assert m["errors"]["rare"]["mae"] == pytest.approx(0.3)
    assert m["errors"]["recent"]["n"] == 2


def test_colab_tau_fixture_interrupt_both_splits_and_export(bundle, tmp_path):
    env = dict(
        os.environ,
        DATA_ROOT=str(Path("data").resolve()),
        RECLAB_DEVICE="cpu",
        PYTHONPATH="",
        ARTIFACT_ROOT=str(tmp_path),
        PYTHONUTF8="1",
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", SYNTHETIC],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf8",
        timeout=120,
    )
    assert res.returncode == 0, res.stdout
    assert "CPU-RESUME-EXPORT-PASS" in res.stdout


SYNTHETIC = r"""
from pathlib import Path
import json,torch,zipfile
import run_tau as w
from ai_engine.rec_lab.common import root, read, fingerprint
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.training import engine
from ai_engine.rec_lab.training.stream import Split

data=root(False)
cfg=dict(read(Path("reference.json"))["config"],batch=32,checkpoint_interval=2)
ref=dict(config=cfg,config_hash=fingerprint(cfg),code_hash="synthetic",partitions={},
         split_hash=digest(data/"split_manifest.json"),feature_hash=digest(data/"feature_manifest.json"))
for name in ("train","val"):
    ds=Split(data,name,cfg)
    ref["partitions"][name]=ds.hashes
    ref[name+"_n"]=ds.n
    ref[name+"_users"]=ds.users
engine.setup(77)
cat=engine.Catalogue(data)
net=engine.networks(cat,cfg,"E7")
source=Path("synthetic.pt")
torch.save(net.state_dict(),source)
ref["parent_sha256"]=digest(source)
def run(dest):
    net,original,splits=w.prepare(ref,source,False)
    w.preflight(net,original,splits)
    return w.train(net,original,splits,ref,source,dest,False)

full=Path("continuous")
partial=Path("resumed")
a=run(full)
saved=w.snapshot
queue=["train","val"]
def interrupt(*args):
    saved(*args)
    state=args[-2]
    if queue and state["split"]==queue[0] and state["seen"]>0:
        queue.pop(0)
        raise InterruptedError
w.snapshot=interrupt
for _ in range(2):
    try:
        run(partial)
        raise AssertionError("Interruption manquée")
    except InterruptedError:
        pass
assert not queue
b=run(partial)
assert a["steps"]==b["steps"]>0
assert read(full/"epochs.json")==read(partial/"epochs.json")
assert w.same(w.safe_load(full/"ahsa_best.pt"),w.safe_load(partial/"ahsa_best.pt"))
assert run(partial)==b
sig=w.signature(ref,False)
out=w.export(partial,sig)
assert w.export(partial,sig)==out
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert set(z.namelist())==set(w.OUTPUTS)|{"manifest.json","index.json"}
    assert json.loads(z.read("index.json"))["mode"]=="fixture"
    assert not any("critic" in k or "encoder" in k or "judge" in k for k in w.safe_load(partial/"ahsa_best.pt"))
(partial/"ahsa_best.pt").write_bytes(b"damaged")
try:
    w.export(partial,sig)
    raise AssertionError("Export altéré accepté")
except ValueError:
    pass
print("CPU-RESUME-EXPORT-PASS",a["steps"])
"""
