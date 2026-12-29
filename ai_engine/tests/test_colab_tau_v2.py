"""Offline tau V2 notebook tests. Only the explicitly labelled fixture test runs optimization."""

import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from ai_engine.rec_lab.models.saturation import AHSA
from scripts import colab_tau_v2 as trial
from scripts.build_colab_tau_v2 import OUTPUT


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
        assert z.testzip() is None and len(z.namelist()) == 20
        for k in z.namelist():
            assert (tmp_path / k).resolve().is_relative_to(tmp_path)
            assert k.endswith((".py", ".yaml", ".json"))
        z.extractall(tmp_path)
    return cells


def test_v2_no_private_inputs_or_legacy_outputs(bundle, tmp_path):
    ref = json.loads((tmp_path / "reference.json").read_bytes())
    assert ref["parent_sha256"] == trial.core.PARENT_SHA
    assert set(ref["partitions"]) == {"train", "val"} and len(ref["inputs"]) == 68
    for name, module in (("run_tau", trial.core), ("run_tau_v2", trial)):
        assert (tmp_path / (name + ".py")).read_text(encoding="utf8") == Path(module.__file__).read_text(
            encoding="utf8"
        )
    assert 'ACTION = "Entraîner"' in bundle[0] and "run_tau_v2.py" in bundle[1]
    assert 'storage = home / "tau-v2"' in bundle[3]
    assert 'run_tau("check")' in bundle[3] and 'run_tau("fit")' in bundle[4]
    assert 'run_tau("export")' in bundle[5]
    assert "comparison.json" in bundle[5]
    assert len({trial.signature(ref, k, True)["run_id"] for k in trial.ARMS}) == 3


def heads():
    cat = SimpleNamespace(
        names=["pad", "parent", "child"], parents=torch.tensor([[0, 0], [1, 0], [1, 2]])
    )
    cfg = dict(tau=180, tau_min=15, tau_max=3600, d=1)
    initial = AHSA(cat, cfg, "E7")
    with torch.no_grad():
        initial.profile.weight.zero_()
        initial.user.weight.fill_(1.0)
        initial.delta.weight[1:, 0] = torch.tensor([-0.2, 0.1])
    return [trial.Trial(initial, k) for k in trial.ARMS]


def test_v2_gradients_and_controls():
    v2, fixed, category = heads()
    z = torch.tensor([[-100.0], [0.0], [100.0]])
    base = 180 * math.exp(-0.1)
    torch.testing.assert_close(v2.taus(z)[:, 2], torch.tensor([base / 2, base, base * 2]))
    torch.testing.assert_close(category.taus(z)[:, 2], torch.full((3,), base))
    assert torch.all(fixed.taus(z) == 30)
    v2.taus(torch.tensor([[0.25]]))[0, 2].backward()
    assert v2.user.weight.grad.item() > 0
    assert (v2.delta.weight.grad[1:] > 0).all()
    for k in (fixed, category):
        assert not k.user.weight.requires_grad and not k.node.weight.requires_grad
        assert trial.core.same(k.head.state_dict(), v2.head.state_dict())
    assert not fixed.global_log.requires_grad and category.global_log.requires_grad
    with torch.no_grad():
        v2.global_log.fill_(-20)
        assert torch.allclose(v2.taus(z), torch.full((3, 3), 15.0))
        category.global_log.fill_(40)
        assert torch.allclose(category.taus(z), torch.full((3, 3), 3600.0))
    with pytest.raises(ValueError):
        trial.Trial(v2, "unknown")


def test_paired_weights_and_alignment(monkeypatch):
    monkeypatch.setattr(trial, "BOOTSTRAP", dict(seed=2026, replicates=20))
    a = torch.tensor([[1.0, 0.0, 0.0], [3.0, 3.0, 3.0]], dtype=torch.float64)
    b = a.clone()
    b[:, 1:] = 0
    x = trial.paired(a, b)
    assert x["event_mse"][0] == 0.75 and x["user_mse"][0] == 0.5
    assert x == trial.paired(a, b)
    with pytest.raises(ValueError):
        trial.paired(a, b.flip(0))


def test_colab_tau_fixture_three_heads_interrupt_resume_and_export(bundle, tmp_path):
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
        timeout=160,
    )
    assert res.returncode == 0, res.stdout[-4000:]
    assert "THREE-HEADS-RESUME-PASS" in res.stdout


SYNTHETIC = r"""
from pathlib import Path
import json,torch,zipfile
import run_tau_v2 as w
from ai_engine.rec_lab.common import root,read,fingerprint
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

full=Path("full")
partial=Path("partial")
w.campaign(ref,source,full,True,False)
saved=w.core.snapshot
queue=[("v2","train"),("v2","val"),("fixed30","val"),("category","train")]
def interrupt(*args):
    saved(*args)
    state=args[-2]
    if queue and (args[1]["arm"],state["split"])==queue[0] and state["seen"]>0:
        queue.pop(0)
        raise InterruptedError
w.core.snapshot=interrupt
for _ in range(4):
    try:
        w.campaign(ref,source,partial,True,False)
        raise AssertionError("Interruption manquée")
    except InterruptedError:
        pass
assert not queue
try:
    w.export(partial,ref,False)
    raise AssertionError("Export partiel accepté")
except ValueError:
    pass
w.campaign(ref,source,partial,True,False)
w.campaign(ref,source,partial,True,False)
for arm in w.ARMS:
    left,right=full/arm,partial/arm
    assert read(left/"epochs.json")==read(right/"epochs.json")
    assert w.core.same(w.core.safe_load(left/"ahsa_best.pt"),w.core.safe_load(right/"ahsa_best.pt"))
    def profile(d):
        return w.core.safe_load(d/"checkpoint_last.pt")["progress"]["best_profiles"]
    assert torch.equal(profile(left),profile(right))
    assert not any("critic" in k or "encoder" in k or "judge" in k for k in w.core.safe_load(right/"ahsa_best.pt"))
    try:
        w.verify(right,w.signature(ref,w.ARMS[(w.ARMS.index(arm)+1)%3],False))
        raise AssertionError("Protocole croisé accepté")
    except ValueError:
        pass
out=w.export(partial,ref,False)
assert w.export(partial,ref,False)==out
with zipfile.ZipFile(out) as z:
    index=json.loads(z.read("index.json"))
    assert z.testzip() is None and len(z.namelist())==20 and index["mode"]=="fixture"
    assert all(w.hashlib.sha256(z.read(k)).hexdigest()==v for k,v in index["checksums"].items())
    comp=json.loads(z.read("comparison.json"))
    assert set(comp["v2_minus_control"])=={"fixed30","category"}
    assert comp["arms"]["fixed30"]["selected"]["corrected"]["q05_median_q95_s"]==[30.]*3
(partial/"category/ahsa_best.pt").write_bytes(b"bad")
try:
    w.export(partial,ref,False)
    raise AssertionError("Export altéré accepté")
except ValueError:
    pass
print("THREE-HEADS-RESUME-PASS")
"""
