"""Receive the specific three-arm Colab export and re-evaluate frozen heads on Big val only."""

import argparse
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_engine.rec_lab.bridge import engine
from ai_engine.rec_lab.common import fingerprint, folder, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.validation import partitioned, validation_split
from ai_engine.rec_lab.training.engine import networks, setup
from scripts import build_colab_tau_v2 as build
from scripts import colab_tau_v2 as trial
from scripts import review_colab_tau as prior

ID = "colab-tau-42-v2"
ARCHIVE = Path("tau-v2-20261229T165306Z-1-001.zip")
DRIVE_SHA = "de60591656e71e3c86f2dae1ee80c91f3a208655ebe973ef30f8e41c92c5dd25"
EXPORT = "tau-v2/exports/RecLab-Tau-V2-42-146f4bc896b7.zip"
EXPORT_SHA = "1aff6f1201c01b4060aa4db11ff8e793b6b07b20633d6f0e76ab78ac76243065"
NOTEBOOK_SHA = "c86a229b8ac06c560707759b05a3a0fd91331158b8ef3f034763417cb3392114"
FILES = [f"{arm}/{k}" for arm in trial.ARMS for k in trial.FILES]
core = trial.core


def unpack(path: Path) -> dict[str, bytes]:
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 2**21:
        raise ValueError("Archive absente ou non conforme")
    raw = path.read_bytes()
    drive = None
    if prior.sha(raw) == DRIVE_SHA:
        names = [EXPORT, *("tau-v2/" + k for k in FILES)]
        with ZipFile(io.BytesIO(raw)) as z:
            if sorted(z.namelist()) != sorted(names) or sum(i.file_size for i in z.infolist()) > 2**21:
                raise ValueError("Inventaire Drive inattendu")
            drive = {k: z.read(k) for k in names}
            raw = drive[EXPORT]
    if prior.sha(raw) != EXPORT_SHA:
        raise ValueError("Empreinte différente du ZIP reçu")
    files = prior.members(raw, [*FILES, "index.json", "comparison.json"])
    if drive and any(drive["tau-v2/" + k] != files[k] for k in FILES):
        raise ValueError("Copies Drive divergentes")
    index = dict(
        version=2,
        mode="real",
        stage="ahsa",
        arms=list(trial.ARMS),
        complete=True,
        checksums={k: prior.sha(v) for k, v in files.items() if k != "index.json"},
    )
    if json.loads(files["index.json"]) != index or not EXPORT.endswith(fingerprint(index)[:12] + ".zip"):
        raise ValueError("Index incorrect")
    return files


def reference() -> dict:
    if digest(build.OUTPUT) != NOTEBOOK_SHA or prior.sha(build.notebook_bytes()) != NOTEBOOK_SHA:
        raise ValueError("Notebook incompatible")
    with ZipFile(io.BytesIO(build.package())) as z:
        ref = json.loads(z.read("reference.json"))
    for key, expected in ref["inputs"].items():
        if digest(root(True) / key) not in (expected, ref["alternate"].get(key)):
            raise ValueError("Entrée Big différente " + key)
    return ref


def compare_intervals(actual, expected, tol):
    if actual.keys() != expected.keys():
        raise ValueError("Comparaisons manquantes")
    for k, v in expected.items():
        if not np.allclose(actual[k], v, atol=tol, rtol=0):
            raise ValueError("Écarts appariés incompatibles " + k)


def receive(files: dict, source: Path, ref: dict):
    for name, raw in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    report = read(source / "comparison.json")
    if (report["mode"], report["split"], report["stage"], report["seed"], report["bootstrap"]) != (
        "real",
        "val",
        "ahsa",
        42,
        trial.BOOTSTRAP,
    ) or not report["same_runtime"]:
        raise ValueError("Campagne incompatible")
    net, meta = engine(True, core.PARENT)
    if meta["best_sha256"] != core.PARENT_SHA or meta["partitions"] != ref["partitions"]:
        raise ValueError("Parent incorrect")
    net.eval().requires_grad_(False)
    setup(42)
    initial = networks(net.ahsa.cat, ref["config"], "E7").ahsa
    orig_hash = trial.tensor_hash(initial.head.state_dict())
    heads, profiles = {}, {}
    common = set()
    deviation = 0.0
    for arm in trial.ARMS:
        path = source / arm
        sig = trial.signature(ref, arm, True)
        summary = trial.verify(path, sig)
        if summary != report["arms"][arm]:
            raise ValueError("Bilan différent du manifeste")
        common.add((summary["initial_prediction_sha256"], fingerprint(summary["runtime"])))
        last = core.safe_load(path / "checkpoint_last.pt")
        best = core.safe_load(path / "ahsa_best.pt")
        profiles[arm] = last["progress"]["best_profiles"]
        h = trial.Trial(initial, arm)
        trained = [k for k, v in h.named_parameters() if v.requires_grad]
        expected = {i for i, k in enumerate(h.state_dict()) if k in trained}
        opt = last["optimizer"]
        if (
            trained != summary["trained_parameters"]
            or set(opt["state"]) != expected
            or opt["param_groups"][0]["params"] != [0]
            or last["scheduler"]["_last_lr"] != [0.0009025] * 2
        ):
            raise ValueError("Paramètres de l’optimiseur incompatibles")
        for k, v in h.state_dict().items():
            if k not in trained:
                deviation = max(deviation, float((v - best[k]).abs().max()))
                if deviation > 1e-7 or not torch.equal(best[k], last["ahsa"][k]):
                    raise ValueError("Poids gelés différents")
        h.load_state_dict(best, strict=True)
        heads[arm] = h.eval().requires_grad_(False)
        if not math.isclose(math.exp(h.global_log.item()), summary["selected"]["base"], rel_tol=1e-6):
            raise ValueError("Base incompatible")
        print(arm, "validé · époque", summary["selected"]["epoch"], flush=True)
    if len(common) != 1:
        raise ValueError("Conditions initiales ou environnements différents")
    for arm in trial.ARMS[1:]:
        compare_intervals(
            trial.paired(profiles["v2"], profiles[arm]), report["v2_minus_control"][arm], 1e-12
        )
    init = dict(cpu_sha256=orig_hash, colab_sha256=next(iter(common))[0], max_abs_frozen=deviation)
    return net, heads, profiles, report, init


def effects(head, z, active, times):
    i, j = active.nonzero(as_tuple=True)
    base = head.global_log + head.delta.weight[:, 0][head.cat.parents].sum(-1)[j]
    user = trial.CAP * torch.tanh(head.user(z)[:, 0] / trial.CAP)
    cross = (head.profile(z) @ head.node.weight.T)[i, j]
    full = base + user[i] + cross
    expected = full.clamp(math.log(15), math.log(3600)).exp().clamp(15, 3600)
    if not torch.allclose(expected, times[i, j], rtol=2e-6, atol=0):
        raise ValueError("Décomposition des temps incohérente")
    counts = Counter(
        n=len(i),
        shared_log_sum=float(user[i].double().sum()),
        cross_abs_sum=float(cross.abs().double().sum()),
    )
    for name, x in (("no_cross", base + user[i]), ("no_user", base + cross), ("base_category", base)):
        counts[name + "_low"] = int((x <= math.log(15 * (1 + 1e-6))).sum())
        counts[name + "_high"] = int((x >= math.log(3600 * (1 - 1e-6))).sum())
    return counts


def accumulate(stats, mask, err):
    e = err[mask].double()
    stats.update(n=len(e), sae=float(e.abs().sum()), sse=float(e.square().sum()))


@torch.inference_mode()
def validate(net, heads, val, dest):
    torch.set_num_threads(2)
    cat = net.ahsa.cat
    # Counterfactuals on the selected V2 head only. Leave all sensitivity weights intact.
    no_cross = deepcopy(heads["v2"], {id(cat): cat})
    no_cross.node.weight.zero_()
    no_shared = deepcopy(heads["v2"], {id(cat): cat})
    no_shared.user.weight.zero_()
    models = {**heads, "reference": net.ahsa, "no_cross": no_cross, "no_user": no_shared}
    profiles = {arm: trial.ProfileErrors({}, val.users) for arm in models}
    original = {arm: core.counter() for arm in [*heads, "reference"]}
    groups = {arm: {k: Counter() for k in ("recent", "later", "unmatched", "rare")} for arm in models}
    counter = Counter()
    checksum = hashlib.sha256()
    ids = set()
    for part, ds in enumerate(partitioned(val)):
        checksum.update(ds.x.numpy().tobytes())
        users = ds.x[:, 0].unique().tolist()
        if ids.intersection(users):
            raise ValueError("Profil partagé")
        ids.update(users)
        for idx in torch.arange(ds.n).split(val.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit("Pause de la validation")
            s = ds.state(idx)
            current = s["action"]
            actions = current[:, None]
            z, e, _, logits, _ = net.encoder(s, actions)
            past = s["hist"][:, -20:]
            active = prior.active_nodes(cat.nodes, past, len(cat.names))
            nodes = cat.nodes[current].flatten(1)
            rare = cat.support[nodes].masked_fill(nodes == 0, torch.inf).amin(1) <= 100
            shared = (cat.roots[current][:, None] * cat.roots[past]).sum(-1) > 0
            recent = (shared & (s["elapsed"][:, -20:] <= 60)).any(1)
            matched = shared.any(1)
            masks = dict(rare=rare, recent=recent, later=matched & ~recent, unmatched=~matched)
            for arm, h in models.items():
                err = h(s, actions, z, e, logits)[0][:, 0] - s["y"]
                profiles[arm].record(ds, idx, part, err.double())
                for key, mask in masks.items():
                    accumulate(groups[arm][key], mask, err)
                if arm in original:
                    times = h.taus(z)
                    core.add_stats(
                        original[arm],
                        times.numpy(),
                        active.numpy(),
                        err.numpy(),
                        rare.numpy(),
                        recent.numpy(),
                    )
                    if arm == "v2":
                        counter.update(effects(h, z, active, times))
        print("Big val", part + 1, "/ 32 ·", len(ids), "profils", flush=True)
    if (
        len(ids) != val.users
        or checksum.hexdigest() != prior.SAMPLE
        or any(fingerprint(p.parts) != trial.SHARD_FINGERPRINT for p in profiles.values())
    ):
        raise ValueError("Population différente")
    data = {k: core.finish(v) for k, v in original.items()}
    data["fixed30"]["q05_median_q95_s"] = [30.0] * 3
    return data, groups, dict(counter), {k: p.values for k, p in profiles.items()}


def run(archive: Path, dest: Path):
    start = time.perf_counter()
    files = unpack(archive)
    ref = reference()
    dest.mkdir(parents=True, exist_ok=False)
    net, heads, profiles, report, init = receive(files, dest / "source", ref)
    val = validation_split(True, [ref])
    results, groups, terms, rows = validate(net, heads, val, dest)
    data = dict(
        mode="real",
        split="val",
        seed=42,
        archive=digest(archive),
        export=EXPORT_SHA,
        sample=prior.SAMPLE,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device="cpu",
        elapsed_s=time.perf_counter() - start,
        initialization=init,
        results=results,
        groups=groups,
        effects=terms,
        regularizers={k: float(v.shrink().detach()) * val.cfg["shrinkage"] for k, v in heads.items()},
    )
    save(dest / "validation.json", data)
    with (dest / "profiles.npz").open("xb") as stream:
        np.savez_compressed(stream, **{k: v.numpy() for k, v in rows.items()})
    save(
        dest / "manifest.json",
        dict(
            script=digest(Path(__file__)),
            notebook=NOTEBOOK_SHA,
            checksums={
                **{"source/" + k: prior.sha(v) for k, v in files.items()},
                "profiles.npz": digest(dest / "profiles.npz"),
                "validation.json": digest(dest / "validation.json"),
            },
        ),
    )
    print("Mesures brutes disponibles", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--dest", type=Path, default=folder(ID, "tau_audits"))
    args = parser.parse_args()
    run(args.archive, args.dest)
