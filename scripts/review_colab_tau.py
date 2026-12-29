"""Reproduce the archived tau-v1 validation on Big only. No training or policy import."""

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
from ai_engine.rec_lab.common import fingerprint, folder, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.evaluation.metrics import ci
from ai_engine.rec_lab.evaluation.validation import partitioned, validation_split
from scripts import build_colab_tau as build
from scripts import colab_tau as tau
from scripts.exposure_tau import active_nodes

ARCHIVE = Path("tau-v1-20261229T150459Z-1-001.zip")
DRIVE_SHA = "3b427050b0c89b0ea41b6533845fcc202b75b9de58af80e795a95e75919a5b57"
EXPORT = "tau-v1/exports/RecLab-Tau-E7-42-cc3d17626a4b.zip"
EXPORT_SHA = "9dcf0a461c2e17750fa3c8864272657e9895e95dba7f01c7fbaf45226e90acb6"
SAMPLE = "a9a606cf4478ee5665eca048f2e73ff60c0d34c83c143c6881de48555a47e039"
FILES = (*tau.OUTPUTS, "manifest.json")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def members(data: bytes, expected: list[str]) -> dict[str, bytes]:
    with ZipFile(io.BytesIO(data)) as z:
        if sorted(z.namelist()) != sorted(expected) or sum(i.file_size for i in z.infolist()) > 2**20:
            raise ValueError("Inventaire ZIP incorrect")
        return {k: z.read(k) for k in expected}


def unpack(path: Path) -> dict[str, bytes]:
    if path.is_symlink() or path.stat().st_size > 2**20:
        raise ValueError("Source inattendue")
    data = path.read_bytes()
    if sha(data) == DRIVE_SHA:
        base = f"tau-v1/{tau.RUN}/"
        drive = members(data, [EXPORT, *(base + k for k in FILES)])
        data = drive[EXPORT]
    else:
        drive = None
    if sha(data) != EXPORT_SHA:
        raise ValueError("Empreinte différente de l’export reçu")
    raw = members(data, [*FILES, "index.json"])
    if drive and any(drive[base + k] != raw[k] for k in FILES):
        raise ValueError("Copies divergentes")
    hashes = {k: sha(raw[k]) for k in FILES}
    index = dict(run_id=tau.RUN, mode="real", stage="ahsa", complete=True, checksums=hashes)
    if json.loads(raw["index.json"]) != index or not EXPORT.endswith(fingerprint(index)[:12] + ".zip"):
        raise ValueError("Index incorrect")
    return raw


def signature() -> dict:
    with ZipFile(io.BytesIO(build.package())) as z:
        ref = json.loads(z.read("reference.json"))
        sig = tau.signature(ref, True)
        sig["code"] = sha(z.read("run_tau.py"))
    for key in ("feature_manifest.json", "split_manifest.json", "items.parquet", "text.npy"):
        value = digest(root(True) / key)
        if value not in (ref["inputs"][key], ref["alternate"].get(key)):
            raise ValueError("Entrée Big incompatible " + key)
    return sig


def load_heads(source: Path, sig: dict) -> tuple:
    summary = tau.verify_completed(source, sig)
    last = tau.safe_load(source / "checkpoint_last.pt")
    weights = tau.safe_load(source / "ahsa_best.pt")
    opt = last["optimizer"]
    if (
        summary["selected"]["epoch"] != 2
        or not tau.same(weights, last["ahsa"])
        or last["scheduler"]["last_epoch"] != 2
        or last["scheduler"]["gamma"] != 0.95
        or last["progress"]["seconds"] != summary["seconds"]
        or opt["param_groups"][0]["params"] != [0]
        or opt["state"][0]["exp_avg"].ndim
        or len(opt["state"]) != len(weights)
    ):
        raise ValueError("État final incompatible avec l’époque sélectionnée")
    net, m = engine(True, tau.PARENT)
    if m["best_sha256"] != tau.PARENT_SHA or any(
        m[k] != sig[k]
        for k in ("partitions", "config", "code_hash", "train_n", "val_n", "train_users", "val_users")
    ):
        raise ValueError("Référence locale incompatible")
    net.eval().requires_grad_(False)
    new = deepcopy(net.ahsa, {id(net.ahsa.cat): net.ahsa.cat})
    new.load_state_dict(weights, strict=True)
    if not math.isclose(math.exp(new.global_log.item()), summary["selected"]["base"]):
        raise ValueError("Base globale incorrecte")
    return net, new, summary


def components(head, z: torch.Tensor, active: torch.Tensor) -> Counter:
    """Sensitivity of the lower bound to removing a single term, at fixed weights."""
    i, j = active.nonzero(as_tuple=True)
    user = head.user(z)[i, 0]
    category = head.delta.weight[:, 0][head.cat.parents].sum(-1)[j]
    interaction = (head.profile(z) @ head.node.weight.T)[i, j]
    raw = head.global_log + user + category + interaction
    reconstructed = raw.clamp(math.log(15), math.log(3600)).exp().clamp(15, 3600)
    if not torch.allclose(reconstructed, head.taus(z)[i, j], rtol=1e-6, atol=0):
        raise ValueError("Décomposition incohérente")
    totals = Counter(raw_log=float(raw.double().sum()), active=len(i))

    def low(v):
        return int((v <= math.log(15 * (1 + 1e-6))).sum())

    for key, term in (("user", user), ("category", category), ("interaction", interaction)):
        totals[key] = float(term.double().sum())
        totals["floor_without_" + key] = low(raw - term)
    totals["floor_global_and_category"] = low(head.global_log + category)
    totals["floor_base_180"] = low(raw - head.global_log + math.log(180))
    return totals


def compare(actual: dict, logged: dict) -> None:
    for key in ("n", "lower", "upper", "states", "all_lower", "q05_median_q95_s"):
        if actual[key] != logged[key]:
            raise ValueError("Divergence des temps " + key)
    for name, group in actual["errors"].items():
        target = logged["errors"][name]
        if group["n"] != target["n"] or any(abs(group[k] - target[k]) > 1e-6 for k in ("mae", "bias")):
            raise ValueError("Divergence de validation " + name)


@torch.inference_mode()
def validate(net, new, sig: dict, dest: Path) -> dict:
    val = validation_split(True, [sig])
    train = tau.Split(root(True), "train", sig["config"])
    if (
        train.hashes != sig["partitions"]["train"]
        or train.n != sig["train_n"]
        or train.users != sig["train_users"]
    ):
        raise ValueError("Train Big différent")
    torch.set_num_threads(2)
    cat = new.cat
    heads = {"reference": net.ahsa, "corrected": new}
    stats = {k: tau.counter() for k in heads}
    terms = Counter()
    sample = hashlib.sha256()
    paired = {}
    fixed = {}
    for seconds in (15, 30, 60, 180):
        h = deepcopy(new, {id(cat): cat})
        h.variant = "E5"
        h.cfg = dict(h.cfg, tau=seconds)
        fixed[seconds] = h
    errors = Counter()
    mse = 0.0
    for p, ds in enumerate(partitioned(val), 1):
        sample.update(ds.x.numpy().tobytes())
        users, inverse = np.unique(ds.x[:, 0].numpy(), return_inverse=True)
        diffs = []
        for idx in torch.arange(ds.n).split(val.cfg["batch"]):
            if (dest / "cancel.flag").exists():
                raise SystemExit("Audit interrompu")
            s = ds.state(idx)
            ids = s["action"][:, None]
            z, e, _, logits, _ = net.encoder(s, ids)
            past = s["hist"][:, -20:]
            active = active_nodes(cat.nodes, past, len(cat.names))
            current = cat.nodes[s["action"]].flatten(1)
            rare = cat.support[current].masked_fill(current == 0, torch.inf).amin(1) <= 100
            recent = (
                ((cat.roots[s["action"]][:, None] * cat.roots[past]).sum(-1) > 0)
                & (s["elapsed"][:, -20:] <= 60)
            ).any(1)
            args = (s, ids, z, e, logits)
            err = {}
            for name, h in heads.items():
                err[name] = h(*args)[0][:, 0] - s["y"]
                tau.add_stats(
                    stats[name],
                    h.taus(z).numpy(),
                    active.numpy(),
                    err[name].numpy(),
                    rare.numpy(),
                    recent.numpy(),
                )
            mse += float(err["corrected"].double().square().sum())
            diffs.append((err["corrected"].abs() - err["reference"].abs()).numpy())
            terms.update(components(new, z, active))
            for seconds, h in fixed.items():
                errors[seconds] += float((h(*args)[0][:, 0] - s["y"]).double().abs().sum())
        if any(u in paired for u in users):
            raise ValueError("Profil partagé entre partitions")
        deltas = np.bincount(inverse, weights=np.concatenate(diffs)) / np.bincount(inverse)
        paired.update(zip(users, deltas, strict=True))
        print(f"Big val {p}/{len(val.files)} · {len(paired)} profils", flush=True)
    result = {k: tau.finish(v) for k, v in stats.items()}
    n = terms.pop("active")
    if (
        sample.hexdigest() != SAMPLE
        or n != result["corrected"]["n"]
        or len(paired) != sig["val_users"]
        or result["corrected"]["errors"]["all"]["n"] != val.n
    ):
        raise ValueError("Échantillon incorrect")
    return dict(
        **result,
        sample_sha256=sample.hexdigest(),
        val_users=len(paired),
        base_s={k: math.exp(v.global_log.item()) for k, v in heads.items()},
        corrected_loss=mse / val.n + float(new.shrink()) * sig["config"]["shrinkage"],
        means_active={k: v / n for k, v in terms.items()},
        fixed_seconds_mae={str(k): v / val.n for k, v in errors.items()},
        paired_user_delta_mae=dict(
            mean_low_high=ci(list(paired.values()), 2026, 1000), bootstrap=1000, seed=2026
        ),
    )


def run(path: Path, dest: Path) -> None:
    start = time.perf_counter()
    raw = unpack(path)
    sig = signature()
    if json.loads(raw["protocol.json"]) != sig:
        raise ValueError("Signature incorrecte")
    source = dest / "source"
    dest.mkdir(parents=True, exist_ok=False)
    source.mkdir()
    for key, data in raw.items():
        with (source / key).open("xb") as f:
            f.write(data)
    net, new, summary = load_heads(source, sig)
    print("Contrôles de l’archive et rechargement réussis", flush=True)
    result = validate(net, new, sig, dest)
    row = summary["selected"]
    for name in ("reference", "corrected"):
        compare(result[name], row[name])
    if abs(result["corrected_loss"] - row["loss"]) > 1e-6:
        raise ValueError("Perte différente")
    report = dict(
        run_id=tau.RUN,
        mode="real",
        split="val",
        stage="ahsa",
        seed=42,
        archive_sha256=digest(path),
        export_sha256=EXPORT_SHA,
        signature=fingerprint(sig),
        selected_epoch=row["epoch"],
        colab_runtime=summary["runtime"],
        colab_seconds=summary["seconds"],
        steps=summary["steps"],
        torch=str(torch.__version__),
        numpy=np.__version__,
        device="cpu",
        elapsed_seconds=time.perf_counter() - start,
        **result,
    )
    save(dest / "report.json", report)
    save(
        dest / "manifest.json",
        dict(
            script=digest(Path(__file__)),
            parent_sha256=tau.PARENT_SHA,
            checksums={
                **{"source/" + k: sha(v) for k, v in raw.items()},
                "report.json": digest(dest / "report.json"),
            },
        ),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--dest", type=Path, default=folder(tau.RUN, "tau_audits"))
    args = parser.parse_args()
    run(args.archive, args.dest)
