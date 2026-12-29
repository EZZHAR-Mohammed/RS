"""Standalone worker for the E7-42 AHSA-only experiment in an isolated Colab workspace."""

import argparse
import hashlib
import io
import json
import math
import platform
import tempfile
import time
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from ai_engine.rec_lab.common import fingerprint, read, root, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.training import engine
from ai_engine.rec_lab.training.stream import Split

PARENT = "colab-full-E7-42"
PARENT_SHA = "f84b47ef03eaece86e250c5daa2bfc38487d9e778013823db53d55f0aa8bf924"
RUN = "colab-tau-E7-42-v1"
OUTPUTS = ("ahsa_best.pt", "checkpoint_last.pt", "epochs.json", "protocol.json", "summary.json")
BINS = 2048


def adam(head, cfg):
    return torch.optim.AdamW(
        [
            {"params": [head.global_log], "weight_decay": 0.0},
            {"params": [p for p in head.parameters() if p is not head.global_log], "weight_decay": 0.01},
        ],
        lr=cfg["lr"],
    )


def safe_load(path, expected=None):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024**2:
        raise ValueError(f"Checkpoint absent ou invalide {path}")
    data = path.read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Empreinte du checkpoint incorrecte. Vérifier la référence E7 graine 42.")
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def finite(weights):
    if not weights or any(
        not torch.is_tensor(x) or not torch.isfinite(x).all() for x in weights.values()
    ):
        raise ValueError("Poids vides ou non finis")


def same(a, b):
    return a.keys() == b.keys() and all(
        torch.equal(v.detach().cpu(), b[k].detach().cpu()) for k, v in a.items()
    )


def signature(ref, real):
    return dict(
        version=1,
        run_id=RUN if real else "synthetic-tau-42",
        mode="real" if real else "fixture",
        stage="ahsa",
        seed=42,
        parent=PARENT if real else "synthetic",
        parent_sha256=ref["parent_sha256"],
        frozen=["encoder", "judge"],
        init="fresh E7 AHSA",
        weight_decay={"global_log": 0.0, "other": 0.01},
        selection="minimum val MSE + shrinkage",
        code=digest(Path(__file__)),
        **{
            k: ref[k]
            for k in (
                "code_hash",
                "config",
                "config_hash",
                "feature_hash",
                "split_hash",
                "partitions",
                "train_n",
                "val_n",
                "train_users",
                "val_users",
            )
        },
    )


def device_info():
    device = engine.DEVICE
    return dict(
        device=str(device),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        hardware=torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        python=platform.python_version(),
        numpy=np.__version__,
    )


def prepare(ref, source, real=True):
    cfg = ref["config"]
    if real and (
        ref["parent_sha256"] != PARENT_SHA
        or (
            cfg["batch"],
            cfg["epochs"],
            cfg["checkpoint_interval"],
            cfg["tau"],
            cfg["short"],
            cfg["tau_min"],
            cfg["tau_max"],
        )
        != (192, 2, 500, 180, 20, 15, 3600)
    ):
        raise ValueError("Référence ou paramètres incompatibles")
    data = root(real)
    if (
        digest(data / "feature_manifest.json") != ref["feature_hash"]
        or digest(data / "split_manifest.json") != ref["split_hash"]
    ):
        raise ValueError("Manifestes incompatibles")
    splits = {}
    for name in ("train", "val"):
        ds = Split(data, name, cfg)
        if (
            ds.hashes != ref["partitions"][name]
            or ds.n != ref[name + "_n"]
            or ds.users != ref[name + "_users"]
        ):
            raise ValueError("Partitions non conformes " + name)
        splits[name] = ds
    base = safe_load(source, ref["parent_sha256"])
    finite(base)
    engine.setup(42)
    cat = engine.Catalogue(data)
    for name, x in vars(cat).items():
        if name != "available" and torch.is_tensor(x):
            setattr(cat, name, x.to(engine.DEVICE))
    # Match the exact initialization order of the original E7 campaign.
    net = engine.networks(cat, cfg, "E7").to(engine.DEVICE)
    original = deepcopy(net.ahsa, {id(cat): cat})
    if net.state_dict().keys() != base.keys() or any(
        t.shape != base[k].shape for k, t in net.state_dict().items()
    ):
        raise ValueError("Architecture de référence incompatible")
    for label, module in (("encoder", net.encoder), ("judge", net.judge), ("ahsa", original)):
        module.load_state_dict(
            {k.split(".", 1)[1]: v for k, v in base.items() if k.startswith(label + ".")}, strict=True
        )
    original.eval().requires_grad_(False)
    net.eval().requires_grad_(False)
    net.encoder.freeze()
    if not math.isclose(float(net.ahsa.global_log.exp()), cfg["tau"], rel_tol=1e-6):
        raise ValueError("Base initiale inattendue")
    return net, original, splits


def check_frozen(net, source, ref):
    base = safe_load(source, ref["parent_sha256"])
    for name in ("encoder", "judge"):
        weights = {k.split(".", 1)[1]: v for k, v in base.items() if k.startswith(name + ".")}
        if not same(net[name].state_dict(), weights):
            raise ValueError("Poids gelés modifiés")


def counter():
    return dict(
        n=0,
        lower=0,
        upper=0,
        states=0,
        all_lower=0,
        histogram=[0] * BINS,
        errors={k: [0, 0.0, 0.0] for k in ("all", "rare", "recent")},
    )


def add_stats(acc, tau, active, error, rare, recent):
    # Each active taxonomy node counts once per state. Padding is excluded.
    t = tau[active]
    if not np.isfinite(t).all() or np.any((t < 15) | (t > 3600)) or not np.isfinite(error).all():
        raise ValueError("Temps ou erreur non fini")
    low = tau <= 15 * (1 + 1e-6)
    acc["n"] += int(t.size)
    acc["lower"] += int((low & active).sum())
    acc["upper"] += int((t >= 3600 * (1 - 1e-6)).sum())
    valid = active.any(1)
    acc["states"] += int(valid.sum())
    acc["all_lower"] += int(((low | ~active).all(1) & valid).sum())
    bins = np.floor(np.log(t.astype(float) / 15) * BINS / math.log(240)).astype(int).clip(0, BINS - 1)
    acc["histogram"] = (np.asarray(acc["histogram"]) + np.bincount(bins, minlength=BINS)).tolist()
    for key, idx in (("all", slice(None)), ("rare", rare), ("recent", recent)):
        e = error[idx].astype(float)
        a = acc["errors"][key]
        a[0] += int(e.size)
        a[1] += float(np.abs(e).sum())
        a[2] += float(e.sum())


def finish(acc):
    n = acc["n"]
    if not n or sum(acc["histogram"]) != n or acc["lower"] + acc["upper"] > n:
        raise ValueError("Histogramme des temps incomplet")
    quantiles = []
    for p in (0.05, 0.50, 0.95):
        i = int(np.searchsorted(np.cumsum(acc["histogram"]), math.ceil(n * p)))
        quantiles.append(
            15.0
            if n * p <= acc["lower"]
            else 3600.0
            if n * p > n - acc["upper"]
            else 15 * 240 ** ((i + 0.5) / BINS)
        )
    return dict(
        **{k: acc[k] for k in ("n", "lower", "upper", "states", "all_lower")},
        floor=acc["lower"] / n,
        ceiling=acc["upper"] / n,
        q05_median_q95_s=quantiles,
        errors={
            k: dict(n=a, mae=b / a if a else None, bias=c / a if a else None)
            for k, (a, b, c) in acc["errors"].items()
        },
    )


def validation_hook(reference, stats):
    def record(head, args, output):
        s, ids, z, e, logits = args
        cat = head.cat
        past = s["hist"][:, -20:]
        nodes = cat.nodes[past].flatten(1).cpu()
        active = torch.zeros((len(z), len(cat.names)), dtype=torch.bool).scatter_(1, nodes, True)
        active[:, 0] = False
        current = cat.nodes[s["action"]].flatten(1)
        rare = cat.support[current].masked_fill(current == 0, torch.inf).amin(1) <= 100
        shared = (cat.roots[s["action"]][:, None] * cat.roots[past]).sum(-1) > 0
        recent = (shared & (s["elapsed"][:, -20:] <= 60)).any(1)
        other = reference(s, ids, z, e, logits)[0]
        for key, module, pred in (("corrected", head, output[0]), ("reference", reference, other)):
            add_stats(
                stats[key],
                module.taus(z).cpu().numpy(),
                active.numpy(),
                (pred[:, 0] - s["y"]).cpu().numpy(),
                rare.cpu().numpy(),
                recent.cpu().numpy(),
            )

    return record


@torch.inference_mode()
def preflight(net, ref_head, splits):
    """Read one batch from each split. No optimizer, loss minimization or checkpoint writes."""
    for name, ds in splits.items():
        part, ids, rng, _, _ = next(ds.batches(42, 0, {}))
        stats = {"corrected": counter(), "reference": counter()}
        hook = net.ahsa.register_forward_hook(validation_hook(ref_head, stats))
        try:
            loss, _ = engine.objective("ahsa", net, None, part, ids, rng, ds.cfg, "E7")
        finally:
            hook.remove()
        if not torch.isfinite(loss) or stats["reference"]["errors"]["all"][0] != len(ids):
            raise ValueError("Lot incompatible")
        print(name, "· contrôle réussi sur", len(ids), "événements", flush=True)


def snapshot(path, signature, model, optimizer, scheduler, progress, best):
    state = dict(
        signature=signature,
        runtime=device_info(),
        ahsa=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        progress=progress,
        best=best,
        rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state() if engine.DEVICE.type == "cuda" else None,
    )
    engine.store_weights(path, state)


def start_or_resume(dest, sig, head, opt, scheduler):
    protocol = dest / "protocol.json"
    last = dest / "checkpoint_last.pt"
    if not dest.exists():
        dest.mkdir(parents=True, exist_ok=False)
    if not protocol.exists():
        if any(dest.iterdir()):
            raise ValueError("Répertoire occupé sans protocole, le conserver pour analyse.")
        save(protocol, sig)
    if read(protocol) != sig:
        raise ValueError("Protocole de reprise incompatible")
    if not last.exists():
        if any(x.name not in ("protocol.json", "checkpoint_last.tmp") for x in dest.iterdir()):
            raise ValueError("Sorties incomplètes sans checkpoint de reprise")
        progress = dict(
            epoch=0,
            split="train",
            cursor={},
            seen=0,
            sums={},
            diagnostics={},
            rows=[],
            steps=0,
            seconds=0.0,
        )
        snapshot(last, sig, head, opt, scheduler, progress, None)
        return progress, None
    data = safe_load(last)
    if data["signature"] != sig or data["runtime"] != device_info():
        raise ValueError("Environnement ou version incompatible avec le checkpoint de reprise")
    finite(data["ahsa"])
    head.load_state_dict(data["ahsa"], strict=True)
    opt.load_state_dict(data["optimizer"])
    scheduler.load_state_dict(data["scheduler"])
    torch.set_rng_state(data["rng"])
    if engine.DEVICE.type == "cuda":
        torch.cuda.set_rng_state(data["cuda_rng"])
    p = data["progress"]
    if (
        p["epoch"] not in (0, 1, 2)
        or p["split"] not in ("train", "val")
        or not 0 <= p["seen"] <= sig[p["split"] + "_n"]
        or p["steps"] < 0
        or [x["weight_decay"] for x in opt.param_groups] != [0.0, 0.01]
    ):
        raise ValueError("État de reprise invalide")
    if p["epoch"] < 2:
        print(
            "Reprise · époque", p["epoch"] + 1, p["split"], "· événements traités", p["seen"], flush=True
        )
    else:
        print("Époques terminées · reprise de la finalisation", flush=True)
    return p, data["best"]


def validate_rows(rows, sig):
    if [(r["epoch"], r["split"]) for r in rows] != [(i, s) for i in (1, 2) for s in ("train", "val")]:
        raise ValueError("Les deux époques sont incomplètes")
    for row in rows:
        if row["n"] != sig[row["split"] + "_n"] or not all(
            math.isfinite(row[k]) for k in ("loss", "mae", "bias", "base", "base_mae")
        ):
            raise ValueError("Effectif ou métrique invalide")
        if row["split"] == "val":
            a, b = row["corrected"], row["reference"]
            if (
                a["n"] != b["n"]
                or a["states"] != b["states"]
                or any(x["errors"]["all"]["n"] != row["n"] for x in (a, b))
                or abs(a["errors"]["all"]["mae"] - row["mae"]) > 1e-6
            ):
                raise ValueError("Mesures de validation incohérentes")
            if sig["mode"] == "real" and (b["n"], b["states"]) != (22626807, 1051538):
                raise ValueError("Support de validation différent du diagnostic original")
    return min((r for r in rows if r["split"] == "val"), key=lambda r: r["loss"])


def verify_completed(dest, sig):
    if read(dest / "protocol.json") != sig:
        raise ValueError("Mauvais protocole")
    manifest = read(dest / "manifest.json")
    if manifest["signature"] != fingerprint(sig) or manifest["checksums"] != {
        f: digest(dest / f) for f in OUTPUTS
    }:
        raise ValueError("Fichier de résultat modifié")
    last = safe_load(dest / "checkpoint_last.pt")
    progress = last["progress"]
    rows = read(dest / "epochs.json")
    selected = validate_rows(rows, sig)
    summary = read(dest / "summary.json")
    weights = safe_load(dest / "ahsa_best.pt")
    finite(weights)
    groups = last["optimizer"]["param_groups"]
    steps = last["optimizer"]["state"]
    if (
        last["signature"] != sig
        or [g["weight_decay"] for g in groups] != [0.0, 0.01]
        or len(groups[0]["params"]) != 1
        or not steps
        or any(int(v["step"]) != progress["steps"] for v in steps.values())
        or progress["epoch"] != 2
        or progress["rows"] != rows
        or not same(weights, last["best"])
        or summary["selected"] != selected
        or summary["steps"] != progress["steps"]
        or summary["runtime"] != last["runtime"]
        or (sig["mode"] == "real" and (progress["steps"] != 96372 or last["runtime"]["device"] != "cuda"))
    ):
        raise ValueError("Poids ou progression incohérents")
    return summary


def train(net, reference, splits, ref, source, dest, real=True):
    cfg = ref["config"]
    sig = signature(ref, real)
    if real and (engine.DEVICE.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError("Un GPU est requis pour le calcul complet.")
    if (dest / "manifest.json").exists():
        return verify_completed(dest, sig)
    head = net.ahsa
    head.requires_grad_(True)
    opt = adam(head, cfg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, 0.95)
    last = dest / "checkpoint_last.pt"
    p, best = start_or_resume(dest, sig, head, opt, scheduler)
    start = time.perf_counter() - p["seconds"]
    while p["epoch"] < 2:
        epoch, name = p["epoch"], p["split"]
        ds = splits[name]
        fitting = name == "train"
        head.train(fitting)
        hook = None
        if not fitting:
            if not p["diagnostics"]:
                p["diagnostics"] = {"corrected": counter(), "reference": counter()}
            hook = head.register_forward_hook(validation_hook(reference, p["diagnostics"]))
        try:
            for data, idx, rng, part, offset in ds.batches(42, epoch, p["cursor"]):
                with torch.set_grad_enabled(fitting):
                    loss, stats = engine.objective("ahsa", net, None, data, idx, rng, cfg, "E7")
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Perte AHSA non finie")
                    if fitting:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                        opt.step()
                        p["steps"] += 1
                for k, v in dict(loss=loss.item(), **stats).items():
                    p["sums"][k] = p["sums"].get(k, 0.0) + v * len(idx)
                p["seen"] += len(idx)
                p["cursor"] = dict(part=part, offset=offset, sampler=rng.get_state())
                # Counters persist across shard boundaries. Save at most 500 batches apart.
                p["batch"] = p.get("batch", 0) + 1
                if p["batch"] % cfg["checkpoint_interval"] == 0:
                    p["seconds"] = time.perf_counter() - start
                    snapshot(last, sig, head, opt, scheduler, p, best)
                    print(
                        f"Époque {epoch + 1}/2 · {name} · {p['seen']:,}/{ds.n:,} · {p['seconds'] / 60:.1f} min",
                        flush=True,
                    )
                    if (dest / "cancel.flag").exists():
                        raise SystemExit("Pause demandée. Checkpoint conservé.")
        finally:
            if hook is not None:
                hook.remove()
        if p["seen"] != ds.n:
            raise ValueError("Phase incomplète")
        row = dict(
            epoch=epoch + 1,
            split=name,
            n=ds.n,
            base=math.exp(head.global_log.item()),
            **{k: v / ds.n for k, v in p["sums"].items()},
        )
        if not fitting:
            for key, stats in p["diagnostics"].items():
                row[key] = finish(stats)
            if best is None or row["loss"] < min(r["loss"] for r in p["rows"] if r["split"] == "val"):
                best = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            scheduler.step()
            p["epoch"] += 1
        p["rows"].append(row)
        p.update(
            split="val" if fitting else "train",
            cursor={},
            seen=0,
            sums={},
            diagnostics={},
            batch=0,
            seconds=time.perf_counter() - start,
        )
        snapshot(last, sig, head, opt, scheduler, p, best)
        save(dest / "epochs.json", p["rows"])
        print(
            f"Époque {epoch + 1} · {name} · perte {row['loss']:.7f} · MAE {row['mae']:.7f} · base {row['base']:.2f} s",
            flush=True,
        )
        if not fitting:
            display_metrics(row)
    selected = validate_rows(p["rows"], sig)
    if real and p["steps"] != 96372:
        raise ValueError("Nombre de mises à jour inattendu")
    check_frozen(net, source, ref)
    finite(best)
    head.load_state_dict(best, strict=True)
    engine.store_weights(dest / "ahsa_best.pt", best)
    save(dest / "epochs.json", p["rows"])
    save(
        dest / "summary.json",
        dict(
            selected=selected,
            steps=p["steps"],
            seconds=p["seconds"],
            runtime=device_info(),
            reference_at_floor=selected["reference"]["floor"] == 1.0,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if real else None,
        ),
    )
    save(
        dest / "manifest.json",
        dict(signature=fingerprint(sig), checksums={f: digest(dest / f) for f in OUTPUTS}),
    )
    return verify_completed(dest, sig)


def display_metrics(row):
    for k, label in (("reference", "E7 originale"), ("corrected", "AHSA expérimentale")):
        r = row[k]
        print(
            f"{label} · borne basse {r['floor']:.3%} · borne haute {r['ceiling']:.3%} · "
            f"médiane ≈ {r['q05_median_q95_s'][1]:.2f} s · MAE {r['errors']['all']['mae']:.7f}",
            flush=True,
        )


def export(dest, sig):
    summary = verify_completed(dest, sig)
    manifest = read(dest / "manifest.json")
    checks = dict(manifest["checksums"])
    checks["manifest.json"] = digest(dest / "manifest.json")
    index = dict(run_id=sig["run_id"], mode=sig["mode"], stage="ahsa", complete=True, checksums=checks)
    out = dest.parent / "exports"
    out.mkdir(exist_ok=True)
    target = out / f"RecLab-Tau-E7-42-{fingerprint(index)[:12]}.zip"

    def check(path):
        with zipfile.ZipFile(path) as z:
            if (
                sorted(z.namelist()) != sorted([*checks, "index.json"])
                or json.loads(z.read("index.json")) != index
                or any(hashlib.sha256(z.read(k)).hexdigest() != value for k, value in checks.items())
            ):
                raise ValueError("Archive incompatible")

    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=out, suffix=".partial", delete=False) as stream:
            tmp = Path(stream.name)
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for name in sorted(checks):
                    z.write(dest / name, name)
                z.writestr("index.json", json.dumps(index, indent=2))
        check(tmp)
        if target.exists():
            raise FileExistsError(target)
        tmp.rename(target)
    check(target)
    print(
        "Époque sélectionnée",
        summary["selected"]["epoch"],
        "·",
        summary["steps"],
        "mises à jour",
        flush=True,
    )
    display_metrics(summary["selected"])
    if sig["mode"] == "real" and not summary["reference_at_floor"]:
        print(
            "Attention, la référence historique était à 100 % au minimum. Examiner cet écart avant toute conclusion."
        )
    print("Archive", target, "\nSHA-256", digest(target), flush=True)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "fit", "export"])
    parser.add_argument("storage", type=Path)
    args = parser.parse_args()
    ref = read(Path("reference.json"))
    sig = signature(ref, True)
    dest = args.storage / RUN
    if args.action == "export":
        archive = export(dest, sig)
        save(Path("export.json"), dict(name=archive.name, sha256=digest(archive)))
        return
    if args.action == "fit" and (dest / "manifest.json").exists():
        verify_completed(dest, sig)
        print("Entraînement déjà terminé et vérifié.")
        return
    source = Path("parent.pt")
    net, reference, splits = prepare(ref, source)
    preflight(net, reference, splits)
    if args.action == "fit":
        train(net, reference, splits, ref, source, dest)


if __name__ == "__main__":
    main()
