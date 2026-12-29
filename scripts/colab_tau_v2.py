"""Standalone worker for three matched AHSA heads on Big, without any policy training."""

import argparse
import hashlib
import json
import math
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from ai_engine.rec_lab.common import fingerprint, read, save
from ai_engine.rec_lab.data.acquire import digest
from ai_engine.rec_lab.models.saturation import AHSA
from ai_engine.rec_lab.training import engine

if __package__:
    from . import colab_tau as core
else:
    import run_tau as core

ARMS = ("v2", "fixed30", "category")
CAP = math.log(2.0)
FILES = (*core.OUTPUTS, "manifest.json")
BOOTSTRAP = {"seed": 2026, "replicates": 1000}
SHARD_FINGERPRINT = "823611cecc1e2e017a9e9bb28668a42514bc4ece4962f70ebd73d7933ca48000"


class Trial(AHSA):
    """Only the recovery mechanism changes. The exposure and prediction paths are inherited."""

    def __init__(self, initial: AHSA, arm: str):
        if arm not in ARMS:
            raise ValueError("Variante inconnue")
        super().__init__(initial.cat, initial.cfg, "E7")
        self.load_state_dict(initial.state_dict(), strict=True)
        self.arm = arm
        if arm == "fixed30":
            with torch.no_grad():
                self.global_log.fill_(math.log(30))
                self.delta.weight.zero_()
        for name, p in self.named_parameters():
            p.requires_grad_(
                arm == "v2"
                or name.startswith("head.")
                or (arm == "category" and name in ("global_log", "delta.weight"))
            )
        self.to(initial.global_log.device)
        self.eval()

    def taus(self, z: torch.Tensor) -> torch.Tensor:
        if self.arm == "fixed30":
            return z.new_full((len(z), len(self.cat.names)), 30.0)
        category = self.delta.weight[:, 0][self.cat.parents].sum(-1)
        if self.arm == "v2":
            offset = CAP * torch.tanh(self.user(z) / CAP)
            raw = self.global_log + offset + category + self.profile(z) @ self.node.weight.T
        else:
            raw = (self.global_log + category).expand(len(z), -1)
        lo, hi = self.cfg["tau_min"], self.cfg["tau_max"]
        return raw.clamp(math.log(lo), math.log(hi)).exp().clamp(lo, hi)


def signature(ref: dict, arm: str, real: bool) -> dict:
    if arm not in ARMS:
        raise ValueError(arm)
    sig = core.signature(ref, real)
    sig.update(
        version=2,
        arm=arm,
        run_id=("colab-tau-42-" if real else "fixture-tau-42-") + arm,
        core_sha256=sig["code"],
        code=digest(Path(__file__)),
        init="fresh matched E7 AHSA",
        tau_start_s=30 if arm == "fixed30" else ref["config"]["tau"],
        temporal=dict(
            shared="log(2)*tanh(user(z)/log(2))" if arm == "v2" else None,
            cross=arm == "v2",
            category=arm != "fixed30",
            fixed_s=30 if arm == "fixed30" else None,
        ),
        primary="validation MSE per event",
        secondary="MAE, per-user means, bounds and subgroups",
        bootstrap=BOOTSTRAP,
    )
    return sig


def tensor_hash(state: dict) -> str:
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_profiles(values: torch.Tensor, row: dict, sig: dict) -> None:
    if (
        values.shape != (sig["val_users"], 3)
        or not values.isfinite().all()
        or (values[:, 0] <= 0).any()
        or (values[:, 0] != values[:, 0].round()).any()
        or int(values[:, 0].sum()) != sig["val_n"]
        or (values[:, 1:] < 0).any()
    ):
        raise ValueError("Profils incomplets")
    n = sig["val_n"]
    if (
        abs(float(values[:, 1].sum()) / n - row["mae"]) > 1e-6
        or abs(float(values[:, 2].sum()) / n - row["mse"]) > 1e-9
        or abs(row["loss"] - row["mse"] - row["regularizer"]) > 1e-6
    ):
        raise ValueError("Erreurs par profil incompatibles")


def verify(dest: Path, sig: dict) -> dict:
    summary = core.verify_completed(dest, sig)
    last = core.safe_load(dest / "checkpoint_last.pt")
    core.finite(last["ahsa"])
    p = last["progress"]
    selected = summary["selected"]
    val = [r for r in p["rows"] if r["split"] == "val"]
    arm = sig["arm"]
    if (
        summary["arm"] != arm
        or summary["seconds"] != p["seconds"]
        or p["seen"] != 0
        or last["scheduler"]["last_epoch"] != 2
        or last["scheduler"]["gamma"] != 0.95
        or len(last["optimizer"]["state"]) != {"v2": 9, "fixed30": 4, "category": 6}[arm]
        or (selected["epoch"] == 2 and not core.same(last["best"], last["ahsa"]))
    ):
        raise ValueError("État final incohérent")
    for r in val:
        if (
            r["sample_sha256"] != val[0]["sample_sha256"]
            or (sig["mode"] == "real" and r["sample_sha256"] != SHARD_FINGERPRINT)
            or not all(math.isfinite(r[k]) for k in ("mse", "regularizer", "user_mae", "user_mse"))
        ):
            raise ValueError("Validation incompatible")
        d = r["corrected"]
        if arm == "fixed30" and (
            d["floor"] or d["ceiling"] or d["q05_median_q95_s"] != [30.0] * 3 or r["regularizer"]
        ):
            raise ValueError("Le témoin fixe a changé")
    check_profiles(p["best_profiles"], selected, sig)
    return summary


class ProfileErrors:
    """Validation is ordered by shard and profile. Save only counts and losses, without IDs."""

    def __init__(self, p, users):
        self.values = p.setdefault("profiles", torch.zeros(users, 3, dtype=torch.float64))
        self.parts = p.setdefault("parts", [])
        self.shard = -1

    def record(self, data, idx, part, err):
        if self.shard != part:
            ids, slot = torch.unique_consecutive(data.x[:, 0], return_inverse=True)
            if len(ids) != len(torch.unique(ids)):
                raise ValueError("Ordre de profils inattendu")
            info = [len(ids), hashlib.sha256(data.x.numpy().tobytes()).hexdigest()]
            if part == len(self.parts):
                self.parts.append(info)
            if self.parts[part] != info:
                raise ValueError("Partition modifiée")
            self.slot = slot + sum(v[0] for v in self.parts[:part])
            self.shard = part
        self.values.index_add_(
            0, self.slot[idx], torch.stack([torch.ones_like(err), err.abs(), err.square()], 1)
        )

    def finish(self, row, head, sig):
        n, absolute, squared = self.values.T
        row.update(
            mse=float(squared.sum() / n.sum()),
            user_mae=float((absolute / n).mean()),
            user_mse=float((squared / n).mean()),
            regularizer=float(head.shrink().detach()) * head.cfg["shrinkage"],
            sample_sha256=fingerprint(self.parts),
        )
        check_profiles(self.values, row, sig)


def train(net, reference, splits, ref, source, dest, real=True):
    head = net.ahsa
    arm = head.arm
    sig = signature(ref, arm, real)
    cfg = sig["config"]
    if (dest / "manifest.json").exists():
        return verify(dest, sig)
    if real and (engine.DEVICE.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError("Sélectionner un GPU pour l’entraînement.")
    if real:
        torch.cuda.reset_peak_memory_stats()
    initial = tensor_hash(head.head.state_dict())
    # Frozen parameters have no gradient or optimizer state, even in the global group.
    opt = core.adam(head, cfg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, 0.95)
    last = dest / "checkpoint_last.pt"
    p, best = core.start_or_resume(dest, sig, head, opt, scheduler)
    start = time.perf_counter() - p["seconds"]
    while p["epoch"] < 2:
        epoch, name = p["epoch"], p["split"]
        ds = splits[name]
        fitting = name == "train"
        head.train(fitting)
        handle = None
        errors = []
        if not fitting:
            if not p["diagnostics"]:
                p["diagnostics"] = {"corrected": core.counter(), "reference": core.counter()}
            record = core.validation_hook(reference, p["diagnostics"])
            profiles = ProfileErrors(p, ds.users)

            def observe(module, args, out):
                record(module, args, out)
                errors.append((out[0][:, 0] - args[0]["y"]).cpu().double())

            handle = head.register_forward_hook(observe)
        try:
            for data, idx, rng, part, offset in ds.batches(42, epoch, p["cursor"]):
                with torch.set_grad_enabled(fitting):
                    loss, stats = engine.objective("ahsa", net, None, data, idx, rng, cfg, "E7")
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Perte non finie")
                    if fitting:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                        opt.step()
                        p["steps"] += 1
                    else:
                        profiles.record(data, idx, part, errors.pop())
                for k, v in dict(loss=loss.item(), **stats).items():
                    p["sums"][k] = p["sums"].get(k, 0.0) + v * len(idx)
                p["seen"] += len(idx)
                p["cursor"] = dict(part=part, offset=offset, sampler=rng.get_state())
                p["batch"] = p.get("batch", 0) + 1
                if p["batch"] % cfg["checkpoint_interval"] == 0:
                    p["seconds"] = time.perf_counter() - start
                    core.snapshot(last, sig, head, opt, scheduler, p, best)
                    print(
                        f"{arm} · {epoch + 1}/2 · {name} · {p['seen']:,}/{ds.n:,} · {p['seconds'] / 60:.1f} min",
                        flush=True,
                    )
                    if (dest.parent / "cancel.flag").exists():
                        raise SystemExit("Pause demandée. Reprise possible après retrait de cancel.flag.")
        finally:
            if handle is not None:
                handle.remove()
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
            profiles.finish(row, head, sig)
            for key, stats in p["diagnostics"].items():
                row[key] = core.finish(stats)
            if arm == "fixed30":
                row["corrected"]["q05_median_q95_s"] = [30.0] * 3
            if best is None or row["loss"] < min(r["loss"] for r in p["rows"] if r["split"] == "val"):
                best = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                p["best_profiles"] = p["profiles"]
            del p["profiles"], p["parts"]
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
        core.snapshot(last, sig, head, opt, scheduler, p, best)
        save(dest / "epochs.json", p["rows"])
        print(
            f"{arm} · époque {epoch + 1} · {name} · perte {row['loss']:.8f} · MAE {row['mae']:.8f}",
            flush=True,
        )
        if not fitting:
            core.display_metrics(row)
    selected = core.validate_rows(p["rows"], sig)
    if real and p["steps"] != 96372:
        raise ValueError("Nombre de mises à jour inattendu")
    core.check_frozen(net, source, ref)
    core.finite(best)
    head.load_state_dict(best, strict=True)
    engine.store_weights(dest / "ahsa_best.pt", best)
    save(dest / "epochs.json", p["rows"])
    save(
        dest / "summary.json",
        dict(
            arm=arm,
            selected=selected,
            steps=p["steps"],
            runtime=core.device_info(),
            seconds=p["seconds"],
            initial_prediction_sha256=initial,
            trained_parameters=[k for k, v in head.named_parameters() if v.requires_grad],
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if real else None,
        ),
    )
    save(
        dest / "manifest.json",
        dict(signature=fingerprint(sig), checksums={f: digest(dest / f) for f in core.OUTPUTS}),
    )
    return verify(dest, sig)


def paired(left, right):
    if not torch.equal(left[:, 0], right[:, 0]):
        raise ValueError("Événements non appariés")
    n = left[:, 0].numpy()
    delta = (left[:, 1:] - right[:, 1:]).numpy()
    means = delta / n[:, None]
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    result = [np.r_[delta.sum(0) / n.sum(), means.mean(0)]]
    for _ in range(BOOTSTRAP["replicates"]):
        i = rng.integers(len(n), size=len(n))
        result.append(np.r_[delta[i].sum(0) / n[i].sum(), means[i].mean(0)])
    low, high = np.quantile(result[1:], [0.025, 0.975], axis=0)
    return {
        label: [float(result[0][j]), float(low[j]), float(high[j])]
        for j, label in enumerate(("event_mae", "event_mse", "user_mae", "user_mse"))
    }


def export(storage: Path, ref: dict, real=True):
    runs, profiles, files = {}, {}, {}
    for arm in ARMS:
        sig = signature(ref, arm, real)
        dest = storage / arm
        if not (dest / "manifest.json").is_file():
            raise ValueError("Entraînement incomplet, reprendre avant export · " + arm)
        runs[arm] = verify(dest, sig)
        profiles[arm] = core.safe_load(dest / "checkpoint_last.pt")["progress"]["best_profiles"]
        files.update({arm + "/" + k: (dest / k).read_bytes() for k in FILES})
    if (
        len({r["initial_prediction_sha256"] for r in runs.values()}) != 1
        or len({r["selected"]["sample_sha256"] for r in runs.values()}) != 1
        or len({r["steps"] for r in runs.values()}) != 1
    ):
        raise ValueError("Initialisation, échantillon ou budget non comparable")
    for arm, r in runs.items():
        row = r["selected"]
        print(
            f"{arm} · époque {row['epoch']} · MSE {row['mse']:.9f} · MAE {row['mae']:.9f} · {r['seconds'] / 60:.1f} min",
            flush=True,
        )
    deltas = {other: paired(profiles["v2"], profiles[other]) for other in ARMS[1:]}
    report = dict(
        mode="real" if real else "fixture",
        split="val",
        seed=42,
        stage="ahsa",
        arms=runs,
        bootstrap=BOOTSTRAP,
        v2_minus_control=deltas,
        order="estimate, lower 95%, upper 95%",
        same_runtime=len({fingerprint(r["runtime"]) for r in runs.values()}) == 1,
    )
    if not report["same_runtime"]:
        print("Attention, environnements différents entre les entraînements.")
    files["comparison.json"] = json.dumps(report, indent=2, allow_nan=False).encode()
    index = dict(
        version=2,
        mode=report["mode"],
        stage="ahsa",
        arms=list(ARMS),
        complete=True,
        checksums={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    files["index.json"] = json.dumps(index, indent=2).encode()
    folder = storage / "exports"
    folder.mkdir(exist_ok=True)
    target = folder / f"RecLab-Tau-V2-42-{fingerprint(index)[:12]}.zip"

    def check(path):
        with zipfile.ZipFile(path) as z:
            if sorted(z.namelist()) != sorted(files) or any(z.read(k) != v for k, v in files.items()):
                raise ValueError("Fichier ZIP incohérent")

    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".partial", delete=False) as stream:
            tmp = Path(stream.name)
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for k, v in sorted(files.items()):
                    archive.writestr(k, v)
        check(tmp)
        if target.exists():
            raise FileExistsError(target)
        tmp.rename(target)
    check(target)
    print("ZIP", target, flush=True)
    print("SHA-256", digest(target), flush=True)
    return target


def campaign(ref, source, storage, fit, real=True):
    if fit and real and (engine.DEVICE.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError("GPU requis")
    net, reference, splits = core.prepare(ref, source, real)
    initial = net.ahsa
    for index, arm in enumerate(ARMS, 1):
        print(f"Expérience {index}/3 · {arm}", flush=True)
        dest = storage / arm
        if fit and (storage / "cancel.flag").exists():
            raise SystemExit("Pause active. Retirer cancel.flag pour reprendre.")
        if fit and (dest / "manifest.json").is_file():
            verify(dest, signature(ref, arm, real))
            print("Déjà terminée et vérifiée", flush=True)
            continue
        engine.setup(42)
        net.ahsa = Trial(initial, arm)
        core.preflight(net, reference, splits)
        if fit:
            train(net, reference, splits, ref, source, dest, real)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "fit", "export"))
    parser.add_argument("storage", type=Path)
    args = parser.parse_args()
    ref = read(Path("reference.json"))
    if args.action == "export":
        archive = export(args.storage, ref)
        save(Path("export.json"), dict(name=archive.name, sha256=digest(archive)))
    else:
        campaign(ref, Path("parent.pt"), args.storage, args.action == "fit")


if __name__ == "__main__":
    main()
