"""Build an isolated Colab distribution. Never modify the local trainer or contact a cloud service."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/colab"
MODULES = (
    "common.py",
    "reward.py",
    "data/acquire.py",
    "data/batches.py",
    "data/prepare.py",
    "data/taxonomy.py",
    "data/fixture.py",
    "models/cql.py",
    "models/encoder.py",
    "models/saturation.py",
    "training/engine.py",
    "training/stream.py",
)


def adapt(name: str, source: str) -> str:
    """Keep the CPU sampler and its restart state. Move models, feature tables and batches together."""

    def edit(before: str, after: str) -> None:
        nonlocal source
        if source.count(before) != 1:
            raise ValueError(f"Source modifiée, revoir le portage de {name} autour de {before}")
        source = source.replace(before, after)

    if name == "models/encoder.py":
        edit(
            "torch.arange(len(self.cat.items)+1)",
            "torch.arange(len(self.cat.items)+1,device=self.cat.text.device)",
        )
        edit("torch.arange(k)", "torch.arange(k,device=h.device)")
        edit("torch.arange(len(h))", "torch.arange(len(h),device=h.device)")
    if name != "training/engine.py":
        return source
    edit("CPU training", "Isolated Colab training")
    edit("import platform", "import os\nimport platform")
    edit(
        "def setup(seed:",
        """DEVICE = torch.device(os.environ.get("RECLAB_DEVICE", "cuda"))


def move(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


def setup(seed:""",
    )
    edit(
        '    s = ds.state(idx)\n    y = s["y"]\n    zeros = torch.zeros(len(y), dtype=torch.long)\n'
        '    ids = candidates(cat.available, s["action"], cfg["negatives"] + 1, rng)',
        """    raw = ds.state(idx)
    ids = candidates(cat.available, raw["action"], cfg["negatives"] + 1, rng).to(DEVICE)
    s = move(raw)
    y = s["y"]
    zeros = torch.zeros(len(y), dtype=torch.long, device=DEVICE)""",
    )
    edit(
        'nxt = ds.state(torch.where(s["terminal"], idx, idx + 1))',
        'nxt = move(ds.state(torch.where(raw["terminal"], idx, idx + 1)))',
    )
    edit(
        'future_ids = candidates(cat.available, s["action"], cfg["negatives"] + 1, rng, logged=False)',
        'future_ids = candidates(cat.available, raw["action"], cfg["negatives"] + 1, rng, logged=False).to(DEVICE)',
    )
    edit(
        '    net = networks(cat, cfg, model)\n    target = Critic(cfg["d"])',
        """    for name, tensor in vars(cat).items():
        if name != "available" and torch.is_tensor(tensor):
            setattr(cat, name, tensor.to(DEVICE))
    net = networks(cat, cfg, model).to(DEVICE)
    target = Critic(cfg["d"]).to(DEVICE)
    print("Calcul", next(net.parameters()).device, "sur", training.n, "événements train", flush=True)""",
    )
    edit(
        "        code_hash=fingerprint(hashes),",
        """        code_hash=fingerprint(hashes),
        runtime=dict(device=str(DEVICE), torch=str(torch.__version__), cuda=torch.version.cuda),""",
    )
    edit(
        '        torch.set_rng_state(info["rng"])',
        """        torch.set_rng_state(info["rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(info["cuda_rng"])""",
    )
    edit(
        "                rng=torch.get_rng_state(),",
        """                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None,""",
    )
    edit(
        '            hardware=platform.processor(),\n            device="cpu",',
        """            hardware=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else platform.processor(),
            device=str(DEVICE),
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else None,""",
    )
    edit("    load(run_id, cat, real)", "    load(run_id, Catalogue(out), real)")
    edit(
        '                        if batch % cfg["checkpoint_interval"] == 0:',
        """                        if batch % cfg["checkpoint_interval"] == 0:
                            print(stage, split, epoch+1, seen, "/", data.n, round(seen/elapsed), "événements/s", flush=True)""",
    )
    return source


def dataset(mode: str) -> list[Path]:
    base = ROOT / "data/processed" / mode
    paths = [
        base / n for n in ("items.parquet", "feature_manifest.json", "split_manifest.json", "text.npy")
    ]
    for subset in ("train", "val"):
        files = sorted((base / "transitions" / subset).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"Aucune transition {mode} {subset}")
        paths.extend(files)
    if not all(p.is_file() and p.resolve().is_relative_to(base.resolve()) for p in paths):
        raise ValueError("Données manquantes ou hors du dossier attendu")
    return paths


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(directory: Path, include_data: bool) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    archive = directory / "RecLab-Code.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for module in MODULES:
            name = "ai_engine/rec_lab/" + module
            z.writestr(name, adapt(module, (ROOT / name).read_text(encoding="utf8")))
        for config in ("baseline", "data", "smoke", "ahsa_cql", "full"):
            name = f"configs/{config}.yaml"
            z.write(ROOT / name, name)
        for path in dataset("fixture"):
            z.write(path, path.relative_to(ROOT).as_posix())
    real = dataset("real")
    checks = {p.relative_to(ROOT).as_posix(): digest(p) for p in real}
    if include_data:
        with ZipFile(directory / "RecLab-Big.zip", "x") as z:
            for p in real:
                z.write(p, p.relative_to(ROOT).as_posix())
    template = ROOT / "scripts/colab_notebook.txt"
    cells = []
    for n, block in enumerate(template.read_text(encoding="utf8").strip().split("\n%%\n")):
        kind, body = block.split("\n", 1)
        body = body.replace("CODE_SHA256", digest(archive)).replace(
            "DATA_DIGESTS", json.dumps(checks, indent=2)
        )
        cell = dict(cell_type=kind, id=f"reclab-{n}", metadata={}, source=body.splitlines(keepends=True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    notebook = dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata={
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        },
    )
    (directory / "RecLab_Colab.ipynb").write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        action="store_true",
        help="Préparer aussi le ZIP privé Big train et validation uniquement",
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    target = args.out.resolve()
    if target.exists() or not target.is_relative_to((ROOT / "artifacts").resolve()):
        raise ValueError("Choisir un nouveau dossier sous artifacts")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "pack"
        build(staged, args.data)
        if target.exists():
            raise FileExistsError(target)
        os.rename(staged, target)
    for path in target.iterdir():
        print(path.name, path.stat().st_size, digest(path))


if __name__ == "__main__":
    main()
