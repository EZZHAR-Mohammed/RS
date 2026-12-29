"""Generate the offline, weight-free Colab notebook for the isolated tau experiment."""

import base64
import hashlib
import inspect
import io
import json
import sys
import textwrap
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import build_colab_ablations as original
from scripts import colab_ablations as checks
from scripts import colab_tau as tau

ROOT = original.ROOT
OUTPUT = ROOT / "notebooks" / "RecLab_Tau_42_Colab.ipynb"


def package() -> bytes:
    parent = ROOT / "artifacts" / "runs" / tau.PARENT
    m = checks.read_json(parent / "manifest.colab.json")
    if m["best_sha256"] != tau.PARENT_SHA or checks.sha(parent / "checkpoint_best.pt") != tau.PARENT_SHA:
        raise ValueError("Poids d’origine E7-42 non vérifiés")
    with ZipFile(io.BytesIO(original.package())) as z:
        files = {n: z.read(n) for n in z.namelist()}
    ref = json.loads(files["reference.json"])
    ref["parent_sha256"] = tau.PARENT_SHA
    files["reference.json"] = json.dumps(ref, sort_keys=True).encode()
    files["run_tau.py"] = Path(tau.__file__).read_text(encoding="utf8").encode()
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def build() -> dict:
    bundle = package()
    values = {
        "BUNDLE": "\n".join(textwrap.wrap(base64.b64encode(bundle).decode(), 100)),
        "DIGEST": hashlib.sha256(bundle).hexdigest(),
        "CHECKS": "\n\n".join(
            inspect.getsource(f)
            for f in (
                checks.sha,
                checks.read_json,
                checks.fingerprint,
                checks.check_engine,
                checks.prepare_big,
            )
        ),
    }
    cells = []
    template = (ROOT / "scripts/colab_tau_notebook.txt").read_text(encoding="utf8")
    for n, block in enumerate(template.strip().split("\n%%\n")):
        kind, body = block.split("\n", 1)
        for k, v in values.items():
            body = body.replace("{{" + k + "}}", v)
        cell = dict(id=f"tau-42-{n}", cell_type=kind, metadata={}, source=body.splitlines(keepends=True))
        if kind == "code":
            compile(body, f"tau-{n}", "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(
            accelerator="GPU",
            kernelspec=dict(name="python3", display_name="Python 3", language="python"),
            colab=dict(name=OUTPUT.name, provenance=[]),
        ),
    )


def notebook_bytes() -> bytes:
    return (json.dumps(build(), indent=1, ensure_ascii=False) + "\n").encode()


if __name__ == "__main__":
    data = notebook_bytes()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        if OUTPUT.read_bytes() != data:
            raise FileExistsError("Conserver l’ancienne version avant régénération.")
    else:
        with OUTPUT.open("xb") as f:
            f.write(data)
    print(OUTPUT, len(data), hashlib.sha256(data).hexdigest())
