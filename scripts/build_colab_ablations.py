"""Build the portable ablation notebook from the six audited Colab manifests. Offline only."""

import base64
import hashlib
import io
import json
import sys
import textwrap
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.colab_ablations import SEEDS, fingerprint, read_json
from scripts.colab_pack import ROOT, adapt

OUTPUT = ROOT / "notebooks/RecLab_Ablations_Colab.ipynb"
CODE = "d89daa2bd803b4debe48fe6acbc0109aa22ce8a0c7d4a58b78b7b6a644160360"
CONFIG = "392891ef3305dfb4632c762f6880bf6f643fd58136c740407f463481937d1991"
ALTERNATE = {
    "feature_manifest.json": "9b088cf235106e92e7d35a20f291736a42b68df6c56a17f79ea403495370bdd6",
    "split_manifest.json": "557407f286d03842c92c8d2273f90d1e41f9dc986dbdc860ffb628f4ca032ca4",
}
ITEMS = "30daa0c3e6756d77f4a09d13eb7b0a8b97465a99dfc0d43f9174b7532043d5ee"


def reference() -> dict:
    keys = (
        "config",
        "config_hash",
        "code_hash",
        "sources",
        "train_n",
        "val_n",
        "train_users",
        "val_users",
        "partitions",
        "split_hash",
        "feature_hash",
        "data_hash",
        "runtime",
        "hardware",
    )
    refs = []
    for seed in SEEDS:
        for model in ("E2", "E7"):
            rid = f"colab-full-{model}-{seed}"
            m = read_json(ROOT / "artifacts/runs" / rid / "manifest.colab.json")
            if (
                m["run_id"] != rid
                or m["mode"] != "real"
                or m["model"] != model
                or m["seed"] != seed
                or m["code_hash"] != CODE
                or fingerprint(m["sources"]) != CODE
                or m["config_hash"] != CONFIG
                or fingerprint(m["config"]) != CONFIG
                or (m["train_n"], m["val_n"], m["train_users"], m["val_users"])
                != (9248492, 1156061, 7176, 6884)
            ):
                raise ValueError(rid)
            refs.append({k: m[k] for k in keys} | {"text": m["encoder"]["sha256"]})
    if any(x != refs[0] for x in refs[1:]):
        raise ValueError("Les six modèles ne partagent pas la même provenance.")
    ref = refs[0]
    inputs = {
        "feature_manifest.json": ref["feature_hash"],
        "split_manifest.json": ref["split_hash"],
        "items.parquet": ITEMS,
        "text.npy": ref.pop("text"),
    }
    for split in ("train", "val"):
        if set(ref["partitions"][split]) != {f"{i}.parquet" for i in range(32)}:
            raise ValueError(split)
        for filename, sha in ref["partitions"][split].items():
            inputs[f"transitions/{split}/{filename}"] = sha
    return dict(**ref, inputs=inputs, alternate=ALTERNATE)


def package() -> bytes:
    ref = reference()
    content = {"reference.json": json.dumps(ref, sort_keys=True).encode()}
    for name, wanted in ref["sources"].items():
        path = "ai_engine/rec_lab/" + name
        src = adapt(name, (ROOT / path).read_text(encoding="utf8"))
        for end in ("\n", "\r\n"):
            data = src.replace("\n", end).encode()
            if hashlib.sha256(data).hexdigest() == wanted:
                content[path] = data
                break
        else:
            raise ValueError(f"Source différente de la campagne Colab : {path}")
    for k in ("data", "baseline", "full"):
        path = f"configs/{k}.yaml"
        content[path] = (ROOT / path).read_text(encoding="utf8").encode()
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for name, data in sorted(content.items()):
            info = ZipInfo(name)
            info.create_system = 3
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def build() -> dict:
    payload = package()
    values = {
        "ENGINE_DIGEST": hashlib.sha256(payload).hexdigest(),
        "ENGINE_PAYLOAD": "\n".join(textwrap.wrap(base64.b64encode(payload).decode(), 100)),
        "RUNTIME_SOURCE": (ROOT / "scripts/colab_ablations.py").read_text(encoding="utf8").strip(),
    }
    template = (ROOT / "scripts/colab_ablations_notebook.txt").read_text(encoding="utf8")
    cells = []
    for i, section in enumerate(template.strip().split("\n%%\n")):
        kind, body = section.split("\n", 1)
        for key, value in values.items():
            body = body.replace("{{" + key + "}}", value)
        cell = dict(
            cell_type=kind, metadata={}, id=f"ablations-{i}", source=body.splitlines(keepends=True)
        )
        if kind == "code":
            compile(body, f"cell-{i}", "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata={
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "colab": {"name": OUTPUT.name, "provenance": []},
        },
    )


if __name__ == "__main__":
    data = (json.dumps(build(), indent=1, ensure_ascii=False) + "\n").encode()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists() and OUTPUT.read_bytes() != data:
        raise FileExistsError("Conserver la version existante avant de régénérer le notebook.")
    if not OUTPUT.exists():
        OUTPUT.write_bytes(data)
    print(OUTPUT, len(data), hashlib.sha256(data).hexdigest())
