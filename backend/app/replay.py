"""Expose only the frozen policies and the metadata-only support mask to the API."""

from fastapi import HTTPException

from .artifacts import manifest
from .config import REAL, REPLAY


def panel() -> tuple[dict, dict] | None:
    if not REAL or not REPLAY:
        return None
    from ai_engine.rec_lab.evaluation.protocol import checked

    try:
        lock, mask = checked()
        rules = lock["support"]["rules"]
        paired = lock["paired"]
        if set(paired) != {str(s) for s in rules["seeds"]} or len(mask) != rules["expected_profiles"]:
            return None
        weights = {}
        for seed, group in paired.items():
            if set(group) != {"E2", "E7"}:
                return None
            for kind, rid in group.items():
                m = manifest(rid)
                if (
                    m["model"] != kind
                    or m["seed"] != int(seed)
                    or not m["config"].get("stream")
                    or m["split_hash"] != lock["split_hash"]
                    or m["feature_hash"] != lock["feature_hash"]
                ):
                    return None
                weights[rid] = m["best_sha256"]
        if weights != lock["checkpoints"]:
            return None
        return {"paired": paired, "horizon": rules["horizon"]}, mask
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def require() -> tuple[dict, dict]:
    result = panel()
    if not result:
        raise HTTPException(403, "Replay réservé au protocole gelé et aux checkpoints compatibles")
    return result


def validate(user: int, seed: int, models: list[str], horizon: int) -> None:
    contract, mask = require()
    group = contract["paired"].get(str(seed))
    if not group or user not in mask or horizon != contract["horizon"] or len(mask[user]) < horizon:
        raise HTTPException(422, "Profil, graine ou horizon hors du protocole gelé")
    allowed = {*group.values(), "popularity", "greedy:" + group["E2"]}
    if not models or len(set(models)) != len(models) or not set(models) <= allowed:
        raise HTTPException(422, "Politiques absentes de la paire gelée pour cette graine")
