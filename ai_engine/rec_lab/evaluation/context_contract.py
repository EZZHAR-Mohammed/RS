"""Recover the integer seed keys used by the contextual runner before JSON serialization."""

from ..common import fingerprint


def protocol_hash(protocol: dict) -> str:
    pairs = protocol["pairs"]
    if set(pairs) != {str(seed) for seed in protocol["seeds"]}:
        raise ValueError("Graines des paires incompatibles")
    return fingerprint(dict(protocol, pairs={int(seed): group for seed, group in pairs.items()}))
