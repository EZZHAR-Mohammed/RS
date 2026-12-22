import hashlib
import json
import os
import re
from pathlib import Path

import yaml

from .data.acquire import RAW

ART=Path(os.getenv('ARTIFACT_ROOT','artifacts'))


def root(real:bool) -> Path:
    return RAW.parent/'processed'/('real' if real else 'fixture')


def config(name:str) -> dict:
    return yaml.safe_load((Path('configs')/(name+'.yaml')).read_text(encoding='utf8'))


def read(path:Path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path:Path, value) -> None:
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def folder(key:str, sub:str='runs') -> Path:
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,90}',key):
        raise ValueError('Identifiant non valide')
    path=ART/sub/key
    if not path.resolve().is_relative_to(ART.resolve()):
        raise ValueError('Dossier non autorisé')
    return path
