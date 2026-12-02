from __future__ import annotations
import hashlib, json
from pathlib import Path

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def write_json_new(path: Path,payload: object) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f: json.dump(payload,f,indent=2,sort_keys=True); f.write('\n')

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

