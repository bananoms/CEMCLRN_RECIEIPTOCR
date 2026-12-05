"""A small model registry: every trained model gets a version folder, its
metrics and the data it was trained on are recorded, and one version per
model kind is marked 'current' (the one that gets deployed)."""
import json
import shutil
import threading

from .config import MODEL_DIR
from .db import now

REGISTRY_PATH = MODEL_DIR / "registry.json"
KINDS = ("quality", "fields")
_lock = threading.Lock()


def _load():
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {k: {"current": None, "versions": []} for k in KINDS}


def _save(reg):
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def get():
    with _lock:
        return _load()


def next_version(kind):
    reg = get()
    return f"v{len(reg[kind]['versions']) + 1}"


def version_dir(kind, version):
    d = MODEL_DIR / kind / version
    d.mkdir(parents=True, exist_ok=True)
    return d


def register(kind, version, metrics, info, primary_metric):
    """Record a new version. Promote it automatically if it scores at least as
    well as the current version on the primary metric."""
    with _lock:
        reg = _load()
        entry = {"version": version, "created_at": now(), "metrics": metrics, **info}
        reg[kind]["versions"].append(entry)
        cur = next((v for v in reg[kind]["versions"] if v["version"] == reg[kind]["current"]), None)
        new_score = metrics.get(primary_metric, 0.0)
        cur_score = cur["metrics"].get(primary_metric, 0.0) if cur else -1.0
        promoted = new_score >= cur_score
        if promoted:
            reg[kind]["current"] = version
        entry["auto_promoted"] = promoted
        _save(reg)
        return promoted


def promote(kind, version):
    with _lock:
        reg = _load()
        if not any(v["version"] == version for v in reg[kind]["versions"]):
            raise KeyError(version)
        reg[kind]["current"] = version
        _save(reg)


def current(kind):
    reg = get()
    return reg[kind]["current"]


def reset():
    with _lock:
        if MODEL_DIR.exists():
            for kind in KINDS:
                shutil.rmtree(MODEL_DIR / kind, ignore_errors=True)
        _save({k: {"current": None, "versions": []} for k in KINDS})
