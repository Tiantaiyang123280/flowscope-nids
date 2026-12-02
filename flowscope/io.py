import hashlib
import json
import math
import time
import uuid
from pathlib import Path
import numpy as np


def json_default(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def json_safe(value):
    """Convert unavailable estimator parameters to null, preserving strict JSON."""
    if isinstance(value, dict): return {str(k): json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray): return json_safe(value.tolist())
    if isinstance(value, np.generic): return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, Path): return str(value)
    return value


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(json_safe(obj), ensure_ascii=False, indent=2, default=json_default, allow_nan=False), encoding="utf-8")
    # Windows readers may briefly hold the destination without FILE_SHARE_DELETE.
    # Retain atomic replacement and preserve a failed temporary file for review.
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except OSError as error:
            transient = isinstance(error, PermissionError) or getattr(error, 'winerror', None) in (5, 32, 33)
            if not transient or attempt == 19:
                raise
            time.sleep(min(.01 * 2**min(attempt, 4), .16))


def read_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()
