from pathlib import Path
import os

ROOT = Path(os.environ.get("FLOWSCOPE_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
RUNTIME = ROOT / "runtime"
RESEARCH = ROOT / "research"


def resolve_record_path(value):
    """Rebase saved artifact paths after moving the project or mounting it in Docker."""
    original=Path(value)
    if original.exists():return original
    parts=str(value).replace('\\','/').split('/')
    candidates=[]
    for category in ['artifacts','output','research','data']:
        for i,part in enumerate(parts):
            if part.lower()!=category:continue
            candidate=(ROOT/category/Path(*parts[i+1:])).resolve()
            if candidate.is_relative_to(ROOT.resolve()):
                if candidate.exists():return candidate
                candidates.append(candidate)
    return candidates[0] if candidates else original


def ensure_dirs():
    for p in [DATA / "raw", DATA / "processed", DATA / "uploads", ARTIFACTS / "models",
              ARTIFACTS / "predictions", ARTIFACTS / "runs", RUNTIME, RESEARCH, ROOT / "output"]:
        p.mkdir(parents=True, exist_ok=True)
