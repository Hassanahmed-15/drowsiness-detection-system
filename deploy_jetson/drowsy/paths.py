"""Repository-relative paths, so the system runs from any working directory."""
import sys
from pathlib import Path

DEPLOY_DIR = Path(__file__).resolve().parent.parent
VENDOR_DIR = DEPLOY_DIR / "vendor"

# Each vendored module keeps the import layout of its own branch.
_VENDOR_PATHS = [
    VENDOR_DIR / "sg1",   # import Sg1_Pipeline
    VENDOR_DIR / "sg2",   # import sg2_eye
    VENDOR_DIR / "sg3",   # import sg3
    VENDOR_DIR / "sg4",   # import sg4
    VENDOR_DIR / "sg5",   # import hybrid_fusion, decision_rules
]


def add_vendor_paths():
    for p in reversed(_VENDOR_PATHS):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def resolve(path):
    """Absolute path; relative paths are taken from deploy_jetson/."""
    if path is None:
        return None
    p = Path(path).expanduser()
    return p if p.is_absolute() else (DEPLOY_DIR / p).resolve()
