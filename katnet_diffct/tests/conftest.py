import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))   # katnet_diffct
sys.path.insert(0, str(REPO))           # KatNet reference package
