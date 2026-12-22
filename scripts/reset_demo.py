"""Reset the demo to a clean state (README 'reset the demo').

    python scripts/reset_demo.py            # clears client folders, caches, diagnostics, app workspace
    python scripts/reset_demo.py --all      # ALSO deletes generated artifacts (evaluations, trained models) - asks first
Never touches: the supplied data pack, your reviewed labels (data_checked/), source code.
"""
import argparse, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.config import ARTIFACTS, STORE

ap = argparse.ArgumentParser(); ap.add_argument("--all", action="store_true"); ap.add_argument("--yes", action="store_true")
a = ap.parse_args()
targets = [STORE, ARTIFACTS / "task5" / "workspace", ARTIFACTS / "task4" / "store", ARTIFACTS / "task2" / "index"]
if a.all:
    targets += [ARTIFACTS]
    if not a.yes and input("This deletes ALL generated artifacts including trained models. Type 'delete' to continue: ") != "delete":
        sys.exit("aborted")
for t in targets:
    if t.exists():
        shutil.rmtree(t, ignore_errors=True); print("removed", t)
print("demo reset. Re-load with: streamlit run app.py -> sidebar 'Load assignment demo files'")
