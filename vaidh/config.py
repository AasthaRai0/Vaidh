"""Central paths. Set VAIDH_PACK to the unzipped Applied_AI_Student_Pack folder."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PACK = Path(os.environ.get("VAIDH_PACK", PROJECT / "Applied_AI_Student_Pack")).resolve()
DATA = PACK / "data"
ARTIFACTS = PROJECT / "artifacts"
STORE = PROJECT / "store"          # registry + immutable blobs (delete to reset the demo)
CHECKED = PROJECT / "data_checked"  # hand-checked gold files created by us

SCOPE_PUBLIC = "public"
MATTER_A = "matter-a"
MATTER_B = "matter-b"
VALID_SCOPES = {SCOPE_PUBLIC, MATTER_A, MATTER_B}


def pack_path(rel: str) -> Path:
    """Resolve a path stored relative to the student-pack root."""
    return PACK / rel
