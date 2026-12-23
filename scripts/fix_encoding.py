"""Make every text file this project writes/reads explicitly UTF-8 (needed on Windows, where the default is cp1252).

    python scripts/fix_encoding.py            # patches scripts/*.py, vaidh/*.py, app.py in place (backup: <file>.bak)
    python scripts/fix_encoding.py --check    # only lists what would change
Symptom it fixes: UnicodeDecodeError "'utf-8' codec can't decode byte 0x97/0x85" when reading artifacts/*.json, or
UnicodeEncodeError when a script writes Hindi text. After patching, delete the artifacts that were written before
(artifacts/task2/task2_report.json, artifacts/task5/dependability_report.json, ...) and re-run their scripts.
Safe to run twice (idempotent). Alternative without patching: set PYTHONUTF8=1 in the shell BEFORE running anything.
"""
import argparse, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()

def has_enc(s: str) -> bool:
    return "encoding=" in s

def patch_call(src: str, start: int, opener: str) -> tuple[str, bool]:
    """Find the call that starts at `start` (just after '(' of opener) and append encoding='utf-8' before its closing ')'."""
    depth, i, in_str, q = 1, start, False, ""
    while i < len(src) and depth:
        c = src[i]
        if in_str:
            if c == "\\": i += 1
            elif c == q: in_str = False
        elif c in "\"'": in_str, q = True, c
        elif c == "(": depth += 1
        elif c == ")": depth -= 1
        i += 1
    body = src[start:i - 1]
    if has_enc(body):
        return src, False
    new = body + (", " if body.strip() else "") + 'encoding="utf-8"'
    return src[:start] + new + src[i - 1:], True

changed = {}
for p in sorted(list((ROOT / "scripts").glob("*.py")) + list((ROOT / "vaidh").glob("*.py")) + [ROOT / "app.py"]):
    if p.name == "fix_encoding.py":
        continue
    src = p.read_text(encoding="utf-8"); orig = src; n = 0
    # 1) Path.write_text( / Path.read_text(
    for name in ("write_text(", "read_text("):
        pos = 0
        while (k := src.find("." + name, pos)) != -1:
            s2, did = patch_call(src, k + len(name) + 1, name)
            if did: src, n = s2, n + 1
            pos = k + len(name) + 1
    # 2) open(<path>, "w"|"a"|"r"...) for TEXT files: add encoding (skip binary modes)
    pos = 0
    while (m := re.compile(r"(?<![\w.])open\(").search(src, pos)):
        start = m.end()
        s2, did = patch_call(src, start, "open(")
        seg = s2[start:start + 200]
        if did and re.search(r"[\"'][rwa]b\+?[\"']", seg.split("encoding=")[0]):   # binary mode: undo
            pos = start; continue
        if did: src, n = s2, n + 1
        pos = start
    if src != orig:
        changed[p.relative_to(ROOT)] = n
        if not a.check:
            Path(str(p) + ".bak").write_text(orig, encoding="utf-8"); p.write_text(src, encoding="utf-8")
print(("would patch" if a.check else "patched"), len(changed), "files:", {str(k): v for k, v in changed.items()} or "nothing (already fine)")