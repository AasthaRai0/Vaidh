"""Check the submission against the assignment's list, then build the code ZIP.

    python scripts/preflight_and_zip.py                 # checks only
    python scripts/preflight_and_zip.py --zip           # checks, then submission/vaidh_submission.zip if nothing FAILED
Options: --include-checkpoints (add trained transformer folders), --run-tests
The ZIP never contains: virtual environments, __pycache__, store/, caches, the supplied data pack, API-key-looking files.
"""
import argparse, hashlib, json, re, subprocess, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vaidh.config import ARTIFACTS, CHECKED

ap = argparse.ArgumentParser(); ap.add_argument("--zip", action="store_true"); ap.add_argument("--include-checkpoints", action="store_true"); ap.add_argument("--run-tests", action="store_true")
a = ap.parse_args()
res = []
def chk(level, name, ok, detail=""):
    res.append((level if not ok else "PASS", name, detail)); print(f"{'PASS' if ok else level:5s} {name} {('- ' + detail) if detail else ''}")

# ---- content required by the assignment
readme = ROOT / "README.md"
chk("FAIL", "README.md exists", readme.exists())
rt = readme.read_text(encoding="utf-8", errors="ignore").lower() if readme.exists() else ""
for key, why in [("pip install", "installation commands"), ("streamlit run", "startup command"), ("tesseract", "required software"), ("vaidh_pack", "where to put the supplied data"),
                 ("task3_train", "reranker reproduction"), ("train_meeting", "meeting model reproduction"), ("reset_demo", "reset the demo"), ("ablation", "ablation rerun"),
                 ("minute", "preparation time / downloads"), ("ai ", "AI-help statement"), ("unfinished", "unfinished work")]:
    chk("WARN", f"README mentions '{key}' ({why})", key in rt)
rep = [p for p in (ROOT / "docs" / "REPORT.pdf", ROOT / "REPORT.pdf", ROOT / "docs" / "REPORT.md") if p.exists()]
chk("FAIL", "technical report present (docs/REPORT.pdf preferred)", bool(rep), str(rep[0].relative_to(ROOT)) if rep else "")
if rep and rep[0].suffix == ".pdf":
    try:
        import pymupdf
        n = len(pymupdf.open(rep[0])); chk("FAIL", "report is at most two pages", n <= 2, f"{n} pages")
    except Exception as e:
        chk("WARN", "could not count report pages", False, str(e))
elif rep:
    chk("WARN", "report is Markdown - export to PDF and check it is <= 2 pages", False)

# ---- labels, models, artifacts
from vaidh.rerank import load_rows, validate_dataset
pairs = CHECKED / "reranker_pairs.jsonl"
if pairs.exists():
    rows = load_rows(pairs); v = validate_dataset(rows, require_checked=True)
    chk("FAIL", ">= 60 relevance examples, ALL human-checked and valid", v["ok"] and len(rows) >= 60,
        f"{v['stats']['rows']} rows, {v['stats']['checked_rows']} checked; {(v['errors'] + v['requirement_gaps'])[:2]}")
else:
    chk("FAIL", "reranker pairs file exists", False)
fz = ARTIFACTS / "task3" / "models" / "FROZEN.json"
if fz.exists():
    f = json.loads(fz.read_text(encoding="utf-8"))
    ok = all(hashlib.sha256((fz.parent / m["file"]).read_bytes()).hexdigest() == m["sha256"] for m in f["models"].values())
    chk("FAIL", "both reranker configurations frozen and unchanged", ok and not f["dry_run_unchecked_labels"], f"dry_run={f['dry_run_unchecked_labels']}, backend={f['dense_backend']}")
    chk("WARN", "reranker trained with the neural Dense backend (not the LSA fallback)", f["dense_backend"].startswith("st:"), f["dense_backend"])
else:
    chk("FAIL", "reranker models frozen (python scripts/task3_train.py)", False)
need = ["task1/task1_report.json", "task1/ocr_identifier_check.json", "task2/results.md", "task2/task2_report.json", "task3/public_eval.json", "task3/results.md", "task3/training_log.jsonl", "task3/predictions_public.jsonl",
        "meeting/meeting_eval.json", "meeting/training_log.jsonl", "meeting/predictions_finetuned_public_eval.jsonl", "task4/review/review_report.json", "task4/matter-a/minutes.json",
        "task5/dependability_report.md", "answer_facts.md"]
for n in need:
    chk("FAIL", f"artifact artifacts/{n}", (ARTIFACTS / n).exists())
mm = ARTIFACTS / "meeting" / "model"
chk("WARN", "meeting model folder exists locally", mm.exists())
if (ARTIFACTS / "task2" / "task2_report.json").exists():
    d = json.loads((ARTIFACTS / "task2" / "task2_report.json").read_text(encoding="utf-8"))["dense"]["model"]
    chk("FAIL", "Task 2 Dense numbers come from a neural model, not the LSA fallback", "NOT a neural" not in d, d)
if list((ARTIFACTS / "task5").glob("latency_*.md")):
    chk("WARN", "Task 5 latency measured with the neural backend", any("lsa" not in p.name for p in (ARTIFACTS / "task5").glob("latency_*.md")))
if a.run_tests:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True)
    chk("FAIL", "pytest passes", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:])

# ---- what goes into the ZIP
EXCL_DIRS = {".venv", "venv", "env", "__pycache__", ".pytest_cache", ".git", "store", "workspace", "node_modules", "submission", "index", "Applied_AI_Student_Pack"}
def skip(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if any(part in EXCL_DIRS for part in rel.parts) or p.suffix in (".zip", ".pyc") or p.name in (".env", ".DS_Store"):
        return True
    if "runs" in rel.parts and "meeting" in rel.parts:                       # per-LR training checkpoints
        return True
    if not a.include_checkpoints and "meeting" in rel.parts and "model" in rel.parts:
        return True
    return False
files = [p for p in ROOT.rglob("*") if p.is_file() and not skip(p)]
size = sum(p.stat().st_size for p in files) / 2**20
chk("WARN", "ZIP size is reasonable (< 100 MiB)", size < 100, f"{len(files)} files, {size:.1f} MiB")
if not a.include_checkpoints and mm.exists():
    chk("WARN", "meeting model is NOT in the ZIP: README must say where it is hosted or how to rebuild it (python scripts/train_meeting.py)", False, "or rerun with --include-checkpoints")
pat = re.compile(r"(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*[:=]\s*['\"]?[A-Za-z0-9]{16,}|password\s*[:=]\s*\S+|BEGIN (RSA |)PRIVATE KEY|hf_[A-Za-z0-9]{20,})", re.I)
hits = []
for p in files:
    if p.suffix in (".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".cfg", ".yml", ".yaml", ".env") and p.stat().st_size < 3_000_000:
        m = pat.search(p.read_text(errors="ignore", encoding="utf-8"))
        if m: hits.append(f"{p.relative_to(ROOT)}: {m.group()[:20]}...")
chk("FAIL", "no API keys / passwords in files to be zipped", not hits, "; ".join(hits[:3]))

fails = [r for r in res if r[0] == "FAIL"]; warns = [r for r in res if r[0] == "WARN"]
print(f"\n{len(res) - len(fails) - len(warns)} passed, {len(warns)} warnings, {len(fails)} FAILED")
if a.zip:
    if fails:
        sys.exit("not building the ZIP while checks FAIL (fix them first)")
    out = ROOT / "submission" / "vaidh_submission.zip"; out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path("vaidh_submission") / p.relative_to(ROOT))
    print(f"built {out} ({out.stat().st_size / 2**20:.1f} MiB). Open it, unzip into a NEW folder and follow your own README before uploading.")
sys.exit(1 if fails else 0)
