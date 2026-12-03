"""KKBox counterfactual orchestrator. From the project root (Windows: run the DiCE stage via -c, not runpy):
  python -m src.cf_kkbox.run --stage manifest      # pre-run hashes (frozen models, inputs, February outputs, XAI outputs)
  python -m src.cf_kkbox.run --stage design        # eligible users, DiCE sample, pilot, feature classification
  python -m src.cf_kkbox.run --stage enumerate     # exact enumeration of the action space for ALL eligible users
  python -c "from src.cf_kkbox import run; run.dice('pilot')"   # then run.dice('full')
  python -m src.cf_kkbox.run --stage evaluate
  python -m src.cf_kkbox.run --stage summarise
  python -m src.cf_kkbox.run --stage verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

from src.cf_kkbox import config as C
from src.utils.paths import PROJECT_ROOT

MANIFEST = PROJECT_ROOT / "outputs" / "reports" / "run_logs" / "cf_kkbox_pre_run_sha256.txt"
LOG = PROJECT_ROOT / "outputs" / "reports" / "run_logs" / "cf_kkbox.log"


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _protected_files() -> list:
    rl = PROJECT_ROOT / "outputs" / "reports" / "run_logs"
    files = set()
    for man in ("xai_kkbox_pre_run_sha256.txt", "kkbox_test_outputs_sha256.txt"):
        for ln in (rl / man).read_text().splitlines():
            if ln.strip():
                rel = ln.split(" *", 1)[1].strip() if " *" in ln else ln.split(None, 1)[1].strip()
                files.add(PROJECT_ROOT / rel)
    for d in ("outputs/xai/kkbox", "outputs/figures/xai_kkbox"):
        files |= {p for p in (PROJECT_ROOT / d).rglob("*") if p.is_file()}
    for r in ("kkbox_modelling_report.md", "kkbox_xai_report.md"):
        files.add(PROJECT_ROOT / "outputs" / "reports" / r)
    return sorted(files)


def manifest():
    if MANIFEST.exists():
        print("manifest exists; not overwritten:", MANIFEST)
        return
    lines = [f"{_sha(p)} *{p.relative_to(PROJECT_ROOT).as_posix()}" for p in _protected_files()]
    MANIFEST.write_text("\n".join(lines) + "\n", newline="\n")
    print(len(lines), "files hashed ->", MANIFEST)


def verify() -> dict:
    from src.kkbox_model import run as KR
    lines = [ln.split(" *", 1) for ln in MANIFEST.read_text().splitlines() if ln.strip()]
    bad = [rel for h, rel in lines if _sha(PROJECT_ROOT / rel) != h]
    res = {"manifest_files": len(lines), "changed": bad, "frozen_artefacts_verified": KR.verify_frozen(),
           "inputs_verified": KR.verify_inputs(), "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (C.OUT / "verify_after.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if bad:
        raise SystemExit("protected files changed")
    return res


def log(msg: str):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    print(msg, flush=True)


def dice(which: str = "full", workers: int = C.WORKERS):
    from src.cf_kkbox import generate as G
    from src.kkbox_model.tune import keep_awake
    keep_awake()
    G.run(which, workers, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["manifest", "design", "enumerate", "evaluate", "summarise", "verify"])
    a = ap.parse_args()
    if a.stage == "manifest":
        manifest()
    elif a.stage == "design":
        from src.cf_kkbox import design
        r = design.design()
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("_rows")}, indent=1))
    elif a.stage == "enumerate":
        from src.cf_kkbox import enumeration
        enumeration.run_all(log)
    elif a.stage == "evaluate":
        from src.cf_kkbox import evaluate
        evaluate.run_all(log)
    elif a.stage == "summarise":
        from src.cf_kkbox import summarise
        summarise.main()
    elif a.stage == "verify":
        verify()


if __name__ == "__main__":
    main()
