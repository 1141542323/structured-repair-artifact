#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMS = [
    "zhao" + "yi",
    "liu" + "junyuan",
    "SJ" + "TU",
    "Shang" + "hai",
    "Jun" + "yi",
    "Jun" + "yuan",
    "rtx" + "-node",
    "218" + ".23",
    "/" + "data" + "/",
    "/" + "home" + "/" + "zhao" + "yi",
]
PATTERN = re.compile("|".join(re.escape(term) for term in TERMS))
SKIP_SUFFIXES = {".png", ".zip"}
SKIP_NAMES = {"CHECKSUMS.sha256"}

def main() -> None:
    hits = []
    bad_files = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in {".git", "__pycache__"} for part in rel.parts):
            bad_files.append(str(rel))
            continue
        if path.is_file() and (path.suffix == ".pyc" or path.name in {"http_debug.jsonl", "http_error_debug.jsonl"}):
            bad_files.append(str(rel))
        if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES or path.name in SKIP_NAMES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if PATTERN.search(line):
                hits.append(f"{rel}:{lineno}:{line[:240]}")
                if len(hits) >= 100:
                    break
    if hits or bad_files:
        print("ANONYMITY AUDIT FAILED")
        for item in bad_files:
            print("disallowed-file", item)
        for hit in hits:
            print("identity-hit", hit)
        sys.exit(1)
    print("ANONYMITY AUDIT PASSED")

if __name__ == "__main__":
    main()
