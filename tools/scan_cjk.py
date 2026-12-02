"""Check that no engine source line still carries untranslated CJK output.

Line comments (// and ///) are exempt: they are documentation and stay in the
author's language. Everything else -- println! strings, assert! messages, format!
templates -- must be English.

Paths are discovered by globbing, so the same script works both in the original
layered layout (src/phaseN/...) and in the flattened public repository (src/*.rs).
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# CJK ideographs + CJK punctuation + fullwidth forms
CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")

files = sorted(glob.glob(os.path.join(ROOT, "src", "**", "*.rs"), recursive=True))
if not files:
    print("scan_cjk: no *.rs found under src/ -- refusing to report success")
    sys.exit(1)

total_bad = 0
for path in files:
    rel = os.path.relpath(path, ROOT)
    bad = []
    for ln, line in enumerate(open(path, encoding="utf-8").read().split("\n"), 1):
        code = line.split("//")[0] if "//" in line else line
        if CJK.search(code):
            bad.append((ln, line.strip()[:100]))
    total_bad += len(bad)
    if bad:
        print("  %-52s %d line(s) untranslated" % (rel, len(bad)))
        for ln, txt in bad[:5]:
            print("      L%-5d %s" % (ln, txt))
    else:
        print("  %-52s OK" % rel)

print()
print("checked %d sources, untranslated output lines: %d" % (len(files), total_bad))
sys.exit(0 if total_bad == 0 else 1)
