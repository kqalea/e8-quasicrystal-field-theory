import re, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
 ("9B-m3 v2","src/phase9/e8_phase9b_m3_lattice_aps_index.rs"),
 ("9B-m3 v1","src/phase9/e8_phase9b_m3_quasicrystal_aps_index.rs"),
 ("10A-m1","src/phase10/e8_phase10a_m1_nonabelian_ym_dynamics.rs"),
 ("10B-m2","src/phase10/e8_phase10b_m2_electroweak_higgs_e8.rs"),
 ("7.2","src/phase4_7/e8_phase7_2_common_lightcone.rs"),
 ("10A-m2","src/phase10/e8_phase10a_m2_quark_confinement_e8_vs_z3.rs"),
 ("9A-m1","src/phase9/e8_phase9a_m1_domain_wall_chiral_fermions.rs"),
 ("9A-m2","src/phase9/e8_phase9a_m2_four_messenger_lightcone.rs"),
 ("1.6","src/phase1/e8_planck_mvp.rs"),
]
# CJK 漢字 + CJK 標點 + 全形形式
CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
total = 0
for tag, rel in FILES:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        print("  %-9s (missing)" % tag); continue
    bad = []
    for ln, line in enumerate(open(p, encoding="utf-8").read().split("\n"), 1):
        code = line.split("//")[0] if "//" in line else line
        if CJK.search(code):
            bad.append((ln, line.strip()[:100]))
    total += len(bad)
    print("  %-9s %s" % (tag, ("%d 行未翻" % len(bad)) if bad else "OK"))
    for ln, t in bad[:6]:
        print("      L%-5d %s" % (ln, t))
print()
print("合計未翻行數:", total)