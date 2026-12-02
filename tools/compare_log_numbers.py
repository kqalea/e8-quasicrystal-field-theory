#!/usr/bin/env python3
"""數字不變比對器：把「舊日誌」與「翻譯後新日誌」的數值序列逐位對比。

用途：方案 B（只翻輸出字串、不動任何計算）的安全網。
翻譯不得改變任何數值，所以新舊日誌抽出的「數值序列」必須完全相同。

用法:
    python3 tools/compare_log_numbers.py OLD.log NEW.log
    python3 tools/compare_log_numbers.py --batch OLD_DIR NEW_DIR

退出碼 0 = 數值序列完全一致；1 = 有差異（會印出第一個差異的上下文）。
"""
import re
import sys
import os
import glob

# 數值 token：整數與小數，保留正負號與科學記號
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

# --fp-zero-tol T：把「兩邊都小於 T」的數值視為同一個機器零。
# 預設 0（嚴格逐位），CI 會傳 1e-12 以吸收跨平台浮點末位差異。
FP_ZERO_TOL = 0.0
for _i, _a in enumerate(__import__("sys").argv):
    if _a == "--fp-zero-tol" and _i + 1 < len(__import__("sys").argv):
        try:
            FP_ZERO_TOL = float(__import__("sys").argv[_i + 1])
        except ValueError:
            pass

# 牆鐘時間本來每次跑都不同，不是物理量，必須排除在嚴格比對之外
# 只挖掉「時間值本身」，不要整行跳過：整行跳過會連帶漏檢同一行上的物理數字
# （姊妹審查 total_diff 時發現的盲區，例如 "5-dir roundness CV: E8 = 0.3386% ...
# | time 2.69 s" 整行都沒被驗到）。必須中英雙語，兩種語言的日誌行為要對稱。
TIMING_SEG = re.compile(
    r"(?<![A-Za-z])(?:(?:total\s+)?time|elapsed|Runtime)\s*\]?\s*[:=]?\s*[0-9.]+\s*m?s"
    r"|solve/ensemble\s*[0-9.]+\s*s\s*/\s*[0-9.]+\s*s"
    r"|解/系綜\s*[0-9.]+\s*s\s*/\s*[0-9.]+\s*s"
    r"|耗時\s*[:：]?\s*[0-9.]+\s*m?s"
)


def numbers_of(text):
    """抽出 (數值字串, 該行前 70 字, 是否為計時值) 序列。

    計時片段先被挖掉，該行其餘的物理數值照常納入比對。
    回傳的第三欄固定是 False（保留欄位以維持 split_timing 的相容性）。
    """
    out = []
    for line in text.split("\n"):
        clean = TIMING_SEG.sub(" ", line)
        for m in NUM.finditer(clean):
            out.append((m.group(0), line.strip()[:70], False))
    return out


def split_timing(seq):
    """回傳 (非計時序列, 計時序列)。"""
    return ([x for x in seq if not x[2]], [x for x in seq if x[2]])


def show_diff(old, new, olabel, nlabel):
    a_all, b_all = numbers_of(old), numbers_of(new)
    a, ta = split_timing(a_all)
    b, tb = split_timing(b_all)
    print("  %-30s %5d 個物理數值 (+%d 計時)  ->  %-30s %5d (+%d 計時)"
          % (olabel, len(a), len(ta), nlabel, len(b), len(tb)))
    # 逐位比對（以浮點值比較，避免 -0.0 / 0 之類的表示差異）
    n = min(len(a), len(b))
    for i in range(n):
        try:
            va, vb = float(a[i][0]), float(b[i][0])
        except ValueError:
            va, vb = a[i][0], b[i][0]
        if va != vb:
            # --fp-zero-tol T：若兩邊都小於 T，視為同一個「數值零」。
            # 機器精度殘差（1e-15 級）在 macOS 與 Linux、不同 LLVM/FMA 下本來就會差最後
            # 一兩位；那不是物理漂移，硬要逐位相等會讓 CI 在跨平台掛掉。
            if FP_ZERO_TOL > 0.0:
                try:
                    if abs(float(va)) < FP_ZERO_TOL and abs(float(vb)) < FP_ZERO_TOL:
                        continue
                except (TypeError, ValueError):
                    pass
            print("  ✗ 第 %d 個數值不同: 舊 %r  新 %r" % (i + 1, a[i][0], b[i][0]))
            lo = max(0, i - 3)
            print("    舊上下文:")
            for j in range(lo, min(len(a), i + 4)):
                print("       [%4d] %-14s | %s" % (j + 1, a[j][0], a[j][1]))
            print("    新上下文:")
            for j in range(lo, min(len(b), i + 4)):
                print("       [%4d] %-14s | %s" % (j + 1, b[j][0], b[j][1]))
            return False
    if len(a) != len(b):
        i = n
        print("  ✗ 數值數量不同：舊 %d 個、新 %d 個（前 %d 個相同）" % (len(a), len(b), n))
        if len(a) > n:
            print("    舊多出來的:")
            for j in range(n, min(len(a), n + 5)):
                print("       [%4d] %-14s | %s" % (j + 1, a[j][0], a[j][1]))
        if len(b) > n:
            print("    新多出來的:")
            for j in range(n, min(len(b), n + 5)):
                print("       [%4d] %-14s | %s" % (j + 1, b[j][0], b[j][1]))
        return False
    print("  ✓ 數值序列完全一致（%d 個 token）" % len(a))
    return True


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)

    if args[0] == "--batch":
        if len(args) < 3:
            print("用法: --batch OLD_DIR NEW_DIR"); sys.exit(2)
        old_dir, new_dir = args[1], args[2]
        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(old_dir, "*.log")))
        ok = bad = missing = 0
        for n in names:
            op, np_ = os.path.join(old_dir, n), os.path.join(new_dir, n)
            if not os.path.exists(np_):
                print("  ⚠ 新目錄缺少 %s" % n); missing += 1; continue
            print("=" * 74)
            print(n)
            if show_diff(open(op, encoding="utf-8", errors="ignore").read(),
                         open(np_, encoding="utf-8", errors="ignore").read(), "舊", "新"):
                ok += 1
            else:
                bad += 1
        print()
        print("=" * 74)
        print("總結: 一致 %d 份 / 不一致 %d 份 / 缺少 %d 份" % (ok, bad, missing))
        sys.exit(0 if bad == 0 and missing == 0 else 1)

    if len(args) < 2:
        print(__doc__); sys.exit(2)
    ok = show_diff(open(args[0], encoding="utf-8", errors="ignore").read(),
                   open(args[1], encoding="utf-8", errors="ignore").read(),
                   os.path.basename(args[0]), os.path.basename(args[1]))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
