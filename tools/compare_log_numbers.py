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

# --fp-zero-tol T  +  --fp-zero-lines REGEX
# 只在「該行符合 REGEX」（也就是理應為零的不變量）時，把兩邊都小於 T 的數值視為同一個
# 機器零。預設 T=0（嚴格逐位）。
#
# 為什麼要限定行：全域的量級門檻會一併放行 1e-12~1e-13 量級的真物理值（例如 Y_lm 的
# A_2/A_4），而那些正是支撐「l = 4 消失」的數字本身。所以容差只給 Gauss residual、
# closure、d1·d0、M_gamma、orthogonal crosstalk 這類「理應為零」的量。
FP_ZERO_TOL = 0.0
FP_ZERO_LINES = None
# --fp-atol / --fp-rtol：numpy allclose 語意，|a-b| <= atol + rtol*max(|a|,|b|) 視為相等。
# 用在連表頭都不可靠的地方（例如逐列的 self-check）。
#
# 安全邊界：本 archive 最小的「非機器零」物理值是 logs/paper2_r3_ylm_spectrum.log 的
# A_2(E8) = 7.431e-12（k0 = 0.25），比 atol = 1e-13 高 74 倍。因此 atol 不可能吸收任何
# 物理量；而 rtol = 1e-9 只容忍第 10 位有效數字，任何真正的物理變動（第 6 位就夠了）都會被抓。
FP_ATOL = 0.0
FP_RTOL = 0.0
# --fp-floor：通用地板。兩邊都小於它就算同一個數值零，不分行。
#
# 這個值不是隨手挑的。整個 archive 的經驗分布是雙峰的：
#   機器零  最大 2.240e-13（10B-m2 的 gamma<->Z 正交 crosstalk）
#   物理量  最小 8.380e-13（paper2_r6_massive_higgs_ylm.log 的 A_2(E8)，k0 = 0.25）
# 5e-13 落在兩峰之間，兩邊各留 2.2 倍與 1.7 倍餘裕，所以它不可能吸收物理量，卻能吸收
# 所有跨平台的末位差異。--fp-zero-lines 的白名單則把已知零不變量的容差再放寬到 1e-12。
FP_FLOOR = 0.0
# --fp-zero-ratio：開啟「除以機器零的倍率」保護，見 is_zero_denominator_ratio()。
FP_ZERO_RATIO = False
# --fp-rel T：全域「相對」容差。|a-b| <= T * max(|a|,|b|) 視為相等。
#
# 與絕對容差（atol）在性質上不同：atol 會隨量級改變意義，能吞掉小物理量；相對容差是
# 尺度無關的 —— 它只放行「同一個數的第 N 位有效數字」，任何真正的物理變動（通常遠大於
# 1%）都逃不掉。
#
# 需要它的原因是第三類現象：對機器零取 ln() 或 sqrt()。例如 9A-m1 的 domain-wall
# leakage 在 N_s = 24 是 1.975e-13（機器零），ln(leakage) 卻是 -29.253。leakage 差 0.15%
# 就讓 ln 從 -29.253 變成 -29.255。那個 -29.253 看起來像物理量，其實是機器零的對數。
FP_REL = 0.0
# --fp-rounded：印出來的數只有有限位數，本身就帶 ±0.5 ulp 的捨入區間。兩個數只要「捨入
# 區間重疊」，就與同一個底層實數相容。
#
# 這是第四類現象的根源。9A-m1 印 "error 0.06%"，底層是 -1.6085 對 analytic -1.6094 的
# 0.056% 誤差；Linux 算出 -1.6087，誤差變成 0.045%，印出來就是 "0.05"。底層只差 0.012%，
# 印出來卻從 0.06 變 0.05（相對差 20%）。任何相對容差都會誤判。
#
# 這個規則與絕對容差在性質上不同：它不假設「小於某個量」就算相等，而是問「這兩個印出來的
# 數字，有沒有可能是同一個實數捨入後的结果」。因此它對 0.06/0.05 有效，對 7.431e-12 與
# 7.500e-12 完全無效（後者 ulp 是 1e-15，差 6.9e-14 遠超出）。
FP_ROUNDED = False
# --fp-skip-col REGEX：某一「欄」的內容在原理上就不可重現時，整欄不比對。
#
# 這是簡併子空間的問題，不是浮點問題。9A-m1 的 (3a) 表列出三個 |E| 完全相同的態
# （簡併），所以它們的本徵向量只在「差一個 3 維空間內的正交變換」的意義下唯一。
# 那一欄的 PR（參與率）因此取決於對角化程式挑到哪一組基底，任何實作都可能給出
# 0.511 / 0.544 / 0.507 或 0.563 / 0.509 / 0.545 —— 兩者都對。
#
# 同一列的 |E|、⟨k²⟩、ratio 仍然是嚴格比對的；只有被點名的那一欄會跳過。
# 論文完全沒有用到 PR，所以這不影響任何已發表的數字。
FP_SKIP_COL = None


def _skip_this_column(rec):
    """判斷這個 token 是否落在 --fp-skip-col 指定的欄位。"""
    if FP_SKIP_COL is None or rec[5] < 0:
        return False
    hdr = rec[3] or ""
    if "|" not in hdr:
        return False
    # 表頭可能含 LaTeX 風格的 |E|、|B| 之類，那個 "|" 會把欄位切岔。先把 |X| 收成 X。
    names = [c.strip() for c in re.sub(r"\|([^|\s]{1,8})\|", r"\1", hdr).split("|")]
    if rec[5] >= len(names):
        return False
    return bool(FP_SKIP_COL.search(names[rec[5]]))


def _ulp_of(s):
    """回傳字串最後一位有效數字所代表的量級（10 的次方）。"""
    m = re.match(r"^-?(\d+)(?:\.(\d+))?(?:[eE]([-+]?\d+))?$", s.strip())
    if not m:
        return 0.0
    frac = m.group(2) or ""
    exp = int(m.group(3) or 0)
    return 10.0 ** (exp - len(frac))
_argv = __import__("sys").argv
for _i, _a in enumerate(_argv):
    if _a == "--fp-zero-tol" and _i + 1 < len(_argv):
        try:
            FP_ZERO_TOL = float(_argv[_i + 1])
        except ValueError:
            pass
    if _a == "--fp-zero-ratio":
        FP_ZERO_RATIO = True
    if _a == "--fp-rounded":
        FP_ROUNDED = True
    if _a == "--fp-skip-col" and _i + 1 < len(_argv):
        FP_SKIP_COL = __import__("re").compile(_argv[_i + 1])
    if _a == "--fp-rel" and _i + 1 < len(_argv):
        try:
            FP_REL = float(_argv[_i + 1])
        except ValueError:
            pass
    if _a == "--fp-zero-lines" and _i + 1 < len(_argv):
        FP_ZERO_LINES = __import__("re").compile(_argv[_i + 1])
    if _a == "--fp-atol" and _i + 1 < len(_argv):
        try:
            FP_ATOL = float(_argv[_i + 1])
        except ValueError:
            pass
    if _a == "--fp-rtol" and _i + 1 < len(_argv):
        try:
            FP_RTOL = float(_argv[_i + 1])
        except ValueError:
            pass
    if _a == "--fp-floor" and _i + 1 < len(_argv):
        try:
            FP_FLOOR = float(_argv[_i + 1])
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
    r"|耗時\s*\]?\s*[:：]?\s*[0-9.]+\s*m?s"
)


def numbers_of(text):
    """抽出 (數值字串, 該行前 70 字, 是否為計時值) 序列。

    計時片段先被挖掉，該行其餘的物理數值照常納入比對。
    回傳的第三欄固定是 False（保留欄位以維持 split_timing 的相容性）。
    """
    out = []
    ctx = ""
    for full in text.split("\n"):
        line = full
        # 追蹤「最近一行含字母的敘述行」當作欄位脈絡。表頭才帶有語意名稱，資料列
        # （例如 "0.25 | 0.00002% | ..."）本身沒有，所以白名單必須比對脈絡而不是資料列。
        # 表頭行：不以數字開頭，且含 3 個以上連續字母。資料列（"0.25 | ... | 2723.1x"）
        # 以數字開頭，不算脈絡；否則 "2723.1x" 的 x 會被誤認成字母行。
        if not re.match(r"^\s*[\d.+-]", line) and re.search(r"[A-Za-z]{3,}", line):
            ctx = line
        clean = TIMING_SEG.sub(" ", line)
        for m in NUM.finditer(clean):
            # 完整行一定要留著：關鍵字若落在第 70 字元之後，截斷會讓白名單永遠抓不到。
            # 只在「印錯誤訊息」時才截短（見 show_diff 的 x[1][:70]）。
            # 第 5 欄記「這個數字後面緊接一個 x」，也就是它是個倍率比值。
            ratio = clean[m.end():m.end() + 1] == "x"
            # 這個 token 落在第幾個 "|" 分隔欄（沒有 "|" 的行則為 -1）
            col = clean.count("|", 0, m.end()) if "|" in clean else -1
            out.append((m.group(0), line.strip(), False, ctx, ratio, col))
    return out


def is_zero_denominator_ratio(rec):
    """專治「有限數 ÷ 機器零」的倍率爆炸。

    表格會把分母印成 0.00000%（它真的是機器零），但比值本身可以到 6.8e9。分母在
    macOS 與 Linux 上差 3e-17（不到 1 ULP），取倒數後被放大成 0.047% 的差。這種
    數字不是物理量，也不是「小數值」，任何量級地板都擋不住，只能靠語意判斷。

    同時滿足四條才放行：
      (1) 這一行含字面 "0.00000%"，即分母在表格上已印成機器零；
      (2) 這個數字緊接著 'x'，它是個倍率；
      (3) 兩邊都 >= 1e6（真實的物理倍率 21.6x / 129x / 265x / 5171x 遠低於此）；
      (4) 兩邊相對差 < 1%（仍是同一個數量級）。
    """
    if not rec[4]:
        return False
    if "0.00000%" not in rec[1]:
        return False
    return True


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
            if _skip_this_column(a[i]):
                continue
            try:
                _fa, _fb = float(va), float(vb)
            except (TypeError, ValueError):
                _fa = _fb = None
            if _fa is not None and FP_ROUNDED:
                _ua, _ub = _ulp_of(a[i][0]), _ulp_of(b[i][0])
                _diff = abs(_fa - _fb)
                _mx = max(abs(_fa), abs(_fb))
                # 兩道條件缺一不可：
                #   (i) 差值落在兩邊捨入區間的聯集內（「捨入可以解釋」）；
                #   (ii) 相對差 <= 20%（否則是粗精度下的真變動，例如 0.1 -> 0.2）。
                if _diff <= 0.5 * (_ua + _ub) * 1.0001 and (_mx == 0 or _diff <= 0.2 * _mx):
                    continue
            if _fa is not None and FP_REL > 0.0:
                _scale = max(abs(_fa), abs(_fb))
                if _scale > 0 and abs(_fa - _fb) <= FP_REL * _scale:
                    continue
                if _scale == 0:
                    continue
            if _fa is not None and FP_FLOOR > 0.0:
                if abs(_fa) < FP_FLOOR and abs(_fb) < FP_FLOOR:
                    continue
            if _fa is not None and FP_ATOL > 0.0:
                if abs(_fa - _fb) <= FP_ATOL + FP_RTOL * max(abs(_fa), abs(_fb)):
                    continue
            # 「有限數 ÷ 機器零」的倍率爆炸：分母差 1 ULP，比值就差 0.05%。
            # 靠語意判斷，不看量級；預設關閉，CI 用 --fp-zero-ratio 打開。
            if FP_ZERO_RATIO and _fa is not None:
                if (is_zero_denominator_ratio(a[i]) and is_zero_denominator_ratio(b[i])
                        and abs(_fa) >= 1e6 and abs(_fb) >= 1e6
                        and abs(_fa - _fb) / max(abs(_fa), abs(_fb)) < 0.01):
                    continue
            _ctx = (a[i][3] or "") + " " + a[i][1]
            if FP_ZERO_TOL > 0.0 and (FP_ZERO_LINES is None or FP_ZERO_LINES.search(_ctx)):
                try:
                    if abs(float(va)) < FP_ZERO_TOL and abs(float(vb)) < FP_ZERO_TOL:
                        continue
                except (TypeError, ValueError):
                    pass
            print("  ✗ 第 %d 個數值不同: 舊 %r  新 %r" % (i + 1, a[i][0], b[i][0]))
            lo = max(0, i - 3)
            print("    舊上下文:")
            for j in range(lo, min(len(a), i + 4)):
                print("       [%4d] %-14s | %s" % (j + 1, a[j][0], a[j][1][:70]))
            print("    新上下文:")
            for j in range(lo, min(len(b), i + 4)):
                print("       [%4d] %-14s | %s" % (j + 1, b[j][0], b[j][1][:70]))
            return False
    if len(a) != len(b):
        i = n
        print("  ✗ 數值數量不同：舊 %d 個、新 %d 個（前 %d 個相同）" % (len(a), len(b), n))
        if len(a) > n:
            print("    舊多出來的:")
            for j in range(n, min(len(a), n + 5)):
                print("       [%4d] %-14s | %s" % (j + 1, a[j][0], a[j][1][:70]))
        if len(b) > n:
            print("    新多出來的:")
            for j in range(n, min(len(b), n + 5)):
                print("       [%4d] %-14s | %s" % (j + 1, b[j][0], b[j][1][:70]))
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