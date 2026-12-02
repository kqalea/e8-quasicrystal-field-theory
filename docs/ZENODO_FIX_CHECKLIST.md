# Zenodo 記錄 24735351 補正清單

> 記錄網址：https://zenodo.org/records/24735351
> 目前狀態：v1.0.1、作者 Chen, Yen-Fu 已正確、DOI 10.5281/zenodo.24735351
> 問題：描述只有 433 字（精簡版），缺 SCOPE AND NON-CLAIMS 與 KEY BENCHMARKS

---

## 一、要改的 4 個欄位

### ① Description（最重要）

目前 433 字的版本缺了三塊：

| 缺什麼 | 為什麼重要 |
|---|---|
| SCOPE AND NON-CLAIMS | 明說規範群是「hosted 不是 derived」、沒有 a → 0 外推、沒有 OS 反射正性、Lean 沒有 refinement link |
| KEY BENCHMARKS | 四個具體數字（χ = 1、A₄ 機器零、光錐 0.81–1.36%、Monte Carlo 0.78σ vs 32.4σ）|
| Contents 與 CI | 九支引擎、20 份日誌、21,044 數值、GitHub 連結 |

完整版已寫好在 `docs/ZENODO_DESCRIPTION_v1.0.1.html`（2,793 bytes，含 HTML 標籤，直接整份複製貼上 Zenodo 的 Description 欄位）。

### ② Title

| | 內容 |
|---|---|
| 現在 | e8-quasicrystal-field-theory: E8 -> H3 icosahedral quasicrystal lattice field theory engines |
| 建議 | Lattice Field Theory on Three-Dimensional E8 → H3 Icosahedral Quasicrystals: Zero-Dependency DEC and Regge Engines, Rotational-Isotropy Suppression, and a Four-Spin Infrared Light Cone |

理由：現在的標題是 repo slug 風格，不是論文標題；Zenodo 是引用來源，該用正式標題。

### ③ Language

目前 None → 改成 eng（English）。

### ④ Related identifiers

目前只有 isSupplementTo → GitHub。建議加一條 Paper 1 的 DOI（若存在）：

| identifier | relation |
|---|---|
| 10.5281/zenodo.24704950 | isSupplementedBy |

---

## 二、操作步驟

1. 登入 Zenodo，開 https://zenodo.org/records/24735351
2. 點右上 Edit
3. Description 欄位：整份刪掉，貼上 `docs/ZENODO_DESCRIPTION_v1.0.1.html` 的全部內容
4. Title 欄位：換成上面 ② 的字串
5. Language：選 English
6. Related identifiers：加 Paper 1 的 DOI（可選）
7. 點 Publish

---

## 三、注意事項

Zenodo 的 v1.0.1 是「已發佈版本」，編輯會產生新版本（v1.0.2），DOI 不變但 version 字串會變。

三個選項：
- (a) 直接編輯並發佈新版本 → version 變 v1.0.2，描述更新
- (b) 先取消發佈（unpublish）再改 → Zenodo 對已發佈記錄有 24 小時的可取消窗口
- (c) 保留 v1.0.1，在 GitHub release notes 補描述 → Zenodo 那份不動

建議 (a)，因為描述是引用者看到的第一手資訊，值得一個版本號。

---

## 四、本機檔案同步

改完 Zenodo 後，.zenodo.json 的 title 也要同步（本清單已經改好），否則下次發佈會被覆蓋回舊標題。
