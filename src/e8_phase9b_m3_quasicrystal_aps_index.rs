//! Phase 9B 模組 3（v2）— 真實 2D 非週期 E8 (A4 ⊂ E8 -> H2) 準晶貼片之晶格 APS η 不變量與譜流驗證
//! 編譯執行：rustc -O e8_phase9b_m3_quasicrystal_aps_index.rs -o e8_phase9b_m3_qc && ./e8_phase9b_m3_qc
//!
//! 物理與數學構造（嚴格承襲 v1 與 Fukaya–Onogi–Yamaguchi 晶格 APS 框架）：
//!   1. 準晶來源：A4 根格 {n ∈ Z^5 | Σ n_k = 0} ⊂ A4 ⊕ A4 ⊂ E8 經精確 5×5 正交矩陣投影至
//!      2D 物理平面 H2（10 重黃金對稱）⊕ 2D 正交視窗 E_⊥（圓視窗 r_⊥ ≤ w_⊥），並歸一至平均胞腔面積 1。
//!   2. 協變半密度 Voronoi-DEC 算子（嚴格厄米，通吃任意非週期 2D 貼片）：
//!        (G_μ[U])_{ik} = (L*_{ik} n_{ik,μ} / (2 √(A_i A_k))) U_{ik},   U_{ik} = exp(-i φ_{ik})
//!        (L̃[U])_{ii}   = (1 / A_i) Σ_{k ∈ all nbr(i)} (L*_{ik} / d_{ik})
//!        (L̃[U])_{ik}   = -(L*_{ik} / d_{ik}) / √(A_i A_k) · U_{ik}    (k ∈ int)
//!        H_DW[U]       = σ_3 (σ_1 G_x[U] + σ_2 G_y[U] + (r_W/2) L̃[U] + M(r))
//!   3. 四道防自嗨硬把關：
//!        (a) 2D Voronoi 幾何閉合 < 1e-13、人工邊 = 0、對偶邊長對稱 < 1e-13、max|H - H^T| < 1e-13
//!        (b) 等密度 Z^2 經由同一套非結構化 Voronoi-DEC 算子精確重現 Ind_APS(Q) = Q (Q = 0..4)
//!        (c) 真實 E8 準晶貼片於原點 (0,0) 與哥白尼非原點 (0.37, 0.53) 皆精確命中 Q = 0..4 且與 Q=3 譜流一致
//!        (d) 隨機局域 U(1) 規範變換 φ_{ij} -> φ_{ij} + χ_j - χ_i 下，全譜與 Ind_APS 嚴格不變 (< 1e-13)
//!
//! 誠實邊界聲明：
//!   本引擎證明非週期 E8 準晶有邊界貼片上之晶格 APS η 不變量精確等於整數拓撲荷 Q（無需週期性或平移對稱）；
//!   但 Q = 3 仍屬內部拓撲荷輸入，尚未從 E8 動態能量極小化導出「為何宇宙必選 Q = 3」。

use std::f64::consts::PI;
use std::time::Instant;

// =============================================================================
// 第 1 節：2D 基礎向量與實對稱特徵值求解器 (Householder TRED1 + Implicit QL)
// =============================================================================

#[derive(Clone, Copy, Debug)]
struct Vec2 {
    x: f64,
    y: f64,
}

impl Vec2 {
    #[inline]
    fn new(x: f64, y: f64) -> Self { Self { x, y } }
    #[inline]
    fn zero() -> Self { Self { x: 0.0, y: 0.0 } }
    #[inline]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y) }
    #[inline]
    fn scale(self, s: f64) -> Self { Self::new(self.x * s, self.y * s) }
    #[inline]
    fn dot(self, o: Self) -> f64 { self.x * o.x + self.y * o.y }
    #[inline]
    fn cross(self, o: Self) -> f64 { self.x * o.y - self.y * o.x }
    #[inline]
    fn norm2(self) -> f64 { self.dot(self) }
    #[inline]
    fn norm(self) -> f64 { self.norm2().sqrt() }
    #[inline]
    fn unit(self) -> Self {
        let n = self.norm();
        if n > 0.0 { self.scale(1.0 / n) } else { Self::zero() }
    }
}

/// 僅求實對稱矩陣全部特徵值（Householder TRED1 + Implicit QL TQL1）
fn symmetric_eigenvalues(a_in: &[f64], n: usize) -> Vec<f64> {
    if n == 0 { return vec![]; }
    if n == 1 { return vec![a_in[0]]; }
    let mut z = a_in.to_vec();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 0 {
            for k in 0..=l { scale += z[i * n + k].abs(); }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    let mut g_acc = 0.0;
                    for k in 0..=j { g_acc += z[j * n + k] * z[i * n + k]; }
                    for k in (j + 1)..=l { g_acc += z[k * n + j] * z[i * n + k]; }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_val = z[i * n + j];
                    let g_val = e[j] - hh * f_val;
                    e[j] = g_val;
                    for k in 0..=j { z[j * n + k] -= f_val * e[k] + g_val * z[i * n + k]; }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    for i in 0..n { d[i] = z[i * n + i]; }
    for i in 1..n { e[i - 1] = e[i]; }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() + dd == dd { break; }
                m += 1;
            }
            if m == l { break; }
            iter += 1;
            if iter > 120 { break; }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut deflated = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    d
}

// =============================================================================
// 第 2 節：A4 ⊂ E8 -> H2 非週期準晶點雲（精確枚舉，零漏點）與等密度 Z^2 對照組
// =============================================================================

/// 精確枚舉 A4 根格 {n ∈ Z^5 | Σ n_k = 0} ⊂ A4 ⊕ A4 ⊂ E8 之 2D 切投準晶點雲，
/// 歸一至單位平均面積密度（a_eff ≈ 1.0）
fn generate_a4_e8_2d_points(r_box_eff: f64, w_perp: f64) -> Vec<Vec2> {
    let sqrt5 = 5.0_f64.sqrt();
    let rho_raw = PI * w_perp * w_perp / sqrt5;
    let a_raw = rho_raw.powf(-0.5);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw + 1e-12;
    let w2 = w_perp * w_perp + 1e-12;

    // 精確 5×5 正交 DFT 投影基底（作用在 Σ n_k = 0 上嚴格等距）
    let fac = (2.0_f64 / 5.0).sqrt();
    let mut cp = [0.0; 5];
    let mut sp = [0.0; 5];
    let mut cq = [0.0; 5];
    let mut sq = [0.0; 5];
    for k in 0..5 {
        let th1 = 2.0 * PI * (k as f64) / 5.0;
        let th2 = 4.0 * PI * (k as f64) / 5.0;
        cp[k] = fac * th1.cos();
        sp[k] = fac * th1.sin();
        cq[k] = fac * th2.cos();
        sq[k] = fac * th2.sin();
    }

    // 嚴格解析上界：|n_k| <= (2/√5) √(r_raw² + w_perp²)，保證 100% 無漏點
    let lim = (0.90 * (r_raw * r_raw + w_perp * w_perp).sqrt()).ceil() as i32;
    let mut pts: Vec<Vec2> = Vec::new();
    for n0 in -lim..=lim {
        let f0 = n0 as f64;
        for n1 in -lim..=lim {
            let f1 = n1 as f64;
            for n2 in -lim..=lim {
                let f2 = n2 as f64;
                for n3 in -lim..=lim {
                    let n4 = -(n0 + n1 + n2 + n3);
                    if n4.abs() > lim { continue; }
                    let f3 = n3 as f64;
                    let f4 = n4 as f64;
                    let qx = f0 * cq[0] + f1 * cq[1] + f2 * cq[2] + f3 * cq[3] + f4 * cq[4];
                    let qy = f0 * sq[0] + f1 * sq[1] + f2 * sq[2] + f3 * sq[3] + f4 * sq[4];
                    if qx * qx + qy * qy > w2 { continue; }
                    let px = f0 * cp[0] + f1 * cp[1] + f2 * cp[2] + f3 * cp[3] + f4 * cp[4];
                    let py = f0 * sp[0] + f1 * sp[1] + f2 * sp[2] + f3 * sp[3] + f4 * sp[4];
                    if px * px + py * py <= r_raw2 {
                        pts.push(Vec2::new(px / a_raw, py / a_raw));
                    }
                }
            }
        }
    }
    pts.sort_by(|a, b| {
        a.norm2().partial_cmp(&b.norm2()).unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
    });
    pts
}

/// 等密度 2D 立方（正方）晶格對照組（a = 1.0，用於驗證同一套 Voronoi-DEC 管線零偏誤）
fn generate_z2_points(r_box_eff: f64) -> Vec<Vec2> {
    let lim = r_box_eff.ceil() as i32;
    let r2 = r_box_eff * r_box_eff + 1e-12;
    let mut pts = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            let p = Vec2::new(ix as f64, iy as f64);
            if p.norm2() <= r2 {
                pts.push(p);
            }
        }
    }
    pts.sort_by(|a, b| {
        a.norm2().partial_cmp(&b.norm2()).unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
    });
    pts
}

// =============================================================================
// 第 3 節：精確 2D 凸多邊形半平面裁切與 2D Voronoi-DEC 貼片
// =============================================================================

struct ConvexPoly2D {
    /// 逆時針頂點列表；第 k 條邊為 verts[k] -> verts[(k+1)%m]，對應鄰居標籤 tags[k]
    verts: Vec<Vec2>,
    tags: Vec<Option<usize>>,
}

impl ConvexPoly2D {
    fn square(center: Vec2, half: f64) -> Self {
        let verts = vec![
            center.add(Vec2::new(-half, -half)),
            center.add(Vec2::new( half, -half)),
            center.add(Vec2::new( half,  half)),
            center.add(Vec2::new(-half,  half)),
        ];
        Self { verts, tags: vec![None; 4] }
    }

    fn max_radius2(&self, center: Vec2) -> f64 {
        self.verts.iter().map(|v| v.sub(center).norm2()).fold(0.0_f64, f64::max)
    }

    /// Sutherland–Hodgman 半平面裁切：(x - mid)·normal <= 0，精確保留每條邊之鄰居 ID
    fn clip_halfplane(&mut self, mid: Vec2, normal: Vec2, neighbor_id: usize) {
        const EPS: f64 = 1e-12;
        let m = self.verts.len();
        if m < 3 { return; }
        let dists: Vec<f64> = self.verts.iter().map(|v| v.sub(mid).dot(normal)).collect();
        let any_out = dists.iter().any(|&d| d > EPS);
        if !any_out { return; }

        let mut nv: Vec<Vec2> = Vec::with_capacity(m + 2);
        let mut nt: Vec<Option<usize>> = Vec::with_capacity(m + 2);
        for k in 0..m {
            let kn = (k + 1) % m;
            let va = self.verts[k];
            let vb = self.verts[kn];
            let da = dists[k];
            let db = dists[kn];
            let in_a = da <= EPS;
            let in_b = db <= EPS;
            let tag = self.tags[k];

            if in_a && in_b {
                nv.push(va);
                nt.push(tag);
            } else if in_a && !in_b {
                let t = da / (da - db);
                let vh = va.add(vb.sub(va).scale(t));
                nv.push(va);
                nt.push(tag);
                nv.push(vh);
                nt.push(Some(neighbor_id));
            } else if !in_a && in_b {
                let t = da / (da - db);
                let vh = va.add(vb.sub(va).scale(t));
                nv.push(vh);
                nt.push(tag);
            }
        }

        // 剔除零長度退化邊（相鄰頂點重合時保留後一條有效邊之標籤）
        let mm = nv.len();
        let mut fv: Vec<Vec2> = Vec::with_capacity(mm);
        let mut ft: Vec<Option<usize>> = Vec::with_capacity(mm);
        for k in 0..mm {
            let kn = (k + 1) % mm;
            if nv[kn].sub(nv[k]).norm2() > 1e-20 {
                fv.push(nv[k]);
                ft.push(nt[k]);
            }
        }
        self.verts = fv;
        self.tags = ft;
    }

    /// 回傳 (面積, 邊列表 (全局鄰居ID, 對偶邊長 L*, 外法向), 人工邊數, 頂點環)
    fn area_and_edges(&self) -> (f64, Vec<(usize, f64, Vec2)>, usize, Vec<Vec2>) {
        let m = self.verts.len();
        let mut area2 = 0.0;
        let mut edges = Vec::with_capacity(m);
        let mut n_art = 0usize;
        for k in 0..m {
            let va = self.verts[k];
            let vb = self.verts[(k + 1) % m];
            area2 += va.cross(vb);
            let e = vb.sub(va);
            let len = e.norm();
            if len > 1e-11 {
                let nrm = Vec2::new(e.y / len, -e.x / len); // CCW 多邊形之單位外法向
                match self.tags[k] {
                    Some(nb) => edges.push((nb, len, nrm)),
                    None => n_art += 1,
                }
            }
        }
        (0.5 * area2.abs(), edges, n_art, self.verts.clone())
    }
}

struct DecPatch2D {
    n_int: usize,
    pos: Vec<Vec2>,                          // 內域點座標（壓縮索引 0..n_int）
    area: Vec<f64>,                          // 2D Voronoi 胞腔面積 A_i
    diag_lap: Vec<f64>,                      // 完整 Dirichlet 拉普拉斯對角項 (1/A_i) Σ_{all nbr} L*/d
    int_nbr: Vec<Vec<(usize, f64, f64, Vec2)>>, // 內域鄰居 (ck, L*_{ik}, d_{ik}, n_{ik})
    v_verts: Vec<Vec2>,                      // 去重後的 Voronoi 頂點（對偶 Delaunay 面片中心）
    v_cells: Vec<Vec<usize>>,                // 每個 Voronoi 頂點共享之內域站點（CCW 排列）
    a_eff: f64,
    n_art: usize,
    max_closure: f64,
    max_len_sym: f64,
    max_normal_err: f64,
}

fn build_dec_patch_2d(points: &[Vec2], r_int: f64) -> DecPatch2D {
    let n = points.len();
    let is_int: Vec<bool> = points.iter().map(|p| p.norm() <= r_int).collect();
    let mut cidx = vec![usize::MAX; n];
    let mut members = Vec::new();
    for i in 0..n {
        if is_int[i] {
            cidx[i] = members.len();
            members.push(i);
        }
    }
    let nd = members.len();

    let mut pos = Vec::with_capacity(nd);
    let mut area = Vec::with_capacity(nd);
    let mut diag_lap = vec![0.0_f64; nd];
    let mut int_nbr: Vec<Vec<(usize, f64, f64, Vec2)>> = vec![Vec::new(); nd];
    let mut n_art_tot = 0usize;
    let mut max_closure = 0.0_f64;
    let mut max_normal_err = 0.0_f64;

    let mut v_verts: Vec<Vec2> = Vec::new();
    let mut v_cells_raw: Vec<Vec<usize>> = Vec::new();
    let mut v_has_ext: Vec<bool> = Vec::new();

    for (ci, &gi) in members.iter().enumerate() {
        let pi = points[gi];
        let mut dists: Vec<(f64, usize)> = Vec::new();
        for j in 0..n {
            if j == gi { continue; }
            let d2 = points[j].sub(pi).norm2();
            if d2 < 36.0 { dists.push((d2, j)); }
        }
        dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut poly = ConvexPoly2D::square(pi, 3.0);
        for &(d2, j) in &dists {
            let rmax2 = poly.max_radius2(pi);
            if d2 > 4.0 * rmax2 + 1e-8 { break; }
            let pj = points[j];
            let mid = pi.add(pj).scale(0.5);
            poly.clip_halfplane(mid, pj.sub(pi).unit(), j);
        }
        let (ar, edges, n_art, ring) = poly.area_and_edges();
        n_art_tot += n_art;
        pos.push(pi);
        area.push(ar);

        // 幾何閉合與對偶正交自檢（對所有鄰居含外殼邊）
        let mut sum_ln = Vec2::zero();
        let mut d_sum = 0.0_f64;
        for &(gj, len, nrm) in &edges {
            sum_ln = sum_ln.add(nrm.scale(len));
            let dv = points[gj].sub(pi);
            let d = dv.norm();
            let nh = dv.scale(1.0 / d);
            max_normal_err = max_normal_err.max(nrm.sub(nh).norm());
            d_sum += len / d;
            if is_int[gj] {
                int_nbr[ci].push((cidx[gj], len, d, nh));
            }
        }
        diag_lap[ci] = d_sum / ar;
        max_closure = max_closure.max(sum_ln.norm() / ar.sqrt());

        // 收集 Voronoi 頂點以重建完整 Delaunay 面片（用於離散磁通驗證）
        let all_in_cell = edges.iter().all(|&(gj, _, _)| is_int[gj]);
        for &q in &ring {
            let mut found = usize::MAX;
            for (idx, r) in v_verts.iter().enumerate() {
                if r.sub(q).norm2() < 1e-14 { found = idx; break; }
            }
            let id = if found == usize::MAX {
                v_verts.push(q);
                v_cells_raw.push(Vec::new());
                v_has_ext.push(false);
                v_verts.len() - 1
            } else { found };
            if !v_cells_raw[id].contains(&ci) { v_cells_raw[id].push(ci); }
            if !all_in_cell { v_has_ext[id] = true; }
        }
    }

    // 跨胞腔對偶邊長對稱性檢查
    let mut max_len_sym = 0.0_f64;
    for ci in 0..nd {
        for &(ck, lik, _, _) in &int_nbr[ci] {
            if let Some(&(_, lki, _, _)) = int_nbr[ck].iter().find(|&&(j, _, _, _)| j == ci) {
                max_len_sym = max_len_sym.max((lik - lki).abs());
            }
        }
    }

    // 整理完整內域 Delaunay 面片（以 Voronoi 頂點為中心逆時針排序）
    let mut clean_v = Vec::new();
    let mut clean_cells = Vec::new();
    for id in 0..v_verts.len() {
        if v_has_ext[id] || v_cells_raw[id].len() < 3 { continue; }
        let q = v_verts[id];
        let mut ord: Vec<(f64, usize)> = v_cells_raw[id]
            .iter()
            .map(|&ci| {
                let d = pos[ci].sub(q);
                (d.y.atan2(d.x), ci)
            })
            .collect();
        ord.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        clean_v.push(q);
        clean_cells.push(ord.into_iter().map(|(_, ci)| ci).collect());
    }

    let avg_area = area.iter().sum::<f64>() / (nd as f64);
    assert_eq!(n_art_tot, 0, "{} artificial cut edges appeared (increase r_box)", n_art_tot);
    assert!(max_closure < 1e-13, "2D Voronoi closure above tolerance: {:.3e}", max_closure);
    assert!(max_len_sym < 1e-13, "inter-cell dual edge lengths are not symmetric: {:.3e}", max_len_sym);
    assert!(max_normal_err < 1e-13, "dual edge is not orthogonal to the primal edge: {:.3e}", max_normal_err);

    DecPatch2D {
        n_int: nd,
        pos,
        area,
        diag_lap,
        int_nbr,
        v_verts: clean_v,
        v_cells: clean_cells,
        a_eff: avg_area.sqrt(),
        n_art: n_art_tot,
        max_closure,
        max_len_sym,
        max_normal_err,
    }
}

// =============================================================================
// 第 4 節：協變 2D Voronoi-DEC APS Wilson-Dirac 算子與精確磁通自檢
// =============================================================================

#[inline]
fn add_cpx(h: &mut [f64], dim: usize, r0: usize, r1: usize, c0: usize, c1: usize, re: f64, im: f64) {
    h[r0 * dim + c0] += re;
    h[r0 * dim + c1] += -im;
    h[r1 * dim + c0] += im;
    h[r1 * dim + c1] += re;
}

/// 緊支撐磁通圓盤向量勢（以 center 為中心、半徑 r_b < r_wall，總磁通 Φ = 2πQ）
#[inline]
fn gauge_a(rel: Vec2, r_b: f64, q: i64) -> Vec2 {
    let r2 = rel.norm2();
    let rb2 = r_b * r_b;
    let coef = if r2 <= rb2 { (q as f64) / rb2 } else { (q as f64) / r2.max(1e-18) };
    Vec2::new(-coef * rel.y, coef * rel.x)
}

#[inline]
fn link_phase(pi: Vec2, pk: Vec2, center: Vec2, r_b: f64, q: i64) -> f64 {
    let mid = pi.add(pk).scale(0.5).sub(center);
    let a = gauge_a(mid, r_b, q);
    a.dot(pk.sub(pi))
}

/// 在非結構化 2D Voronoi-Delaunay 貼片上累計圓盤 r < r_wall 內所有 Delaunay 面片的離散磁通
fn measure_disk_flux_dec(p: &DecPatch2D, center: Vec2, r_wall: f64, r_b: f64, q: i64) -> f64 {
    let mut sum_phi = 0.0_f64;
    for (idx, &vpos) in p.v_verts.iter().enumerate() {
        if vpos.sub(center).norm() >= r_wall { continue; }
        let cyc = &p.v_cells[idx];
        let m = cyc.len();
        let mut fp = 0.0;
        for a in 0..m {
            let i = cyc[a];
            let k = cyc[(a + 1) % m];
            fp += link_phase(p.pos[i], p.pos[k], center, r_b, q);
        }
        while fp > PI { fp -= 2.0 * PI; }
        while fp < -PI { fp += 2.0 * PI; }
        sum_phi += fp;
    }
    sum_phi / (2.0 * PI)
}

/// 建構嚴格厄米 2D 非週期 Voronoi-DEC APS Wilson-Dirac 實嵌入矩陣 H = σ_3 D_W[U]
/// 可選傳入局域 U(1) 規範相角 chi（φ_{ik} -> φ_{ik} + χ_k - χ_i）驗證精確規範不變性
fn build_aps_dec_2d(
    p: &DecPatch2D,
    center: Vec2,
    r_wall: f64,
    r_b: f64,
    m_in: f64,
    m_out: f64,
    rw: f64,
    q: i64,
    gauge_chi: Option<&[f64]>,
) -> (Vec<f64>, usize, f64) {
    let n = p.n_int;
    let dim = 4 * n;
    let mut h = vec![0.0_f64; dim * dim];
    let id = |i: usize, c: usize| i * 4 + c;

    for i in 0..n {
        let pi = p.pos[i];
        let rr = pi.sub(center).norm();
        let m = if rr < r_wall { m_in } else { m_out };

        // 對角項：σ_3 ⊗ (M(r_i) + (r_W/2) L̃_{ii})
        let up_d = m + 0.5 * rw * p.diag_lap[i];
        let (i0u, i1u, i0d, i1d) = (id(i, 0), id(i, 1), id(i, 2), id(i, 3));
        add_cpx(&mut h, dim, i0u, i1u, i0u, i1u,  up_d, 0.0);
        add_cpx(&mut h, dim, i0d, i1d, i0d, i1d, -up_d, 0.0);

        for &(k, lik, d, nrm) in &p.int_nbr[i] {
            let mut phi = link_phase(pi, p.pos[k], center, r_b, q);
            if let Some(chi) = gauge_chi {
                phi += chi[k] - chi[i];
            }
            // U_{ik} = exp(-i φ_{ik})
            let (c, s) = (phi.cos(), -phi.sin());
            let inv_sqrt_aa = 1.0 / (p.area[i] * p.area[k]).sqrt();
            let (j0u, j1u, j0d, j1d) = (id(k, 0), id(k, 1), id(k, 2), id(k, 3));

            // 1) 協變半密度 Wilson 拉普拉斯：σ_3 ⊗ (r_W/2) L̃_{ik}[U]
            let lap = -0.5 * rw * (lik / d) * inv_sqrt_aa;
            add_cpx(&mut h, dim, i0u, i1u, j0u, j1u,  lap * c,  lap * s);
            add_cpx(&mut h, dim, i0d, i1d, j0d, j1d, -lap * c, -lap * s);

            // 2) 協變半密度動能：H_↑↓ = +G_x - i G_y；H_↓↑ = -G_x - i G_y = (H_↑↓)†
            let g_base = 0.5 * lik * inv_sqrt_aa;
            let gxr = g_base * nrm.x * c;
            let gxi = g_base * nrm.x * s;
            let gyr = g_base * nrm.y * c;
            let gyi = g_base * nrm.y * s;
            add_cpx(&mut h, dim, i0u, i1u, j0d, j1d,  gxr + gyi,  gxi - gyr);
            add_cpx(&mut h, dim, i0d, i1d, j0u, j1u, -gxr + gyi, -gxi - gyr);
        }
    }

    let mut max_sym = 0.0_f64;
    for r in 0..dim {
        for c in (r + 1)..dim {
            max_sym = max_sym.max((h[r * dim + c] - h[c * dim + r]).abs());
        }
    }
    assert!(max_sym < 1e-13, "unstructured H real embedding is not symmetric! max|H - H^T| = {:.3e}", max_sym);
    (h, dim, max_sym)
}

fn eta_complex_with_spec(h: &[f64], dim: usize) -> (i64, f64, Vec<f64>) {
    let ev = symmetric_eigenvalues(h, dim);
    let n_pos = ev.iter().filter(|&&v| v > 1e-12).count() as i64;
    let n_neg = ev.iter().filter(|&&v| v < -1e-12).count() as i64;
    let min_abs = ev.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
    let eta_real = n_pos - n_neg;
    assert_eq!(eta_real % 2, 0, "eta_R of a real embedding must be even, got {}", eta_real);
    (eta_real / 2, min_abs, ev)
}

fn run_aps_table(
    label: &str,
    patch: &DecPatch2D,
    center: Vec2,
    r_wall: f64,
    r_b: f64,
    m0: f64,
    rw: f64,
) -> bool {
    println!("\n[{}] center = ({:.2}, {:.2}) | interior sites = {} | a_eff = {:.5} | R_wall = {:.1} | R_B = {:.1}",
        label, center.x, center.y, patch.n_int, patch.a_eff, r_wall, r_b);
    println!("  -------------------------------------------------------------------------");
    println!("   Q | Φ_lat/2π | max|H-Hᵀ| | η_C(DW) | η_C(free) | min|E|_DW | Ind_APS");
    println!("  -------------------------------------------------------------------------");
    let mut ok = true;
    for q in 0..=4i64 {
        let flux = measure_disk_flux_dec(patch, center, r_wall, r_b, q);
        let (hdw, dim, sym1) = build_aps_dec_2d(patch, center, r_wall, r_b, -m0, m0, rw, q, None);
        let (hfr, _,   sym2) = build_aps_dec_2d(patch, center, r_wall, r_b,  m0, m0, rw, q, None);
        let (e_dw, min_e, _) = eta_complex_with_spec(&hdw, dim);
        let (e_fr, _, _)     = eta_complex_with_spec(&hfr, dim);
        let ind = -0.5 * ((e_dw - e_fr) as f64);
        if (ind - q as f64).abs() > 1e-12 { ok = false; }
        println!("  {:>2} | {:>8.4} | {:>9.1e} | {:>7} | {:>9} | {:>9.4} | {:>+7.1}",
            q, flux, sym1.max(sym2), e_dw, e_fr, min_e, ind);
    }
    println!("  -------------------------------------------------------------------------");
    ok
}

fn main() {
    let t0 = Instant::now();
    println!("=============================================================================");
    println!("E8 Planck lattice: Phase 9B module 3 (v2) - true 2D E8 (A4->H2) quasicrystal patch APS eta index");
    println!("=============================================================================");

    let (r_box, r_int, w_perp) = (10.5_f64, 7.2_f64, 1.05_f64);
    let (r_wall, r_b, m0, rw) = (4.5_f64, 3.2_f64, 1.0_f64, 1.0_f64);

    let z2_pts = generate_z2_points(r_box);
    let e8_pts = generate_a4_e8_2d_points(r_box, w_perp);
    let z2_patch = build_dec_patch_2d(&z2_pts, r_int);
    let e8_patch = build_dec_patch_2d(&e8_pts, r_int);

    println!("\n[base geometry self-check] r_box = {:.1}, r_int = {:.1}, w_perp = {:.2} (exact 2D Voronoi-DEC)",
        r_box, r_int, w_perp);
    println!("  Z^2 control | total {:>3} | interior {:>3} | a_eff {:.5} | artif. {} | closure {:.1e} | edge-sym {:.1e} | orthog {:.1e}",
        z2_pts.len(), z2_patch.n_int, z2_patch.a_eff, z2_patch.n_art,
        z2_patch.max_closure, z2_patch.max_len_sym, z2_patch.max_normal_err);
    println!("  E8 (A4->H2)| total {:>3} | interior {:>3} | a_eff {:.5} | artif. {} | closure {:.1e} | edge-sym {:.1e} | orthog {:.1e}",
        e8_pts.len(), e8_patch.n_int, e8_patch.a_eff, e8_patch.n_art,
        e8_patch.max_closure, e8_patch.max_len_sym, e8_patch.max_normal_err);

    // 1) Z^2 非結構化 DEC 零偏誤校準
    let ok_z2 = run_aps_table("control: 2D Z^2 (through the same Voronoi-DEC)", &z2_patch, Vec2::zero(), r_wall, r_b, m0, rw);

    // 2) 真實 2D A4 ⊂ E8 準晶貼片（原點中心）
    let ok_e8_orig = run_aps_table("main case A: 2D E8 (A4->H2) quasicrystal patch (origin-centered)", &e8_patch, Vec2::zero(), r_wall, r_b, m0, rw);

    // 3) 真實 2D A4 ⊂ E8 準晶貼片（哥白尼非原點中心，打破 10 重對稱防巧合）
    let cop_ctr = Vec2::new(0.37, 0.53);
    let ok_e8_cop = run_aps_table("main case B: 2D E8 (A4->H2) quasicrystal patch (Copernican off-origin)", &e8_patch, cop_ctr, r_wall, r_b, m0, rw);

    // 4) E8 準晶貼片（哥白尼非原點）Q = 3 譜流交叉驗證
    println!("\n[spectral-flow cross-check] E8 quasicrystal (Copernican center), fixed Q = 3, M_out = +1.0, scanning m_in: +1.0 -> -1.0");
    println!("  ----------------------------------------------------");
    println!("    m_in | eta_C(m_in) | net zero-crossing count (Ind)");
    println!("  ----------------------------------------------------");
    let mut prev_ind = 0.0_f64;
    let mut sf_final = 0.0_f64;
    for step in 0..=10 {
        let m_in = m0 - 2.0 * m0 * (step as f64) / 10.0;
        let (h, dim, _) = build_aps_dec_2d(&e8_patch, cop_ctr, r_wall, r_b, m_in, m0, rw, 3, None);
        let (ec, _, _) = eta_complex_with_spec(&h, dim);
        let ind = -0.5 * (ec as f64);
        println!("  {:>+6.2} | {:>9} | {:>+6.1}{}",
            m_in, ec, ind, if (ind - prev_ind).abs() > 0.1 { "  <-- zero-mode crossing!" } else { "" });
        prev_ind = ind;
        sf_final = ind;
    }
    println!("  ----------------------------------------------------");
    let ok_sf = (sf_final - 3.0).abs() < 1e-12;

    // 5) 隨機局域 U(1) 規範變換嚴格不變性自檢（Q = 3，哥白尼中心）
    let mut seed: u64 = 0xE8A4_9B30_CAFE_1234;
    let chi: Vec<f64> = (0..e8_patch.n_int).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
        (2.0 * u - 1.0) * PI
    }).collect();
    let (h_raw, dim, _) = build_aps_dec_2d(&e8_patch, cop_ctr, r_wall, r_b, -m0, m0, rw, 3, None);
    let (h_gau, _, _)   = build_aps_dec_2d(&e8_patch, cop_ctr, r_wall, r_b, -m0, m0, rw, 3, Some(&chi));
    let (ec_raw, _, ev_raw) = eta_complex_with_spec(&h_raw, dim);
    let (ec_gau, _, ev_gau) = eta_complex_with_spec(&h_gau, dim);
    let max_spec_diff = ev_raw.iter().zip(ev_gau.iter())
        .map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    let ok_gauge = ec_raw == ec_gau && max_spec_diff < 1e-12;
    println!("\n[local U(1) gauge-invariance self-check] E8 quasicrystal (Q = 3, random site phases chi_i in [-pi, pi])");
    println!("  eta_C(original) = {} | eta_C(transformed) = {} | max spectral dev. max|dE| = {:.3e} (threshold < 1e-12) => {}",
        ec_raw, ec_gau, max_spec_diff, if ok_gauge { "PASS" } else { "FAIL" });

    let all_pass = ok_z2 && ok_e8_orig && ok_e8_cop && ok_sf && ok_gauge;
    println!("\n=============================================================================");
    println!("[Phase 9B module 3 (v2) final verdict] total time {:.2} s", t0.elapsed().as_secs_f64());
    println!("  1) Z^2 unstructured DEC control (Q = 0..4)   : {}", if ok_z2 { "PASS" } else { "CHECK" });
    println!("  2) E8 (A4->H2) quasicrystal, origin (Q = 0..4): {}", if ok_e8_orig { "PASS" } else { "CHECK" });
    println!("  3) E8 (A4->H2) Copernican off-origin (Q = 0..4): {}", if ok_e8_cop { "PASS" } else { "CHECK" });
    println!("  4) E8 quasicrystal Q = 3 spectral-flow check: {}", if ok_sf { "PASS" } else { "CHECK" });
    println!("  5) random local U(1) gauge, full spectrum    : {}", if ok_gauge { "PASS" } else { "CHECK" });
    println!("  => overall verdict: {}", if all_pass {
        "PASS - exact Ind_APS(Q) == Q holds on a genuinely aperiodic E8 quasicrystal with boundary domain walls!"
    } else {
        "CHECK - see the failing sub-items above."
    });
    println!("  Note (honest boundary): this strictly establishes the discrete topological index definition on aperiodic E8 patches and the Q=3 construction;");
    println!("                  Q=3 is nonetheless a phenomenological topology-sector input, not a prediction: the SM itself treats the generation number as input, and Q=3 merely yields the minimal CKM CP violation, (Q-1)(Q-2)/2 = 1, rather than following from E8 dynamics.");
    println!("=============================================================================");
}