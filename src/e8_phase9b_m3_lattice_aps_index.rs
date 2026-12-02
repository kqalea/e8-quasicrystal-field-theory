//! Phase 9B 模組 3 — 2D 有邊界領域壁之晶格 APS η 不變量與譜流（Fukaya–Onogi–Yamaguchi）
//! rustc -O e8_phase9b_m3_lattice_aps_index.rs -o e8_phase9b_m3
//!
//! 母架構 §III.4：`Ind(D_DW) = 3` 的離散定義。
//!
//! 算子：H_DW[U] = σ₃(σ₁G_x + σ₂G_y + (r_W/2)L̃ + M(r))
//!   H_↑↑ = +(M + (r_W/2)L̃),  H_↓↓ = −(M + (r_W/2)L̃)
//!   H_↑↓ = +G_x − iG_y,      H_↓↑ = −G_x − iG_y = (H_↑↓)†
//! 實嵌入使每個複數特徵值出現 2 次 ⇒ η_C = η_R/2。
//! Ind_APS(Q) = −½[η_C(H_DW[U]) − η_C(H_free[U])] = Q
//!
//! 四顆蟲（v1 探針）由外部審計逐行抓出並修正，本檔已內建 assert 把關：
//!   1. H_↓↑ 誤填成 −X_↑↓ ⇒ 假對稱 S H S = −H ⇒ η ≡ 0
//!   2. 複數實嵌入虛部轉置
//!   3. Peierls 磁通漏乘 a² 且座標未置中
//!   4. 實嵌入的 2× 重數因子（η_C = η_R/2）

const PI: f64 = std::f64::consts::PI;

/// 僅求實對稱矩陣全部特徵值（Householder TRED1 + Implicit QL TQL1，比帶特徵向量快 ~8×）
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

/// 標準複數實嵌入：z = re + i*im 作用在 (u, v) 上對應 [[re, -im], [im, re]]
#[inline]
fn add_cpx(h: &mut [f64], dim: usize, r0: usize, r1: usize, c0: usize, c1: usize, re: f64, im: f64) {
    h[r0 * dim + c0] += re;
    h[r0 * dim + c1] += -im;
    h[r1 * dim + c0] += im;
    h[r1 * dim + c1] += re;
}

/// 緊支撐圓盤磁通向量勢（半徑 r_b < r_wall，總磁通 Φ = 2πQ，壁上與外部 B ≡ 0）
#[inline]
fn gauge_a(mx: f64, my: f64, r_b: f64, q: i64) -> (f64, f64) {
    let r2 = mx * mx + my * my;
    let rb2 = r_b * r_b;
    let coef = if r2 <= rb2 { (q as f64) / rb2 } else { (q as f64) / r2.max(1e-18) };
    (-coef * my, coef * mx)
}

/// 中點法 Peierls 相位 φ_{ij} = A(x_mid) · (x_j - x_i)，保證 φ_{ji} == -φ_{ij}
#[inline]
fn link_phase(px: f64, py: f64, npx: f64, npy: f64, r_b: f64, q: i64) -> f64 {
    let (ax, ay) = gauge_a(0.5 * (px + npx), 0.5 * (py + npy), r_b, q);
    ax * (npx - px) + ay * (npy - py)
}

/// 自檢：累計內域圓盤 r < r_wall 內所有面片之離散磁通 Σ Φ_p / (2π)
fn measure_disk_flux(n: usize, a: f64, r_wall: f64, r_b: f64, q: i64) -> f64 {
    let ctr = 0.5 * (n as f64 - 1.0);
    let pos = |i: usize| (i as f64 - ctr) * a;
    let mut sum_phi = 0.0_f64;
    for x in 0..(n - 1) {
        for y in 0..(n - 1) {
            let cx = 0.5 * (pos(x) + pos(x + 1));
            let cy = 0.5 * (pos(y) + pos(y + 1));
            if (cx * cx + cy * cy).sqrt() < r_wall {
                let p1 = link_phase(pos(x), pos(y), pos(x + 1), pos(y), r_b, q);
                let p2 = link_phase(pos(x + 1), pos(y), pos(x + 1), pos(y + 1), r_b, q);
                let p3 = link_phase(pos(x + 1), pos(y + 1), pos(x), pos(y + 1), r_b, q);
                let p4 = link_phase(pos(x), pos(y + 1), pos(x), pos(y), r_b, q);
                let mut fp = p1 + p2 + p3 + p4;
                while fp > PI { fp -= 2.0 * PI; }
                while fp < -PI { fp += 2.0 * PI; }
                sum_phi += fp;
            }
        }
    }
    sum_phi / (2.0 * PI)
}

/// 建構嚴格厄米 2D 晶格 APS Wilson-Dirac 實嵌入矩陣 H = σ_3 D_W[U]
/// m_in：內域圓盤 r < r_wall 的質量；m_out：外殼 r >= r_wall 的質量
fn build_aps_2d(
    n: usize, a: f64, r_wall: f64, r_b: f64, m_in: f64, m_out: f64, rw: f64, q: i64,
) -> (Vec<f64>, usize, f64) {
    let dim = 4 * n * n;
    let mut h = vec![0.0_f64; dim * dim];
    let id = |x: usize, y: usize, c: usize| (x * n + y) * 4 + c;
    let ctr = 0.5 * (n as f64 - 1.0);
    let pos = |i: usize| (i as f64 - ctr) * a;

    for x in 0..n {
        for y in 0..n {
            let (px, py) = (pos(x), pos(y));
            let rr = (px * px + py * py).sqrt();
            let m = if rr < r_wall { m_in } else { m_out };

            let mut links: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(4);
            if x > 0     { links.push((x - 1, y, -1.0,  0.0)); }
            if x + 1 < n { links.push((x + 1, y,  1.0,  0.0)); }
            if y > 0     { links.push((x, y - 1,  0.0, -1.0)); }
            if y + 1 < n { links.push((x, y + 1,  0.0,  1.0)); }

            // 對角項（Open/Dirichlet 外框：完整 4 鄰居對角 4/a² 確保邊界拉普拉斯嚴格正定）
            let up_d = m + 0.5 * rw * (4.0 / (a * a));
            let (i0u, i1u, i0d, i1d) = (id(x, y, 0), id(x, y, 1), id(x, y, 2), id(x, y, 3));
            add_cpx(&mut h, dim, i0u, i1u, i0u, i1u,  up_d, 0.0);
            add_cpx(&mut h, dim, i0d, i1d, i0d, i1d, -up_d, 0.0);

            let lap = -0.5 * rw / (a * a);
            let g_fac = 0.5 / a;

            for &(nx, ny, dx, dy) in &links {
                let (npx, npy) = (pos(nx), pos(ny));
                // U_{ij} = exp(-i φ_{ij}) 對應協變導數 D_μ = ∂_μ - i A_μ
                let phi = link_phase(px, py, npx, npy, r_b, q);
                let (c, s) = (phi.cos(), -phi.sin());
                let (j0u, j1u, j0d, j1d) = (id(nx, ny, 0), id(nx, ny, 1), id(nx, ny, 2), id(nx, ny, 3));

                // 1) Wilson 拉普拉斯：σ_3 ⊗ (r_W/2) L̃[U]
                add_cpx(&mut h, dim, i0u, i1u, j0u, j1u,  lap * c,  lap * s);
                add_cpx(&mut h, dim, i0d, i1d, j0d, j1d, -lap * c, -lap * s);

                // 2) 精確厄米動能：H_↑↓ = +G_x - i G_y；H_↓↑ = -G_x - i G_y = (H_↑↓)†
                let gxr = g_fac * dx * c;
                let gxi = g_fac * dx * s;
                let gyr = g_fac * dy * c;
                let gyi = g_fac * dy * s;
                add_cpx(&mut h, dim, i0u, i1u, j0d, j1d,  gxr + gyi,  gxi - gyr);
                add_cpx(&mut h, dim, i0d, i1d, j0u, j1u, -gxr + gyi, -gxi - gyr);
            }
        }
    }

    // 嚴格對稱性自檢（杜絕非厄米誤拼）
    let mut max_sym = 0.0_f64;
    for r in 0..dim {
        for c in (r + 1)..dim {
            max_sym = max_sym.max((h[r * dim + c] - h[c * dim + r]).abs());
        }
    }
    assert!(max_sym < 1e-14, "H real embedding is not symmetric! max|H - H^T| = {:.3e}", max_sym);
    (h, dim, max_sym)
}

/// 計算複數算子 H 之精確 η 不變量（實嵌入每個特徵值出現 2 次，故 η_C = η_R / 2）
fn eta_complex(h: &[f64], dim: usize) -> (i64, f64) {
    let ev = symmetric_eigenvalues(h, dim);
    let n_pos = ev.iter().filter(|&&v| v > 1e-12).count() as i64;
    let n_neg = ev.iter().filter(|&&v| v < -1e-12).count() as i64;
    let min_abs = ev.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
    let eta_real = n_pos - n_neg;
    assert_eq!(eta_real % 2, 0, "eta_R of a real embedding must be even, got {}", eta_real);
    (eta_real / 2, min_abs)
}

fn main() {
    let t0 = std::time::Instant::now();
    let (n, a, r_wall, r_b, m0, rw) = (14usize, 1.0_f64, 4.5_f64, 3.2_f64, 1.0_f64, 1.0_f64);
    println!("=========================================================================");
    println!("[Audit 9B-m3] 2D lattice APS eta invariant and spectral-flow cross-check (corrected)");
    println!("  lattice {}x{}, a = {:.1}, R_wall = {:.1}, R_B = {:.1}, M0 = {:.1}, r_W = {:.1}",
        n, n, a, r_wall, r_b, m0, rw);
    println!("  Ind_APS(Q) = -½ [η_C(H_DW[U]) - η_C(H_free[U])]");
    println!("-------------------------------------------------------------------------");
    println!("   Q | Φ_lat/2π | max|H-Hᵀ| | η_C(DW) | η_C(free) | min|E|_DW | Ind_APS");
    println!("-------------------------------------------------------------------------");

    let mut all_match = true;
    for q in 0..=4i64 {
        let flux = measure_disk_flux(n, a, r_wall, r_b, q);
        let (hdw, dim, sym1) = build_aps_2d(n, a, r_wall, r_b, -m0, m0, rw, q);
        let (hfr, _,   sym2) = build_aps_2d(n, a, r_wall, r_b,  m0, m0, rw, q);
        let (e_dw, min_e) = eta_complex(&hdw, dim);
        let (e_fr, _)     = eta_complex(&hfr, dim);
        let ind = -0.5 * ((e_dw - e_fr) as f64);
        if (ind - q as f64).abs() > 1e-12 { all_match = false; }
        println!("  {:>2} | {:>8.4} | {:>9.1e} | {:>7} | {:>9} | {:>9.4} | {:>+7.1}",
            q, flux, sym1.max(sym2), e_dw, e_fr, min_e, ind);
    }
    println!("-------------------------------------------------------------------------");

    // 獨立交叉驗證：固定 Q = 3、外殼 +M0，掃描內域質量 m_in: +1.0 -> -1.0（精確譜流）
    println!("\n[spectral-flow cross-check] fixed Q = 3, outer shell M_out = +1.0, scanning inner mass m_in: +1.0 -> -1.0");
    println!("  ----------------------------------------------------");
    println!("    m_in | eta_C(m_in) | net zero-crossing count (Ind)");
    println!("  ----------------------------------------------------");
    let mut prev_ind = 0.0_f64;
    for step in 0..=10 {
        let m_in = m0 - 2.0 * m0 * (step as f64) / 10.0;
        let (h, dim, _) = build_aps_2d(n, a, r_wall, r_b, m_in, m0, rw, 3);
        let (ec, _) = eta_complex(&h, dim);
        let ind = -0.5 * (ec as f64);
        println!("  {:>+6.2} | {:>9} | {:>+6.1}{}",
            m_in, ec, ind, if (ind - prev_ind).abs() > 0.1 { "  <-- zero-mode crossing!" } else { "" });
        prev_ind = ind;
    }
    println!("  ----------------------------------------------------");
    println!("[verdict] Q = 0..4 hits the exact integer Ind_APS == Q: {} | total time {:.2} s",
        if all_match { "PASS" } else { "CHECK" }, t0.elapsed().as_secs_f64());
}