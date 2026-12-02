use std::collections::{HashMap, VecDeque};
const PI: f64 = std::f64::consts::PI;
const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;
const INV_SQRT2: f64 = 0.7071067811865475244;
const SQRT2: f64 = 1.4142135623730950488;

#[derive(Clone, Copy)]
struct Vec3 { x: f64, y: f64, z: f64 }

impl Vec3 {
    fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    fn zero() -> Self { Self { x: 0.0, y: 0.0, z: 0.0 } }
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    fn scale(self, s: f64) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    fn dot(self, o: Self) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    fn norm2(self) -> f64 { self.dot(self) }
    fn norm(self) -> f64 { self.norm2().sqrt() }
    fn unit(self) -> Self { let n = self.norm(); if n > 0.0 { self.scale(1.0 / n) } else { Self::zero() } }
    #[inline]
    fn comp(self, j: usize) -> f64 { if j == 0 { self.x } else if j == 1 { self.y } else { self.z } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZPhiHalf { a: i64, b: i64 }
impl ZPhiHalf {
    fn new(a: i64, b: i64) -> Self { Self { a, b } }
    fn to_par(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI) }
    fn to_perp(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI_BAR) }
}

/// D6 ⊂ E8 的 6 座標（半整數 Z[φ]）→ (平行 3D, 垂直 3D) 精確投影
fn d6_to_par_perp(n: [i32; 6]) -> (Vec3, Vec3) {
    let x = ZPhiHalf::new((n[0] - n[1]) as i64, (n[4] + n[5]) as i64);
    let y = ZPhiHalf::new((n[2] - n[3]) as i64, (n[0] + n[1]) as i64);
    let z = ZPhiHalf::new((n[4] - n[5]) as i64, (n[2] + n[3]) as i64);
    (
        Vec3::new(x.to_par(), y.to_par(), z.to_par()),
        Vec3::new(x.to_perp(), y.to_perp(), z.to_perp()),
    )
}

fn build_d6_bfs_steps() -> Vec<[i32; 6]> {
    let mut steps: Vec<[i32; 6]> = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            for &si in &[-1, 1] {
                for &sj in &[-1, 1] {
                    let mut v = [0i32; 6];
                    v[i] = si;
                    v[j] = sj;
                    steps.push(v);
                }
            }
        }
    }
    let n0 = steps.len();
    let mut short: Vec<[i32; 6]> = Vec::new();
    for a in 0..n0 {
        for b in (a + 1)..n0 {
            let mut s = [0i32; 6];
            let mut l1 = 0;
            for k in 0..6 {
                s[k] = steps[a][k] + steps[b][k];
                l1 += s[k].abs();
            }
            if l1 > 0 && l1 <= 4 {
                let (par, perp) = d6_to_par_perp(s);
                if perp.norm2() < 0.25 && par.norm2() < 12.0 {
                    short.push(s);
                }
            }
        }
    }
    steps.extend(short);
    steps.sort();
    steps.dedup();
    steps
}

// ===== 第 2 節：精確 Voronoi 凸多面體 =====
#[derive(Clone)]
struct PolyFace {
    verts: Vec<Vec3>,
    normal: Vec3,
    neighbor: Option<usize>,
}

struct ConvexPoly {
    faces: Vec<PolyFace>,
}

impl ConvexPoly {
    fn cube(center: Vec3, half: f64) -> Self {
        let p = [
            center.add(Vec3::new(-half, -half, -half)),
            center.add(Vec3::new(half, -half, -half)),
            center.add(Vec3::new(half, half, -half)),
            center.add(Vec3::new(-half, half, -half)),
            center.add(Vec3::new(-half, -half, half)),
            center.add(Vec3::new(half, -half, half)),
            center.add(Vec3::new(half, half, half)),
            center.add(Vec3::new(-half, half, half)),
        ];
        let faces = vec![
            PolyFace { verts: vec![p[0], p[3], p[2], p[1]], normal: Vec3::new(0.0, 0.0, -1.0), neighbor: None },
            PolyFace { verts: vec![p[4], p[5], p[6], p[7]], normal: Vec3::new(0.0, 0.0, 1.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[1], p[5], p[4]], normal: Vec3::new(0.0, -1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[3], p[7], p[6], p[2]], normal: Vec3::new(0.0, 1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[4], p[7], p[3]], normal: Vec3::new(-1.0, 0.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[1], p[2], p[6], p[5]], normal: Vec3::new(1.0, 0.0, 0.0), neighbor: None },
        ];
        Self { faces }
    }

    fn max_radius2(&self, center: Vec3) -> f64 {
        let mut r2 = 0.0_f64;
        for f in &self.faces {
            for &v in &f.verts {
                let d2 = v.sub(center).norm2();
                if d2 > r2 { r2 = d2; }
            }
        }
        r2
    }

    fn clip_halfspace(&mut self, plane_pt: Vec3, normal: Vec3, neighbor_id: usize) {
        const EPS: f64 = 1e-11;
        let mut new_faces: Vec<PolyFace> = Vec::with_capacity(self.faces.len() + 1);
        let mut cap_pts: Vec<Vec3> = Vec::new();
        let mut any_outside = false;

        for face in &self.faces {
            let m = face.verts.len();
            if m < 3 { continue; }
            let mut dists = Vec::with_capacity(m);
            let mut has_in = false;
            let mut has_out = false;
            for &v in &face.verts {
                let d = v.sub(plane_pt).dot(normal);
                dists.push(d);
                if d > EPS { has_out = true; } else { has_in = true; }
            }
            if !has_out {
                for (idx, &d) in dists.iter().enumerate() {
                    if d.abs() <= EPS { cap_pts.push(face.verts[idx]); }
                }
                new_faces.push(face.clone());
                continue;
            }
            any_outside = true;
            if !has_in { continue; }
            let mut clipped: Vec<Vec3> = Vec::with_capacity(m + 1);
            for k in 0..m {
                let kn = (k + 1) % m;
                let va = face.verts[k];
                let vb = face.verts[kn];
                let da = dists[k];
                let db = dists[kn];
                let in_a = da <= EPS;
                let in_b = db <= EPS;
                if in_a {
                    if clipped.last().map_or(true, |p| p.sub(va).norm2() > 1e-20) { clipped.push(va); }
                    if da.abs() <= EPS { cap_pts.push(va); }
                }
                if in_a != in_b {
                    let t = da / (da - db);
                    let vh = va.add(vb.sub(va).scale(t));
                    if clipped.last().map_or(true, |p| p.sub(vh).norm2() > 1e-20) { clipped.push(vh); }
                    cap_pts.push(vh);
                }
            }
            if clipped.len() >= 2 && clipped[0].sub(*clipped.last().unwrap()).norm2() <= 1e-20 { clipped.pop(); }
            if clipped.len() >= 3 {
                new_faces.push(PolyFace { verts: clipped, normal: face.normal, neighbor: face.neighbor });
            }
        }

        if !any_outside { return; }

        let mut uniq: Vec<Vec3> = Vec::new();
        for p in cap_pts {
            if !uniq.iter().any(|q| q.sub(p).norm2() < 1e-18) { uniq.push(p); }
        }
        if uniq.len() >= 3 {
            let mut c = Vec3::zero();
            for &p in &uniq { c = c.add(p); }
            c = c.scale(1.0 / uniq.len() as f64);
            let ref_v = if normal.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
            let u = normal.cross(ref_v).unit();
            let v = normal.cross(u).unit();
            uniq.sort_by(|a, b| {
                let da = a.sub(c);
                let db = b.sub(c);
                da.dot(v).atan2(da.dot(u)).partial_cmp(&db.dot(v).atan2(db.dot(u))).unwrap()
            });
            new_faces.push(PolyFace { verts: uniq, normal, neighbor: Some(neighbor_id) });
        }
        self.faces = new_faces;
    }

    /// 回傳 (體積, 真實鄰居面 (鄰居, 面積, 由本點指向鄰居的單位法向), 人工裁切面數, 各面頂點環)
    fn volume_faces_rings(&self, center: Vec3) -> (f64, Vec<(usize, f64, Vec3)>, usize, Vec<(usize, Vec<Vec3>)>) {
        let mut rings: Vec<(usize, Vec<Vec3>)> = Vec::new();
        let (v, l, a) = self.volume_and_faces(center);
        for f in &self.faces {
            if f.verts.len() >= 3 {
                if let Some(nb) = f.neighbor { rings.push((nb, f.verts.clone())); }
            }
        }
        (v, l, a, rings)
    }

    fn volume_and_faces(&self, center: Vec3) -> (f64, Vec<(usize, f64, Vec3)>, usize) {
        let mut vol = 0.0;
        let mut list = Vec::with_capacity(self.faces.len());
        let mut n_art = 0usize;
        for f in &self.faces {
            if f.verts.len() < 3 { continue; }
            let v0 = f.verts[0];
            let mut area_vec = Vec3::zero();
            for k in 1..(f.verts.len() - 1) {
                area_vec = area_vec.add(f.verts[k].sub(v0).cross(f.verts[k + 1].sub(v0)));
            }
            let area = 0.5 * area_vec.dot(f.normal);
            if area > 1e-13 {
                let h = v0.sub(center).dot(f.normal);
                vol += area * h / 3.0;
                match f.neighbor {
                    Some(nb) => list.push((nb, area, f.normal)),
                    None => n_art += 1,
                }
            }
        }
        (vol, list, n_art)
    }
}

// =============================================================================
// 第 4 節：DEC 貼片、反對稱梯度 G_j、naive Dirac 算子與對稱特徵分解
// =============================================================================
// ===== 第 3 節：DEC 貼片與拉普拉斯 =====
struct DecPatch {
    n_total: usize,
    n_int: usize,
    n_deep: usize,
    pos: Vec<Vec3>,                      // 內域座標（壓縮索引）
    vol: Vec<f64>,                       // 內域 Voronoi 胞腔體積 V_i
    nbr: Vec<Vec<(usize, f64, Vec3)>>,   // (壓縮鄰居, 對偶面面積 A_ik, 由 i 指向 k 的單位法向 n_ik)
    n_art: usize,                        // 內域點上出現的人工裁切面總數（必須為 0）
    max_closure_deep: f64,               // 全鄰居皆在索引集內之站點：||Σ A_ik n_ik|| / V^{2/3}（幾何精確性）
    max_closure_all: f64,                // 含 Dirichlet 邊界站點（不為零，屬正常，資訊用）
    max_area_sym: f64,                   // max |A_ik - A_ki|（兩個獨立裁切的胞腔必須量到同一面積）
    is_deep: Vec<bool>,                  // 該站點的全部 Voronoi 鄰居都在索引集內
    rings: Vec<Vec<(usize, Vec<Vec3>)>>, // 每個站點各面：(鄰居, 頂點環)，供 Delaunay 三角形建構
    all_pts: Vec<Vec3>,                  // 完整點雲（空球完整性判定要用 r_box 內全部點）
    is_int_all: Vec<bool>,               // 完整點雲中各點是否在內域
    compact_of: Vec<usize>,              // 完整索引 -> 壓縮索引（非內域為 usize::MAX）
}

/// 精確 3D Voronoi-Delaunay DEC 貼片（索引集 = 內域點，自由面集合 = 兩端皆在索引集內的對偶面）
fn build_dec_patch(points: &[Vec3], r_int: f64, a_scale: f64) -> DecPatch {
    // a_scale = 格距（原始單位）。所有幾何常數必須隨它協變，否則低密度端會出現人工裁切面。
    let half = 2.6 * a_scale;
    let cut2 = (5.2 * a_scale).powi(2);
    let n = points.len();
    let is_int: Vec<bool> = points.iter().map(|p| p.norm() <= r_int).collect();
    let mut vol_all = vec![0.0f64; n];
    let mut faces_all: Vec<Vec<(usize, f64, Vec3)>> = vec![Vec::new(); n];
    let mut art_all = vec![0usize; n];
    let mut rings_all: Vec<Vec<(usize, Vec<Vec3>)>> = vec![Vec::new(); n];

    for i in 0..n {
        if !is_int[i] { continue; }
        let pi = points[i];
        let mut dist: Vec<(f64, usize)> = Vec::new();
        for j in 0..n {
            if j == i { continue; }
            let d2 = points[j].sub(pi).norm2();
            if d2 < cut2 { dist.push((d2, j)); }
        }
        dist.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut poly = ConvexPoly::cube(pi, half);
        for &(d2, j) in &dist {
            let rmax2 = poly.max_radius2(pi);
            if d2 > 4.0 * rmax2 + 1e-8 { break; }
            let pj = points[j];
            let mid = pi.add(pj).scale(0.5);
            poly.clip_halfspace(mid, pj.sub(pi).unit(), j);
        }
        let (vol, faces, n_art, rgs) = poly.volume_faces_rings(pi);
        vol_all[i] = vol;
        faces_all[i] = faces;
        art_all[i] = n_art;
        rings_all[i] = rgs;
    }

    let n_int = (0..n).filter(|&i| is_int[i]).count();
    let n_art = (0..n).filter(|&i| is_int[i]).map(|i| art_all[i]).sum::<usize>();

    let mut cidx = vec![usize::MAX; n];
    let mut members: Vec<usize> = Vec::with_capacity(n_int);
    for i in 0..n {
        if is_int[i] {
            cidx[i] = members.len();
            members.push(i);
        }
    }
    let nd = members.len();

    let mut pos = Vec::with_capacity(nd);
    let mut vol = Vec::with_capacity(nd);
    let mut nbr: Vec<Vec<(usize, f64, Vec3)>> = vec![Vec::new(); nd];
    let mut rings: Vec<Vec<(usize, Vec<Vec3>)>> = vec![Vec::new(); nd];
    let mut n_deep = 0usize;
    let mut is_deep = vec![false; nd];
    for (ci, &gi) in members.iter().enumerate() {
        pos.push(points[gi]);
        vol.push(vol_all[gi]);
        let mut all_in = true;
        for &(j, area, nrm) in &faces_all[gi] {
            if !is_int[j] { all_in = false; continue; }
            nbr[ci].push((cidx[j], area, nrm));
        }
        // 只保留對到索引集內鄰居的面（邊界外面不進三角形複形），並轉成壓縮索引
        rings[ci] = rings_all[gi]
            .iter()
            .filter(|(j, _)| is_int[*j])
            .map(|(j, r)| (cidx[*j], r.clone()))
            .collect();
        if all_in { n_deep += 1; is_deep[ci] = true; }
    }

    let mut max_closure_deep = 0.0_f64;
    let mut max_closure_all = 0.0_f64;
    for ci in 0..nd {
        let mut s = Vec3::zero();
        for &(_, a, nrm) in &nbr[ci] { s = s.add(nrm.scale(a)); }
        let e = s.norm() / vol[ci].powf(2.0 / 3.0);
        max_closure_all = max_closure_all.max(e);
        // 只有「所有 Voronoi 鄰居都在索引集內」的站點才要求精確閉合
        let mut full = true;
        for &(j, _, _) in &faces_all[members[ci]] { if !is_int[j] { full = false; } }
        if full { max_closure_deep = max_closure_deep.max(e); }
    }

    let mut max_area_sym = 0.0_f64;
    for ci in 0..nd {
        for &(cj, aij, _) in &nbr[ci] {
            let mut aji = -1.0_f64;
            for &(k, a, _) in &nbr[cj] { if k == ci { aji = a; } }
            if aji >= 0.0 { max_area_sym = max_area_sym.max((aij - aji).abs()); }
        }
    }

    DecPatch {
        n_total: n, n_int, n_deep, pos, vol, nbr, n_art,
        max_closure_deep, max_closure_all, max_area_sym, is_deep, rings, all_pts: points.to_vec(), is_int_all: (0..n).map(|i| is_int[i]).collect(),
        compact_of: cidx.clone(),
    }
}

/// 三個方向之精確離散梯度 G_j[i][k] = A_ik n_ik,j / (2 sqrt(V_i V_k))（實反對稱）
/// 半密度歸一化 ψ -> V^{1/2}ψ 後，公理書要求的 (∇_j)^† = -∇_j 於歐氏內積下**精確**成立。
fn dec_grad(p: &DecPatch) -> (Vec<Vec<Vec<(usize, f64)>>>, f64) {
    let n = p.pos.len();
    let mut g: Vec<Vec<Vec<(usize, f64)>>> = vec![vec![Vec::new(); n]; 3];
    for i in 0..n {
        for &(k, area, nrm) in &p.nbr[i] {
            let c = area / (2.0 * (p.vol[i] * p.vol[k]).sqrt());
            for j in 0..3 {
                let v = c * nrm.comp(j);
                if v != 0.0 { g[j][i].push((k, v)); }
            }
        }
    }
    let mut max_asym = 0.0_f64;
    for j in 0..3 {
        for i in 0..n {
            for &(k, v) in &g[j][i] {
                let mut w = 0.0;
                for &(k2, v2) in &g[j][k] { if k2 == i { w = v2; } }
                max_asym = max_asym.max((v + w).abs());
            }
        }
    }
    (g, max_asym)
}

/// Z^3 週期邊界（n^3，格距 1）的 DEC 權重為解析值：V_i = 1、A_ik = 1、n_ik = ±e_j

/// 把 DEC-Dirac 化為實對稱矩陣：
///   H = i Σ_j α_j ⊗ G_j（Hermitian），在手性基底 H = [[0, X],[X,0]]，X = iQ（2N×2N Hermitian），
///   Q = Σ_j σ_j ⊗ G_j = Q_R + iQ_I（Q_R 實反對稱、Q_I 實對稱）。
///   X 的實嵌入 E = [[ReX, -ImX],[ImX, ReX]]（4N×4N 實對稱）之特徵值 = X 之特徵值各兩次，
///   而 H 之特徵值 = ±(X 之特徵值) ⇒ |E_H| 之多重集 = |eig(E)|，計數完全一致。

/// Householder TRED2 + Implicit QL TQL2（搬自 Phase 7.1，逐行同源）
/// 輸入 row-major 對稱矩陣；回傳 (遞增特徵值, 行主序特徵向量矩陣，第 k 欄 = 第 k 個特徵向量)
// ===== 第 4 節：對稱特徵分解 =====
fn symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 { return (vec![], vec![]); }
    if n == 1 { return (vec![a_in[0]], vec![1.0]); }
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
                    z[j * n + i] = z[i * n + j] / h;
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

    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i { g += z[i * n + k] * z[k * n + j]; }
                for k in 0..i { z[k * n + j] -= g * z[k * n + i]; }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i { z[j * n + i] = 0.0; z[i * n + j] = 0.0; }
    }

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
            if iter > 200 { break; }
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
                for k in 0..n {
                    let f_val = z[k * n + i + 1];
                    z[k * n + i + 1] = s * z[k * n + i] + c * f_val;
                    z[k * n + i] = c * z[k * n + i] - s * f_val;
                }
            }
            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].partial_cmp(&d[j]).unwrap());
    let mut d_sorted = vec![0.0; n];
    let mut z_sorted = vec![0.0; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        d_sorted[new_col] = d[old_col];
        for row in 0..n { z_sorted[row * n + new_col] = z[row * n + old_col]; }
    }
    (d_sorted, z_sorted)
}



fn gen_raw(r_raw: f64, w_perp: f64) -> Vec<(Vec3, Vec3)> {
    let w2 = w_perp * w_perp + 1e-12;
    let r2 = r_raw * r_raw;
    let steps = build_d6_bfs_steps();
    let mut visited: HashMap<[i32; 6], (Vec3, Vec3)> = HashMap::new();
    let mut queue: VecDeque<[i32; 6]> = VecDeque::new();
    let origin = [0i32; 6];
    visited.insert(origin, (Vec3::zero(), Vec3::zero()));
    queue.push_back(origin);
    while let Some(cur) = queue.pop_front() {
        for st in &steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains_key(&nxt) { continue; }
            let (par, perp) = d6_to_par_perp(nxt);
            if perp.norm2() <= w2 && par.norm2() <= r2 {
                visited.insert(nxt, (par, perp));
                queue.push_back(nxt);
            }
        }
    }
    let mut out: Vec<(Vec3, Vec3)> = visited.into_values().collect();
    out.sort_by(|a, b| a.0.norm2().partial_cmp(&b.0.norm2()).unwrap());
    out
}



fn main() {
    println!("[E_⊥ 幾何探針] 內部空間各向異性與殼層峰數（原始 8D 單位）");
    for w in [0.60_f64, 0.70, 0.80, 0.90, 1.00] {
        let raw = gen_raw(6.0, w);
        let (mut sx2, mut sy2, mut sz2) = (0.0, 0.0, 0.0);
        let (mut mx, mut cnt) = (0.0_f64, 0.0);
        for r in &raw { let p = r.1; sx2 += p.x*p.x; sy2 += p.y*p.y; sz2 += p.z*p.z; if p.norm() > mx { mx = p.norm(); } cnt += 1.0; }
        let (a, b, c) = (sx2/cnt, sy2/cnt, sz2/cnt);
        let mean = (a+b+c)/3.0;
        let aniso = 100.0*(a.max(b).max(c) - mean)/mean;
        // 殼層峰
        let mut hist = vec![0usize; 40];
        for r in &raw { let d = r.1.norm()/mx; let bi = ((d*39.0) as usize).min(39); hist[bi] += 1; }
        let mut peaks = 0usize;
        for i in 1..39 { if hist[i] >= hist[i-1] && hist[i] >= hist[i+1] && hist[i] > raw.len()/80 { peaks += 1; } }
        println!("  w_perp={:.2} | N={:>5} | max|r_perp|={:.4} | <x^2>={:.5} <y^2>={:.5} <z^2>={:.5} | aniso={:.3}% | shells={}",
            w, raw.len(), mx, a, b, c, aniso, peaks);
    }
}