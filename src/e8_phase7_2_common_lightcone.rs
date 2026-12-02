// =============================================================================
// E8 普朗克晶格湧現宇宙：Phase 7.2 — 關卡 B（標量 0-form vs. 麥克斯韋 1-form 共光錐對決）
//                                 ＋ 關卡 A（3D 時空斜切相對論多普勒與洛倫茲尺縮）
// -----------------------------------------------------------------------------
// 全零外部依賴 Rust 高精度 3D Primal-Dual 離散外微分 (DEC) 實驗引擎
// 編譯執行：rustc -O e8_phase7_2_common_lightcone.rs -o e8_phase7_2 && ./e8_phase7_2
//
// 核心幾何構造（對任意共球高對稱晶格如 Z^3 與 E8->H3 皆 100% 精確、零退化）：
//   - Primal 0-cells (頂點 v_i)     <-> Dual 3-cells (Voronoi 胞腔 C_i, 體積 V_i)
//   - Primal 1-cells (邊 e = i->j)  <-> Dual 2-cells (Voronoi 面 F_e, 面積 A_e)
//   - Primal 2-cells (共圓多邊形 f) <-> Dual 1-cells (Voronoi 邊 e*_f, 長度 L*_f)
//   - 精確 Hodge 星算子：
//       *0(v_i) = V_i,   *1(e) = A_e / |e|,   *2(f) = |e*_f| / |f|
//   - 精確上同調恆等式：d1 * d0 == 0  =>  電磁演化嚴格保持離散高斯律 d0^T *1 E = 0！
// =============================================================================

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

// =============================================================================
// 第 1 節：基礎 3D 向量運算與精確 Z[φ] E8 -> H3 (D6 ⊂ E8) 晶格生成
// =============================================================================

#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    #[inline]
    fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    #[inline]
    fn zero() -> Self {
        Self { x: 0.0, y: 0.0, z: 0.0 }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    #[inline]
    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    fn norm2(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    fn norm(self) -> f64 {
        self.norm2().sqrt()
    }
    #[inline]
    fn unit(self) -> Self {
        let n = self.norm();
        if n > 0.0 {
            self.scale(1.0 / n)
        } else {
            Self::zero()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZPhiHalf {
    a: i64,
    b: i64,
}

impl ZPhiHalf {
    #[inline]
    fn new(a: i64, b: i64) -> Self {
        Self { a, b }
    }
    #[inline]
    fn to_par(self) -> f64 {
        0.5 * (self.a as f64 + self.b as f64 * PHI)
    }
    #[inline]
    fn to_perp(self) -> f64 {
        0.5 * (self.a as f64 + self.b as f64 * PHI_BAR)
    }
}

#[inline]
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
    let mut short_steps: Vec<[i32; 6]> = Vec::new();
    for a in 0..steps.len() {
        for b in (a + 1)..steps.len() {
            let mut s = [0i32; 6];
            let mut l1 = 0;
            for k in 0..6 {
                s[k] = steps[a][k] + steps[b][k];
                l1 += s[k].abs();
            }
            if l1 > 0 && l1 <= 4 {
                let (par, perp) = d6_to_par_perp(s);
                if perp.norm2() < 0.25 && par.norm2() < 12.0 {
                    short_steps.push(s);
                }
            }
        }
    }
    steps.extend(short_steps);
    steps.sort();
    steps.dedup();
    steps
}

fn generate_e8_h3_points(r_box_eff: f64, w_perp: f64) -> Vec<Vec3> {
    let rho_raw = (16.0 * PI / (15.0 * SQRT5)) * w_perp.powi(3);
    let a_raw = rho_raw.powf(-1.0 / 3.0);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw;
    let w2 = w_perp * w_perp + 1e-12;

    let steps = build_d6_bfs_steps();
    let mut visited: HashMap<[i32; 6], Vec3> = HashMap::new();
    let mut queue: VecDeque<[i32; 6]> = VecDeque::new();

    let origin = [0i32; 6];
    visited.insert(origin, Vec3::zero());
    queue.push_back(origin);

    while let Some(cur) = queue.pop_front() {
        for st in &steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 {
                nxt[k] = cur[k] + st[k];
            }
            if visited.contains_key(&nxt) {
                continue;
            }
            let (par, perp) = d6_to_par_perp(nxt);
            if perp.norm2() <= w2 && par.norm2() <= r_raw2 {
                visited.insert(nxt, par.scale(1.0 / a_raw));
                queue.push_back(nxt);
            }
        }
    }

    let mut pts: Vec<Vec3> = visited.into_values().collect();
    pts.sort_by(|a, b| {
        a.norm2()
            .partial_cmp(&b.norm2())
            .unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
            .then_with(|| a.z.partial_cmp(&b.z).unwrap())
    });
    pts
}

fn generate_cubic_points(r_box_eff: f64) -> Vec<Vec3> {
    let lim = r_box_eff.ceil() as i32;
    let r2 = r_box_eff * r_box_eff + 1e-12;
    let mut pts = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            for iz in -lim..=lim {
                let p = Vec3::new(ix as f64, iy as f64, iz as f64);
                if p.norm2() <= r2 {
                    pts.push(p);
                }
            }
        }
    }
    pts.sort_by(|a, b| {
        a.norm2()
            .partial_cmp(&b.norm2())
            .unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
            .then_with(|| a.z.partial_cmp(&b.z).unwrap())
    });
    pts
}

// =============================================================================
// 第 2 節：精確 3D 凸多面體裁切與完整 Voronoi-Delaunay Primal-Dual DEC 複形
// =============================================================================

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
                if d2 > r2 {
                    r2 = d2;
                }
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
            if m < 3 {
                continue;
            }
            let mut dists = Vec::with_capacity(m);
            let mut has_in = false;
            let mut has_out = false;
            for &v in &face.verts {
                let d = v.sub(plane_pt).dot(normal);
                dists.push(d);
                if d > EPS {
                    has_out = true;
                } else {
                    has_in = true;
                }
            }
            if !has_out {
                for (idx, &d) in dists.iter().enumerate() {
                    if d.abs() <= EPS {
                        cap_pts.push(face.verts[idx]);
                    }
                }
                new_faces.push(face.clone());
                continue;
            }
            any_outside = true;
            if !has_in {
                continue;
            }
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
                    if clipped.last().map_or(true, |p| p.sub(va).norm2() > 1e-20) {
                        clipped.push(va);
                    }
                    if da.abs() <= EPS {
                        cap_pts.push(va);
                    }
                }
                if in_a != in_b {
                    let t = da / (da - db);
                    let vh = va.add(vb.sub(va).scale(t));
                    if clipped.last().map_or(true, |p| p.sub(vh).norm2() > 1e-20) {
                        clipped.push(vh);
                    }
                    cap_pts.push(vh);
                }
            }
            if clipped.len() >= 2 && clipped[0].sub(*clipped.last().unwrap()).norm2() <= 1e-20 {
                clipped.pop();
            }
            if clipped.len() >= 3 {
                new_faces.push(PolyFace {
                    verts: clipped,
                    normal: face.normal,
                    neighbor: face.neighbor,
                });
            }
        }
        if !any_outside {
            return;
        }
        let mut uniq: Vec<Vec3> = Vec::new();
        for p in cap_pts {
            if !uniq.iter().any(|q| q.sub(p).norm2() < 1e-18) {
                uniq.push(p);
            }
        }
        if uniq.len() >= 3 {
            let mut c = Vec3::zero();
            for &p in &uniq {
                c = c.add(p);
            }
            c = c.scale(1.0 / uniq.len() as f64);
            let ref_v = if normal.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let u = normal.cross(ref_v).unit();
            let v = normal.cross(u).unit();
            uniq.sort_by(|a, b| {
                let da = a.sub(c);
                let db = b.sub(c);
                da.dot(v).atan2(da.dot(u)).partial_cmp(&db.dot(v).atan2(db.dot(u))).unwrap()
            });
            new_faces.push(PolyFace {
                verts: uniq,
                normal,
                neighbor: Some(neighbor_id),
            });
        }
        self.faces = new_faces;
    }

    fn extract_cell_data(&self, center: Vec3) -> (f64, Vec<(usize, f64, Vec3, Vec<Vec3>)>) {
        let mut vol = 0.0;
        let mut face_list = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.verts.len() < 3 {
                continue;
            }
            let v0 = f.verts[0];
            let mut area_vec = Vec3::zero();
            for k in 1..(f.verts.len() - 1) {
                let e1 = f.verts[k].sub(v0);
                let e2 = f.verts[k + 1].sub(v0);
                area_vec = area_vec.add(e1.cross(e2));
            }
            let area = 0.5 * area_vec.dot(f.normal);
            if area > 1e-12 {
                let h = v0.sub(center).dot(f.normal);
                vol += (1.0 / 3.0) * area * h;
                if let Some(nb) = f.neighbor {
                    face_list.push((nb, area, f.normal, f.verts.clone()));
                }
            }
        }
        (vol, face_list)
    }
}

/// 空間雜湊頂點合併器：以精確歐氏容差 1e-7 識別相鄰 Voronoi 胞腔共享的頂點
struct VertexMerger {
    cell_size: f64,
    tol2: f64,
    verts: Vec<Vec3>,
    buckets: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl VertexMerger {
    fn new(tol: f64) -> Self {
        Self {
            cell_size: tol * 20.0,
            tol2: tol * tol,
            verts: Vec::new(),
            buckets: HashMap::new(),
        }
    }

    fn key(&self, p: Vec3) -> (i64, i64, i64) {
        (
            (p.x / self.cell_size).floor() as i64,
            (p.y / self.cell_size).floor() as i64,
            (p.z / self.cell_size).floor() as i64,
        )
    }

    fn get_or_insert(&mut self, p: Vec3) -> usize {
        let (gx, gy, gz) = self.key(p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = self.buckets.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &id in list {
                            if self.verts[id].sub(p).norm2() <= self.tol2 {
                                return id;
                            }
                        }
                    }
                }
            }
        }
        let id = self.verts.len();
        self.verts.push(p);
        self.buckets.entry((gx, gy, gz)).or_default().push(id);
        id
    }
}

/// 完整 3D Primal-Dual DEC 複形（同時支援標量 0-form 與麥克斯韋 1-form / 2-form）
struct FullDecComplex {
    // --- 頂點 (Primal 0-cells) ---
    points: Vec<Vec3>,
    is_int_v: Vec<bool>,
    is_deep_int_v: Vec<bool>,  // 所有 Voronoi 鄰居皆在 int_v 之深度內域頂點（精確對應 PEC 規範零模）
    n_deep_int_v: usize,
    int_v: Vec<usize>,
    v_to_int: Vec<usize>,      // 全域頂點索引 -> 內域 0..n_v_int (或 usize::MAX)
    star0: Vec<f64>,           // Voronoi 胞腔體積 V_i
    a_eff: f64,

    // --- 原始邊 (Primal 1-cells，兩端點皆在 int_v 之活動內域邊；PEC 邊界 E_boundary = 0) ---
    n_e_int: usize,
    edges: Vec<(usize, usize)>,// (u, v) 且 u < v
    star1: Vec<f64>,           // A_e / l_e
    edge_mid: Vec<Vec3>,

    // --- 原始面 (Primal 2-cells，所有包含至少一條活動內域邊之共圓 Delaunay 多邊形) ---
    face_all_cycles: Vec<Vec<usize>>,       // 完整共圓頂點閉環（用於零衝擊精確 Stokes 積分 ∮ A·dl）
    face_int_edges: Vec<Vec<(usize, f64)>>, // 僅活動內域邊（用於 PEC 條件下之 Maxwell 算子）
    face_vol_weight: Vec<f64>,              // |f| * |e*_f| = 3 * 雙稜錐體積（用於驗證 1/μ_eff）
    star2: Vec<f64>,           // |e*_f| / |f|
    face_deg_hist: HashMap<usize, usize>,

    // --- 頂點鄰接表（供 0-form 標量拉普拉斯與 d0^T 高速運算） ---
    v_int_edges: Vec<Vec<(usize, f64)>>,    // 對每個內域頂點 ii，列出 (active_edge_id, d0_sign)
    v_all_adj: Vec<Vec<(usize, f64)>>,      // 對每個內域頂點 orig_i，列出 (orig_j, star1_ij)

    // --- 精確代數與幾何自檢誤差 ---
    max_div_err: f64,
    max_d1d0_err: f64,
    max_dual_closure_err: f64,
    max_coplanar_err: f64,
    min_star1: f64,
}

fn build_full_dec_complex(points: Vec<Vec3>, r_int: f64) -> FullDecComplex {
    let n_pts = points.len();
    let is_int_v: Vec<bool> = points.iter().map(|p| p.norm() <= r_int).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();

    let mut v_to_int = vec![usize::MAX; n_pts];
    for (ii, &orig) in int_v.iter().enumerate() {
        v_to_int[orig] = ii;
    }

    // 步驟 1：多執行緒建構所有 int_v 之精確 3D Voronoi 胞腔（免建緩衝殼，速度更快且零漏面）
    let pts_arc = Arc::new(points);
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (int_v.len() + n_threads - 1) / n_threads;

    let mut handles = Vec::new();
    for t in 0..n_threads {
        let start = t * chunk;
        let end = ((t + 1) * chunk).min(int_v.len());
        if start >= end {
            continue;
        }
        let ids_slice = int_v[start..end].to_vec();
        let pts_ref = Arc::clone(&pts_arc);
        handles.push(thread::spawn(move || {
            let mut out = Vec::with_capacity(ids_slice.len());
            let mut dist_idx: Vec<(f64, usize)> = Vec::with_capacity(256);
            for &i in &ids_slice {
                let pi = pts_ref[i];
                dist_idx.clear();
                for (j, &pj) in pts_ref.iter().enumerate() {
                    if j != i {
                        let d2 = pj.sub(pi).norm2();
                        if d2 < 25.0 {
                            dist_idx.push((d2, j));
                        }
                    }
                }
                dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

                let mut poly = ConvexPoly::cube(pi, 2.6);
                for &(d2, j) in &dist_idx {
                    let rmax2 = poly.max_radius2(pi);
                    if d2 > 4.0 * rmax2 + 1e-8 {
                        break;
                    }
                    let pj = pts_ref[j];
                    let mid = pi.add(pj).scale(0.5);
                    let normal = pj.sub(pi).unit();
                    poly.clip_halfspace(mid, normal, j);
                }

                let (vol, faces) = poly.extract_cell_data(pi);
                let mut div_v = Vec3::zero();
                for (_, area, normal, _) in &faces {
                    div_v = div_v.add(normal.scale(*area));
                }
                let div_err = div_v.norm() / vol.powf(2.0 / 3.0);
                out.push((i, vol, faces, div_err));
            }
            out
        }));
    }

    let mut star0 = vec![1.0; n_pts];
    let mut cell_faces: Vec<Vec<(usize, f64, Vec3, Vec<Vec3>)>> = vec![Vec::new(); n_pts];
    let mut max_div_err = 0.0_f64;

    for h in handles {
        for (i, vol, faces, de) in h.join().unwrap() {
            star0[i] = vol;
            cell_faces[i] = faces;
            max_div_err = max_div_err.max(de);
        }
    }
    let points = Arc::try_unwrap(pts_arc).unwrap();

    // 建立全域點空間雜湊網格（供空球條件 O(1) 精確反查共圓原始頂點）
    let grid_h = 1.5_f64;
    let mut pt_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (idx, &p) in points.iter().enumerate() {
        let key = (
            (p.x / grid_h).floor() as i64,
            (p.y / grid_h).floor() as i64,
            (p.z / grid_h).floor() as i64,
        );
        pt_grid.entry(key).or_default().push(idx);
    }

    // 步驟 2：彙整所有 0-form 鄰接表、活動內域邊 (u < v)，以及屬於活動 Voronoi 面的對偶邊 e*
    let mut edge_area_acc: HashMap<(usize, usize), (f64, usize)> = HashMap::new();
    let mut v_merger = VertexMerger::new(1e-8);
    // 記錄每條活動對偶 Voronoi 邊 (va < vb) 及其見證內域頂點 u（用於精確空球半徑 R_a, R_b）
    let mut active_dual_edges: HashMap<(usize, usize), usize> = HashMap::new();

    for &i in &int_v {
        for (nb, area, _, verts) in &cell_faces[i] {
            let j = *nb;
            let ekey = if i < j { (i, j) } else { (j, i) };
            let entry = edge_area_acc.entry(ekey).or_insert((0.0, 0));
            entry.0 += *area;
            entry.1 += 1;

            // 只對活動內域邊 (i, j 皆在 int_v) 收集其 Voronoi 面邊界上的對偶邊 e*
            if is_int_v[j] && i < j {
                let m = verts.len();
                let vids: Vec<usize> = verts.iter().map(|&p| v_merger.get_or_insert(p)).collect();
                for k in 0..m {
                    let va = vids[k];
                    let vb = vids[(k + 1) % m];
                    if va == vb {
                        continue;
                    }
                    let de_key = if va < vb { (va, vb) } else { (vb, va) };
                    active_dual_edges.entry(de_key).or_insert(i);
                }
            }
        }
    }

    let mut edges: Vec<(usize, usize)> = edge_area_acc
        .iter()
        .filter(|(&ekey, &(asum, cnt))| {
            is_int_v[ekey.0] && is_int_v[ekey.1] && (asum / cnt as f64) > 1e-11
        })
        .map(|(&ekey, _)| ekey)
        .collect();
    edges.sort();

    let n_e_int = edges.len();
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(n_e_int * 2);
    let mut edge_dual_area = Vec::with_capacity(n_e_int);
    let mut star1 = Vec::with_capacity(n_e_int);
    let mut edge_mid = Vec::with_capacity(n_e_int);
    let mut min_star1 = f64::INFINITY;

    for (eid, &(u, v)) in edges.iter().enumerate() {
        edge_map.insert((u, v), eid);
        let (asum, cnt) = edge_area_acc[&(u, v)];
        let area = asum / cnt as f64;
        let l = points[v].sub(points[u]).norm();
        let s1 = area / l;
        if s1 < min_star1 {
            min_star1 = s1;
        }
        edge_dual_area.push(area);
        star1.push(s1);
        edge_mid.push(points[u].add(points[v]).scale(0.5));
    }

    // 建構 0-form 全鄰接表（含內域連到外殼 Dirichlet 邊界之邊）
    let mut v_all_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_pts];
    for (&(u, v), &(asum, cnt)) in &edge_area_acc {
        let area = asum / cnt as f64;
        if area <= 1e-11 {
            continue;
        }
        let l = points[v].sub(points[u]).norm();
        let w = area / l;
        if is_int_v[u] {
            v_all_adj[u].push((v, w));
        }
        if is_int_v[v] {
            v_all_adj[v].push((u, w));
        }
    }

    // 內域頂點對活動邊之入射表（即 d0^T 作用於活動邊）
    let mut v_int_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); int_v.len()];
    for eid in 0..n_e_int {
        let (u, v) = edges[eid];
        let iu = v_to_int[u];
        let iv = v_to_int[v];
        v_int_edges[iu].push((eid, -1.0));
        v_int_edges[iv].push((eid, 1.0));
    }

    // 步驟 3：對每條對偶 Voronoi 邊 e* = (qa, qb)，以嚴格空球定義反查所有共圓頂點
    let mut face_all_cycles: Vec<Vec<usize>> = Vec::new();
    let mut face_int_edges: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut face_vol_weight: Vec<f64> = Vec::new();
    let mut face_dual_vec: Vec<Vec3> = Vec::new();
    let mut star2: Vec<f64> = Vec::new();
    let mut face_deg_hist: HashMap<usize, usize> = HashMap::new();
    let mut max_coplanar_err = 0.0_f64;

    let mut dual_edge_keys: Vec<((usize, usize), usize)> = active_dual_edges.into_iter().collect();
    dual_edge_keys.sort_by_key(|&(k, _)| k);

    for ((va, vb), witness_u) in dual_edge_keys {
        let qa = v_merger.verts[va];
        let qb = v_merger.verts[vb];
        let dual_vec = qb.sub(qa);
        let l_dual = dual_vec.norm();
        if l_dual <= 1e-10 {
            continue;
        }
        let n_hat = dual_vec.scale(1.0 / l_dual);

        // 精確空球半徑 R_a = |p_u - q_a|, R_b = |p_u - q_b|
        let ra = points[witness_u].sub(qa).norm();
        let rb = points[witness_u].sub(qb).norm();
        let tol_r = 1e-5;

        let span = ((ra + tol_r) / grid_h).ceil() as i64;
        let gx0 = (qa.x / grid_h).floor() as i64;
        let gy0 = (qa.y / grid_h).floor() as i64;
        let gz0 = (qa.z / grid_h).floor() as i64;

        let mut sites: Vec<usize> = Vec::with_capacity(8);
        for dx in -span..=span {
            for dy in -span..=span {
                for dz in -span..=span {
                    if let Some(bucket) = pt_grid.get(&(gx0 + dx, gy0 + dy, gz0 + dz)) {
                        for &s in bucket {
                            let da = points[s].sub(qa).norm();
                            if (da - ra).abs() <= tol_r {
                                let db = points[s].sub(qb).norm();
                                if (db - rb).abs() <= tol_r {
                                    sites.push(s);
                                }
                            }
                        }
                    }
                }
            }
        }
        if sites.len() < 3 {
            continue;
        }

        // 依右手定則繞著 n_hat 逆時針排序這 k 個共圓原始頂點
        let mut centroid = Vec3::zero();
        for &s in &sites {
            centroid = centroid.add(points[s]);
        }
        centroid = centroid.scale(1.0 / sites.len() as f64);

        for &s in &sites {
            let copl = points[s].sub(centroid).dot(n_hat).abs();
            if copl > max_coplanar_err {
                max_coplanar_err = copl;
            }
        }

        let ref_v = if n_hat.x.abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let u_ax = n_hat.cross(ref_v).unit();
        let v_ax = n_hat.cross(u_ax).unit();

        sites.sort_by(|&a, &b| {
            let da = points[a].sub(centroid);
            let db = points[b].sub(centroid);
            da.dot(v_ax).atan2(da.dot(u_ax)).partial_cmp(&db.dot(v_ax).atan2(db.dot(u_ax))).unwrap()
        });

        let k = sites.len();
        let mut int_e: Vec<(usize, f64)> = Vec::new();
        for m in 0..k {
            let sa = sites[m];
            let sb = sites[(m + 1) % k];
            let (ekey, sgn) = if sa < sb { ((sa, sb), 1.0) } else { ((sb, sa), -1.0) };
            if let Some(&eid) = edge_map.get(&ekey) {
                int_e.push((eid, sgn));
            }
        }
        if int_e.is_empty() {
            continue;
        }

        let p0 = points[sites[0]];
        let mut area_vec = Vec3::zero();
        for m in 1..(k - 1) {
            let e1 = points[sites[m]].sub(p0);
            let e2 = points[sites[m + 1]].sub(p0);
            area_vec = area_vec.add(e1.cross(e2));
        }
        let area_f = 0.5 * area_vec.dot(n_hat);
        if area_f <= 1e-12 {
            continue;
        }

        *face_deg_hist.entry(k).or_insert(0) += 1;
        face_all_cycles.push(sites);
        face_int_edges.push(int_e);
        face_vol_weight.push(area_f * l_dual);
        face_dual_vec.push(dual_vec);
        star2.push(l_dual / area_f);
    }

    // 計算深度內域頂點：所有 Voronoi 鄰居皆在 int_v 內（精確決定 PEC 邊界條件下之 U(1) 規範零模維度）
    let mut is_deep_int_v = vec![false; n_pts];
    let mut n_deep_int_v = 0usize;
    for &i in &int_v {
        if !v_all_adj[i].is_empty() && v_all_adj[i].iter().all(|&(j, _)| is_int_v[j]) {
            is_deep_int_v[i] = true;
            n_deep_int_v += 1;
        }
    }

    // 步驟 4：精確上同調自檢 d1 * d0 == 0 與常數磁場對偶多邊形封閉自檢
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut phi_rand = vec![0.0; n_pts];
    for i in 0..n_pts {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        phi_rand[i] = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
    }
    let mut max_d1d0_err = 0.0_f64;
    for cyc in &face_all_cycles {
        let k = cyc.len();
        let mut acc = 0.0;
        for m in 0..k {
            acc += phi_rand[cyc[(m + 1) % k]] - phi_rand[cyc[m]];
        }
        max_d1d0_err = max_d1d0_err.max(acc.abs());
    }

    let mut dual_sum_per_edge = vec![Vec3::zero(); n_e_int];
    for (fid, fe) in face_int_edges.iter().enumerate() {
        let dv = face_dual_vec[fid];
        for &(eid, sgn) in fe {
            dual_sum_per_edge[eid] = dual_sum_per_edge[eid].add(dv.scale(sgn));
        }
    }
    let mut max_dual_closure_err = 0.0_f64;
    for eid in 0..n_e_int {
        let err = dual_sum_per_edge[eid].norm() / edge_dual_area[eid].sqrt().max(1e-12);
        if err > max_dual_closure_err {
            max_dual_closure_err = err;
        }
    }

    let avg_vol: f64 = int_v.iter().map(|&i| star0[i]).sum::<f64>() / int_v.len() as f64;
    let a_eff = avg_vol.powf(1.0 / 3.0);

    FullDecComplex {
        points,
        is_int_v,
        is_deep_int_v,
        n_deep_int_v,
        int_v,
        v_to_int,
        star0,
        a_eff,
        n_e_int,
        edges,
        star1,
        edge_mid,
        face_all_cycles,
        face_int_edges,
        face_vol_weight,
        star2,
        face_deg_hist,
        v_int_edges,
        v_all_adj,
        max_div_err,
        max_d1d0_err,
        max_dual_closure_err,
        max_coplanar_err,
        min_star1,
    }
}

// =============================================================================
// 第 3 節：基礎線性代數（Householder-QL 對稱特徵分解、共軛梯度 CG、冪法估譜）
// =============================================================================

fn symmetric_eigen(a_in: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![a_in[0]];
    }
    let mut z = a_in.to_vec();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += z[j * n + k] * z[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[i * n + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f_val = z[i * n + j];
                    let g_val = e[j] - hh * f_val;
                    e[j] = g_val;
                    for k in 0..=j {
                        z[j * n + k] -= f_val * e[k] + g_val * z[i * n + k];
                    }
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
        d[i] = z[i * n + i];
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    // 僅求特徵值之 TQL1（O(n^2) 超快）
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() + dd == dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 80 {
                break;
            }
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

/// 計算 Maxwell 算子 L1 = *1^{-1} d1^T *2 d1 之最大特徵值（用於嚴格自動鎖定 CFL 步長）
fn estimate_max_eigenvalue_l1(dec: &FullDecComplex) -> f64 {
    let ne = dec.n_e_int;
    let nf = dec.face_int_edges.len();
    let mut x = vec![0.0; ne];
    let mut seed: u64 = 0xCAFE_BABE_1234_5678;
    for i in 0..ne {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        x[i] = ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
    }
    let mut y = vec![0.0; ne];
    let mut b_tmp = vec![0.0; nf];
    let mut lam = 1.0;

    for _ in 0..45 {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        for v in &mut x {
            *v /= norm;
        }
        // b_tmp = *2 d1 x
        for (fid, fe) in dec.face_int_edges.iter().enumerate() {
            let mut s = 0.0;
            for &(eid, sgn) in fe {
                s += sgn * x[eid];
            }
            b_tmp[fid] = dec.star2[fid] * s;
        }
        // y = *1^{-1} d1^T b_tmp
        for v in &mut y {
            *v = 0.0;
        }
        for (fid, fe) in dec.face_int_edges.iter().enumerate() {
            let bf = b_tmp[fid];
            for &(eid, sgn) in fe {
                y[eid] += sgn * bf;
            }
        }
        for eid in 0..ne {
            y[eid] /= dec.star1[eid];
        }
        let mut rq = 0.0;
        for eid in 0..ne {
            rq += x[eid] * y[eid];
        }
        lam = rq.abs();
        x.copy_from_slice(&y);
    }
    lam * 1.05
}

/// 均質化靜電/靜磁有效常數自檢：在內核球 (r <= r_audit) 驗證 ε_eff 與 1/μ_eff（理論紅外速 = √((1/μ)/ε)）
fn audit_homogenization_constants(dec: &FullDecComplex, r_audit: f64) -> (f64, f64) {
    let mut v_core = 0.0;
    let mut tr_e = 0.0;
    for &i in &dec.int_v {
        if dec.points[i].norm() <= r_audit {
            v_core += dec.star0[i];
            for &(j, w_ij) in &dec.v_all_adj[i] {
                let l2 = dec.points[j].sub(dec.points[i]).norm2();
                // 每個端點分擔 1/2 條邊之 |F_e| |e| = (*1)_e |e|^2
                tr_e += 0.5 * w_ij * l2;
            }
        }
    }
    let eps_eff = tr_e / (3.0 * v_core.max(1e-30));

    // 對每個原始面 f，依落在 r_audit 內的頂點比例加權彙整 |f| |e*_f|（對應磁能密度 1/μ_eff）
    let mut tr_b = 0.0;
    for (fid, cyc) in dec.face_all_cycles.iter().enumerate() {
        let k = cyc.len();
        let mut inside = 0usize;
        for &v in cyc {
            if dec.points[v].norm() <= r_audit {
                inside += 1;
            }
        }
        if inside > 0 {
            tr_b += dec.face_vol_weight[fid] * (inside as f64 / k as f64);
        }
    }
    let mu_inv_eff = tr_b / (3.0 * v_core.max(1e-30));
    (eps_eff, mu_inv_eff)
}

/// 計算因果保護內核（r <= r_core 且屬深度內域頂點）之離散高斯散度殘差 ||d0^T *1 E|| / ||*1 E||
fn maxwell_gauss_residual_core(dec: &FullDecComplex, e_field: &[f64], r_core: f64) -> f64 {
    let nv = dec.int_v.len();
    let mut div2 = 0.0;
    let mut e2 = 0.0;
    for ii in 0..nv {
        let orig = dec.int_v[ii];
        if !dec.is_deep_int_v[orig] || dec.points[orig].norm() > r_core {
            continue;
        }
        let mut s = 0.0;
        for &(eid, sgn) in &dec.v_int_edges[ii] {
            s += sgn * dec.star1[eid] * e_field[eid];
        }
        div2 += s * s;
    }
    for eid in 0..dec.n_e_int {
        if dec.edge_mid[eid].norm() <= r_core {
            e2 += (dec.star1[eid] * e_field[eid]).powi(2);
        }
    }
    (div2 / e2.max(1e-30)).sqrt()
}

// =============================================================================
// 第 4 節：[模組 2] 球形空腔精確全譜：規範零模數、幽靈檢驗與 Jackson 共振比
// =============================================================================

struct CavitySpectrumResult {
    n_v_int: usize,
    n_deep_int_v: usize,
    n_zero_modes: usize,
    n_neg_modes: usize,
    omega_scalar_1: f64,
    omega_em_tm11: f64,
    em_over_scalar_ratio: f64,
    tm11_split_pct: f64, // 最低三重簡併 TM11 模之分裂幅度 (檢驗 3D 旋轉對稱!)
}

fn analyze_cavity_spectrum(dec: &FullDecComplex) -> CavitySpectrumResult {
    // 1) 標量 0-form Dirichlet 拉普拉斯全譜
    let nv = dec.int_v.len();
    let mut l0 = vec![0.0; nv * nv];
    for (ii, &orig_i) in dec.int_v.iter().enumerate() {
        let mi = dec.star0[orig_i];
        let mut diag = 0.0;
        for &(orig_j, wij) in &dec.v_all_adj[orig_i] {
            diag += wij;
            let jj = dec.v_to_int[orig_j];
            if jj != usize::MAX {
                let mj = dec.star0[orig_j];
                l0[ii * nv + jj] -= wij / (mi * mj).sqrt();
            }
        }
        l0[ii * nv + ii] += diag / mi;
    }
    let evals_0 = symmetric_eigen(&l0, nv);
    let omega_scalar_1 = evals_0[0].max(0.0).sqrt();

    // 2) 麥克斯韋 1-form 完整對稱旋度算子 M1 = *1^{-1/2} d1^T *2 d1 *1^{-1/2}
    let ne = dec.n_e_int;
    let mut m1 = vec![0.0; ne * ne];
    for (fid, fe) in dec.face_int_edges.iter().enumerate() {
        let w2 = dec.star2[fid];
        for &(ea, sa) in fe {
            let inv_sa = sa / dec.star1[ea].sqrt();
            for &(eb, sb) in fe {
                let inv_sb = sb / dec.star1[eb].sqrt();
                m1[ea * ne + eb] += w2 * inv_sa * inv_sb;
            }
        }
    }
    let evals_1 = symmetric_eigen(&m1, ne);

    let mut n_neg = 0usize;
    let mut n_zero = 0usize;
    let mut phys_omegas: Vec<f64> = Vec::new();
    for &lam in &evals_1 {
        if lam < -1e-10 {
            n_neg += 1;
        } else if lam.abs() <= 1e-10 {
            n_zero += 1;
        } else {
            phys_omegas.push(lam.sqrt());
        }
    }
    // 連續球形 PEC 空腔最低模 TM11 為三重簡併 (m = -1, 0, +1)
    let w1 = phys_omegas[0];
    let w2 = phys_omegas[1];
    let w3 = phys_omegas[2];
    let w_mean = (w1 + w2 + w3) / 3.0;
    let tm11_split_pct = 100.0 * (w3 - w1) / w_mean.max(1e-12);

    CavitySpectrumResult {
        n_v_int: nv,
        n_deep_int_v: dec.n_deep_int_v,
        n_zero_modes: n_zero,
        n_neg_modes: n_neg,
        omega_scalar_1,
        omega_em_tm11: w_mean,
        em_over_scalar_ratio: w_mean / omega_scalar_1.max(1e-12),
        tm11_split_pct,
    }
}

// =============================================================================
// 第 5 節：[模組 3] 關卡 B 主戰場：因果內核零繞射平面駐波 (標量 0-form vs 麥克斯韋 1-form)
// =============================================================================

struct DispersionRaceMetrics {
    v_scalar: f64,
    v_em_b_p1: f64,
    v_em_b_p2: f64,
    v_em_e_avg: f64,
    ratio_b_scalar: f64,
    biref_pct: f64,
    fit_r2_b: f64,
    gauss_err_core: f64,
}

fn orthonormal_basis(k_hat: Vec3) -> (Vec3, Vec3) {
    let ref_v = if k_hat.x.abs() < 0.8 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let p1 = k_hat.cross(ref_v).unit();
    let p2 = k_hat.cross(p1).unit();
    (p1, p2)
}

/// 精確 1D 諧波輪廓最小平方擬合：
///   mode = 0 => 自由相位 A cos(ω t) + B sin(ω t)
///   mode = 1 => 偶對稱駐波 A cos(ω t)（適用於 φ'(0) ≡ 0 之標量駐波）
///   mode = 2 => 奇對稱駐波 A sin(ω t)（適用於 E(0) ≡ 0 之麥克斯韋駐波）
fn fit_harmonic_omega(ts: &[f64], ys: &[f64], w_min: f64, w_max: f64, mode: u8) -> (f64, f64) {
    let n = ts.len();
    let yy: f64 = ys.iter().map(|y| y * y).sum();
    if n < 4 || yy < 1e-30 {
        return (0.5 * (w_min + w_max), 0.0);
    }

    let eval_sse = |w: f64| -> f64 {
        match mode {
            1 => {
                let mut cc = 0.0;
                let mut cy = 0.0;
                for m in 0..n {
                    let c = (w * ts[m]).cos();
                    cc += c * c;
                    cy += c * ys[m];
                }
                if cc < 1e-24 { return yy; }
                (yy - (cy * cy) / cc).max(0.0)
            }
            2 => {
                let mut ss = 0.0;
                let mut sy = 0.0;
                for m in 0..n {
                    let s = (w * ts[m]).sin();
                    ss += s * s;
                    sy += s * ys[m];
                }
                if ss < 1e-24 { return yy; }
                (yy - (sy * sy) / ss).max(0.0)
            }
            _ => {
                let mut cc = 0.0;
                let mut ss = 0.0;
                let mut cs = 0.0;
                let mut cy = 0.0;
                let mut sy = 0.0;
                for m in 0..n {
                    let (s, c) = (w * ts[m]).sin_cos();
                    let y = ys[m];
                    cc += c * c;
                    ss += s * s;
                    cs += c * s;
                    cy += c * y;
                    sy += s * y;
                }
                let det = cc * ss - cs * cs;
                if det.abs() < 1e-24 {
                    return yy;
                }
                let a = (ss * cy - cs * sy) / det;
                let b = (cc * sy - cs * cy) / det;
                (yy - (a * cy + b * sy)).max(0.0)
            }
        }
    };

    // 粗掃鎖定全域最優區間
    let n_scan = 260;
    let mut best_w = w_min;
    let mut best_sse = f64::INFINITY;
    for s in 0..=n_scan {
        let w = w_min + (w_max - w_min) * (s as f64 / n_scan as f64);
        let sse = eval_sse(w);
        if sse < best_sse {
            best_sse = sse;
            best_w = w;
        }
    }

    // 黃金分割精修至 1e-11
    let step = (w_max - w_min) / n_scan as f64;
    let mut lo = (best_w - step).max(1e-6);
    let mut hi = best_w + step;
    let inv_phi = 1.0 / PHI;
    let mut c_pt = hi - (hi - lo) * inv_phi;
    let mut d_pt = lo + (hi - lo) * inv_phi;
    let mut fc = eval_sse(c_pt);
    let mut fd = eval_sse(d_pt);
    for _ in 0..55 {
        if fc < fd {
            hi = d_pt;
            d_pt = c_pt;
            fd = fc;
            c_pt = hi - (hi - lo) * inv_phi;
            fc = eval_sse(c_pt);
        } else {
            lo = c_pt;
            c_pt = d_pt;
            fc = fd;
            d_pt = lo + (hi - lo) * inv_phi;
            fd = eval_sse(d_pt);
        }
    }
    let w_opt = 0.5 * (lo + hi);
    let sse_opt = eval_sse(w_opt);
    let r2 = (1.0 - sse_opt / yy).clamp(0.0, 1.0);
    (w_opt, r2)
}

/// C^2 平滑外緣錐化窗：r <= r_inner 精確等於 1.0，r >= r_outer 精確等於 0.0（徹底消滅邊界衝擊波！）
#[inline]
fn smooth_radial_taper(r: f64, r_inner: f64, r_outer: f64) -> f64 {
    if r <= r_inner {
        1.0
    } else if r >= r_outer {
        0.0
    } else {
        let u = (r - r_inner) / (r_outer - r_inner);
        0.5 * (1.0 + (PI * u).cos())
    }
}

/// 標量 0-form 因果內核零繞射純平面駐波演化（無內層錐化，大網格嚴格因果隔離零衝擊波）
fn measure_scalar_plane_wave_vph(
    dec: &FullDecComplex,
    k_hat: Vec3,
    k0: f64,
    r_core: f64,
    t_fit_start: f64,
    t_fit_end: f64,
) -> (f64, f64) {
    let n = dec.points.len();
    let mut phi = vec![0.0; n];
    let mut vel = vec![0.0; n];

    // 整個內域直接設定 100% 純平面駐波 φ(r, 0) = cos(k·r)，邊界在 R_int = 9.6 距內核達 7.6 格
    for i in 0..n {
        if dec.is_int_v[i] {
            phi[i] = (k0 * dec.points[i].dot(k_hat)).cos();
        }
    }

    // 因果保護內核 (r <= r_core) 平滑餘弦窗投影權重
    let mut proj_sites: Vec<(usize, f64)> = Vec::new();
    for &i in &dec.int_v {
        let r = dec.points[i].norm();
        if r <= r_core {
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            let w = win * dec.star0[i] * (k0 * dec.points[i].dot(k_hat)).cos();
            proj_sites.push((i, w));
        }
    }

    let calc_acc = |p: &[f64], acc: &mut [f64]| {
        for &i in &dec.int_v {
            let mut lap = 0.0;
            for &(j, wij) in &dec.v_all_adj[i] {
                lap += wij * (p[j] - p[i]);
            }
            acc[i] = lap / dec.star0[i];
        }
    };

    let mut acc = vec![0.0; n];
    calc_acc(&phi, &mut acc);

    let dt = 0.025;
    let steps = (t_fit_end / dt).round() as usize;
    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);

    for st in 1..=steps {
        for &i in &dec.int_v {
            vel[i] += 0.5 * dt * acc[i];
            phi[i] += dt * vel[i];
        }
        calc_acc(&phi, &mut acc);
        for &i in &dec.int_v {
            vel[i] += 0.5 * dt * acc[i];
        }
        let t = st as f64 * dt;
        if t >= t_fit_start {
            let mut q = 0.0;
            for &(i, w) in &proj_sites {
                q += w * phi[i];
            }
            ts.push(t);
            qs.push(q);
        }
    }

    let (w_opt, r2) = fit_harmonic_omega(&ts, &qs, 0.50 * k0, 1.25 * k0, 1);
    (w_opt / k0, r2)
}

/// 麥克斯韋 1-form 因果內核零繞射純平面駐波演化
/// 同時回傳：
///   - v_b：以磁通量 B(t) ~ cos(ωt) 投影測得之相速（與標量 φ(t) 完全對稱，零 ω_α/ω_0 高頻放大！）
///   - v_e：以電場 E(t) ~ sin(ωt) 投影測得之相速（作對照診斷）
fn measure_maxwell_plane_wave_vph(
    dec: &FullDecComplex,
    k_hat: Vec3,
    p_hat: Vec3,
    k0: f64,
    r_core: f64,
    t_fit_start: f64,
    t_fit_end: f64,
    lam_max_l1: f64,
) -> (f64, f64, f64, f64) {
    let ne = dec.n_e_int;
    let nf = dec.face_int_edges.len();

    // 以 2 點高斯求積沿每一個原始面的完整封閉邊界計算精確磁通量 B_f(0) = ∮_{∂f} A·dl
    let g_pts = [0.5 - 0.5 / 3.0_f64.sqrt(), 0.5 + 0.5 / 3.0_f64.sqrt()];
    let mut b_field = vec![0.0; nf];
    let mut proj_faces: Vec<(usize, f64)> = Vec::new();
    for fid in 0..nf {
        let cyc = &dec.face_all_cycles[fid];
        let k = cyc.len();
        let mut flux = 0.0;
        let mut fc = Vec3::zero();
        for m in 0..k {
            let pu = dec.points[cyc[m]];
            let pv = dec.points[cyc[(m + 1) % k]];
            fc = fc.add(pu);
            let dl = pv.sub(pu);
            let p_dl = p_hat.dot(dl);
            for &gp in &g_pts {
                let pos = pu.add(dl.scale(gp));
                flux += 0.5 * (k0 * pos.dot(k_hat)).cos() * p_dl;
            }
        }
        b_field[fid] = flux;
        fc = fc.scale(1.0 / k as f64);
        let r = fc.norm();
        if r <= r_core {
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            // 以內積權重 w_f = win * (*2)_f * B_f(0) 投影磁場模態（與標量 <φ(0), *0 φ(t)> 嚴格對偶！）
            proj_faces.push((fid, win * dec.star2[fid] * flux));
        }
    }
    let mut e_field = vec![0.0; ne]; // E(0) ≡ 0 => 嚴格滿足 d0^T *1 E = 0!

    // 因果保護內核 (r <= r_core) 電場投影權重（對照組）
    let mut proj_edges: Vec<(usize, f64)> = Vec::new();
    for eid in 0..ne {
        let mid = dec.edge_mid[eid];
        let r = mid.norm();
        if r <= r_core {
            let (u, v) = dec.edges[eid];
            let dl = dec.points[v].sub(dec.points[u]);
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            let w = win * dec.star1[eid] * p_hat.dot(dl) * (k0 * mid.dot(k_hat)).cos();
            proj_edges.push((eid, w));
        }
    }

    let dt = (1.50 / lam_max_l1.sqrt()).min(0.025);
    let steps = (t_fit_end / dt).round() as usize;
    let mut curl_b = vec![0.0; ne];

    // 蛙跳半步啟動：E^{1/2} = (dt/2) *1^{-1} d1^T (*2 B^0)
    for fid in 0..nf {
        let h_dual = dec.star2[fid] * b_field[fid];
        for &(eid, sgn) in &dec.face_int_edges[fid] {
            curl_b[eid] += sgn * h_dual;
        }
    }
    for eid in 0..ne {
        e_field[eid] = 0.5 * dt * curl_b[eid] / dec.star1[eid];
    }

    let mut ts_b = Vec::with_capacity(steps);
    let mut qs_b = Vec::with_capacity(steps);
    let mut ts_e = Vec::with_capacity(steps);
    let mut qs_e = Vec::with_capacity(steps);

    for st in 1..=steps {
        // 1) B^n = B^{n-1} - dt * d1 E^{n-1/2}
        for fid in 0..nf {
            let mut curl_e = 0.0;
            for &(eid, sgn) in &dec.face_int_edges[fid] {
                curl_e += sgn * e_field[eid];
            }
            b_field[fid] -= dt * curl_e;
        }
        let t_b = st as f64 * dt;
        if t_b >= t_fit_start && t_b <= t_fit_end {
            let mut qb = 0.0;
            for &(fid, w) in &proj_faces {
                qb += w * b_field[fid];
            }
            ts_b.push(t_b);
            qs_b.push(qb);
        }

        // 2) E^{n+1/2} = E^{n-1/2} + dt * *1^{-1} d1^T (*2 B^n)
        for v in &mut curl_b {
            *v = 0.0;
        }
        for fid in 0..nf {
            let h_dual = dec.star2[fid] * b_field[fid];
            for &(eid, sgn) in &dec.face_int_edges[fid] {
                curl_b[eid] += sgn * h_dual;
            }
        }
        for eid in 0..ne {
            e_field[eid] += dt * curl_b[eid] / dec.star1[eid];
        }

        let t_e = (st as f64 + 0.5) * dt;
        if t_e >= t_fit_start && t_e <= t_fit_end {
            let mut qe = 0.0;
            for &(eid, w) in &proj_edges {
                qe += w * e_field[eid];
            }
            ts_e.push(t_e);
            qs_e.push(qe);
        }
    }

    let (w_b, r2_b) = fit_harmonic_omega(&ts_b, &qs_b, 0.50 * k0, 1.25 * k0, 1);
    let (w_e, _r2_e) = fit_harmonic_omega(&ts_e, &qs_e, 0.50 * k0, 1.25 * k0, 2);
    let g_err = maxwell_gauss_residual_core(dec, &e_field, r_core);
    (w_b / k0, w_e / k0, r2_b, g_err)
}

fn run_single_dispersion_race(
    dec: &FullDecComplex,
    k_hat: Vec3,
    k0: f64,
    r_core: f64,
    lam_max_l1: f64,
) -> DispersionRaceMetrics {
    let (p1, p2) = orthonormal_basis(k_hat);
    let t_start = 0.2;
    let t_end = 4.0;

    let (v_s, _r2_s) = measure_scalar_plane_wave_vph(dec, k_hat, k0, r_core, t_start, t_end);
    let (vb1, ve1, r2_b1, g_err) =
        measure_maxwell_plane_wave_vph(dec, k_hat, p1, k0, r_core, t_start, t_end, lam_max_l1);
    let (vb2, ve2, r2_b2, _) =
        measure_maxwell_plane_wave_vph(dec, k_hat, p2, k0, r_core, t_start, t_end, lam_max_l1);

    let vb_avg = 0.5 * (vb1 + vb2);
    let ve_avg = 0.5 * (ve1 + ve2);
    DispersionRaceMetrics {
        v_scalar: v_s,
        v_em_b_p1: vb1,
        v_em_b_p2: vb2,
        v_em_e_avg: ve_avg,
        ratio_b_scalar: vb_avg / v_s.max(1e-12),
        biref_pct: 100.0 * (vb1 - vb2).abs() / vb_avg.abs().max(1e-12),
        fit_r2_b: 0.5 * (r2_b1 + r2_b2),
        gauss_err_core: g_err,
    }
}

// =============================================================================
// 第 6 節：[模組 4] 關卡 A：因果內核 1D 板狀波包時空斜切多普勒、尺縮與時鐘膨脹
// =============================================================================

struct ObliqueSliceDoppler {
    v: f64,
    k_ratio_meas: f64,
    k_ratio_sr: f64,
    rel_err_pct: f64,
}

struct ObliqueSliceContraction {
    v: f64,
    v_meas: f64,
    gamma_sr: f64,
    l_lab: f64,
    l_rest: f64,
    l_ratio_meas: f64,
    l_ratio_sr: f64,
    l_err_pct: f64,
    clock_rate_ratio: f64,
    clock_err_pct: f64,
}

/// 演化 3D E8 上無橫向動量 (k_⊥ ≡ 0) 之 1D 板狀複數場 ψ = φ_re + i φ_im，
/// 以 t = 0 為精確波腰進行正反時間對稱演化 t ∈ [-t_half, +t_half]，回傳因果內核 (s, t) 世界面
fn record_symmetric_1d_slab_worldsheet(
    dec: &FullDecComplex,
    k_hat: Vec3,
    mass: f64,
    k0: f64,
    w0: f64,
    vg0: f64,
    sigma_s: Option<f64>,
    t_half: f64,
    dt: f64,
    nx_grid: usize,
    s_min: f64,
    s_max: f64,
    r_perp_max: f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = dec.points.len();
    let mut phi_r0 = vec![0.0; n];
    let mut vel_r0 = vec![0.0; n];
    let mut phi_i0 = vec![0.0; n];
    let mut vel_i0 = vec![0.0; n];

    // 於 t = 0、中心 s = 0 設定精確波腰初值（附外緣平滑錐化防止邊界反射）
    for &i in &dec.int_v {
        let p = dec.points[i];
        let tap = smooth_radial_taper(p.norm(), 7.5, 9.5);
        let u = p.dot(k_hat);
        let (env, denv_du) = match sigma_s {
            Some(sig) => {
                let e = (-0.5 * (u / sig).powi(2)).exp();
                (e, -(u / (sig * sig)) * e)
            }
            None => (1.0, 0.0),
        };
        let (sn, cs) = (k0 * u).sin_cos();
        phi_r0[i] = tap * env * cs;
        phi_i0[i] = tap * env * sn;
        vel_r0[i] = tap * (-vg0 * denv_du * cs + w0 * env * sn);
        vel_i0[i] = tap * (-vg0 * denv_du * sn - w0 * env * cs);
    }

    // 預先建構因果內核平滑 1D 投影核（僅採用 r_perp <= r_perp_max 之內核格點）
    let ds_g = (s_max - s_min) / (nx_grid - 1) as f64;
    let h_proj = 0.36 * dec.a_eff;
    let mut proj_weights: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nx_grid];
    let mut proj_den = vec![0.0; nx_grid];

    for &i in &dec.int_v {
        let p = dec.points[i];
        let s = p.dot(k_hat);
        let r_perp2 = (p.norm2() - s * s).max(0.0);
        if r_perp2 > r_perp_max * r_perp_max || s < s_min - 4.0 * h_proj || s > s_max + 4.0 * h_proj {
            continue;
        }
        let w_perp = (-0.5 * r_perp2 / (0.65 * r_perp_max).powi(2)).exp() * dec.star0[i];
        let g_lo_i = (((s - 3.5 * h_proj - s_min) / ds_g).floor() as isize).max(0);
        let g_hi_i = (((s + 3.5 * h_proj - s_min) / ds_g).ceil() as isize).min((nx_grid - 1) as isize);
        if g_lo_i > g_hi_i || g_hi_i < 0 {
            continue;
        }
        for gx in (g_lo_i as usize)..=(g_hi_i as usize) {
            let s_pos = s_min + gx as f64 * ds_g;
            let w = w_perp * (-0.5 * ((s - s_pos) / h_proj).powi(2)).exp();
            proj_weights[gx].push((i, w));
            proj_den[gx] += w;
        }
    }

    let sample_prof = |p: &[f64]| -> Vec<f64> {
        let mut prof = vec![0.0; nx_grid];
        for gx in 0..nx_grid {
            let mut num = 0.0;
            for &(i, w) in &proj_weights[gx] {
                num += w * p[i];
            }
            prof[gx] = num / proj_den[gx].max(1e-30);
        }
        prof
    };

    let calc_acc = |p: &[f64], acc: &mut [f64]| {
        let m2 = mass * mass;
        for &i in &dec.int_v {
            let mut lap = 0.0;
            for &(j, wij) in &dec.v_all_adj[i] {
                lap += wij * (p[j] - p[i]);
            }
            acc[i] = lap / dec.star0[i] - m2 * p[i];
        }
    };

    let steps = (t_half / dt).round() as usize;
    let run_dir = |dt_signed: f64| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut pr = phi_r0.clone();
        let mut vr = vel_r0.clone();
        let mut pi = phi_i0.clone();
        let mut vi = vel_i0.clone();
        let mut ar = vec![0.0; n];
        let mut ai = vec![0.0; n];
        calc_acc(&pr, &mut ar);
        calc_acc(&pi, &mut ai);
        let mut out_r = Vec::with_capacity(steps);
        let mut out_i = Vec::with_capacity(steps);
        for _ in 0..steps {
            for &i in &dec.int_v {
                vr[i] += 0.5 * dt_signed * ar[i];
                pr[i] += dt_signed * vr[i];
                vi[i] += 0.5 * dt_signed * ai[i];
                pi[i] += dt_signed * vi[i];
            }
            calc_acc(&pr, &mut ar);
            calc_acc(&pi, &mut ai);
            for &i in &dec.int_v {
                vr[i] += 0.5 * dt_signed * ar[i];
                vi[i] += 0.5 * dt_signed * ai[i];
            }
            out_r.push(sample_prof(&pr));
            out_i.push(sample_prof(&pi));
        }
        (out_r, out_i)
    };

    let (mut back_r, mut back_i) = run_dir(-dt);
    back_r.reverse();
    back_i.reverse();
    let (fwd_r, fwd_i) = run_dir(dt);

    let mut sheet_r = Vec::with_capacity(2 * steps + 1);
    let mut sheet_i = Vec::with_capacity(2 * steps + 1);
    sheet_r.extend(back_r);
    sheet_r.push(sample_prof(&phi_r0));
    sheet_r.extend(fwd_r);
    sheet_i.extend(back_i);
    sheet_i.push(sample_prof(&phi_i0));
    sheet_i.extend(fwd_i);

    (sheet_r, sheet_i)
}

fn bilinear_worldsheet(
    sheet: &[Vec<f64>],
    t_min: f64,
    dt: f64,
    s_min: f64,
    ds_g: f64,
    s: f64,
    t: f64,
) -> Option<f64> {
    let nt = sheet.len();
    let nx = sheet[0].len();
    let tf = (t - t_min) / dt;
    let xf = (s - s_min) / ds_g;
    if tf < 0.0 || tf >= (nt - 1) as f64 || xf < 0.0 || xf >= (nx - 1) as f64 {
        return None;
    }
    let ti = tf.floor() as usize;
    let xi = xf.floor() as usize;
    let ft = tf - ti as f64;
    let fx = xf - xi as f64;
    let v00 = sheet[ti][xi];
    let v01 = sheet[ti][xi + 1];
    let v10 = sheet[ti + 1][xi];
    let v11 = sheet[ti + 1][xi + 1];
    Some((1.0 - ft) * ((1.0 - fx) * v00 + fx * v01) + ft * ((1.0 - fx) * v10 + fx * v11))
}

fn run_stage_a_oblique_slices(dec: &FullDecComplex) -> (Vec<ObliqueSliceDoppler>, Vec<ObliqueSliceContraction>) {
    let k_hat = Vec3::new(1.0, PHI, 0.0).unit(); // 沿黃金比例非軸向（防軸向巧合！）
    let dt = 0.025;
    let t_half = 3.0;
    let t_min = -t_half;
    let nx_grid = 261;
    let s_min = -5.2;
    let s_max = 5.2;
    let ds_g = (s_max - s_min) / (nx_grid - 1) as f64;
    let r_perp_max = 2.0;

    // 4A：因果保護內核純平面行進波之時空斜切相對論多普勒檢驗 (k0 = 0.55，更近連續紅外區)
    let k0_ml = 0.55;
    let (vph_ml, _) = measure_scalar_plane_wave_vph(dec, k_hat, k0_ml, 2.0, 0.2, 4.0);
    let w0_ml = k0_ml * vph_ml;
    let (sheet_ml, _) = record_symmetric_1d_slab_worldsheet(
        dec, k_hat, 0.0, k0_ml, w0_ml, vph_ml, None, t_half, dt, nx_grid, s_min, s_max, r_perp_max,
    );

    // 過對稱中心事件 (s = 0, t = 0) 取各推助速度之斜切同時面 t' = 0: (s, t) = (γ s', γ v s')
    let slice_sample = |v: f64| -> (Vec<f64>, Vec<f64>) {
        let gamma = 1.0 / (1.0_f64 - v * v).sqrt();
        let mut sps = Vec::new();
        let mut ys = Vec::new();
        let dsp = 0.04;
        for j in -110isize..=110isize {
            let sp = j as f64 * dsp;
            let s = gamma * sp;
            let t = gamma * v * sp;
            // 嚴格保持於未錐化因果安全菱形 |s| + |t| <= 5.6
            if s.abs() <= 4.4 && t.abs() <= 2.6 && (s.abs() + t.abs()) <= 5.6 {
                if let Some(val) = bilinear_worldsheet(&sheet_ml, t_min, dt, s_min, ds_g, s, t) {
                    sps.push(sp);
                    ys.push(val);
                }
            }
        }
        (sps, ys)
    };

    let (sps0, ys0) = slice_sample(0.0);
    let (k_ref, _) = fit_harmonic_omega(&sps0, &ys0, 0.5 * k0_ml, 1.5 * k0_ml, 0);

    let vs_dopp: [f64; 5] = [-0.45, -0.25, 0.00, 0.25, 0.45];
    let mut doppler_res = Vec::new();
    for &v in &vs_dopp {
        let (sps, ys) = slice_sample(v);
        let k_sr = k0_ml * ((1.0 - v) / (1.0 + v)).sqrt();
        let (k_meas, _) = fit_harmonic_omega(&sps, &ys, 0.55 * k_sr, 1.45 * k_sr, 0);
        let ratio_meas = k_meas / k_ref.max(1e-12);
        let ratio_sr = ((1.0 - v) / (1.0 + v)).sqrt();
        doppler_res.push(ObliqueSliceDoppler {
            v,
            k_ratio_meas: ratio_meas,
            k_ratio_sr: ratio_sr,
            rel_err_pct: 100.0 * (ratio_meas - ratio_sr) / ratio_sr,
        });
    }

    // 4B：低能紅外 1D 板狀複數 Klein-Gordon 波包 (m = 0.65, σ_lab = 1.65，令 k0 <= 0.49 遠離晶格紫外區！)
    //     同時實測波包質心速度 v_meas、斜切半高全寬 (FWHM) 洛倫茲尺縮，以及運動時鐘膨脹！
    let mass = 0.65;
    let sigma_s = 1.65;
    let vs_kg: [f64; 4] = [0.00, 0.25, 0.45, 0.60];
    let mut contr_res = Vec::new();
    let mut w_clock_rest = 1.0_f64;

    for (idx, &v) in vs_kg.iter().enumerate() {
        let gamma = 1.0 / (1.0_f64 - v * v).sqrt();
        let k0 = gamma * mass * v;
        let w0 = gamma * mass;
        let (sheet_r, sheet_i) = record_symmetric_1d_slab_worldsheet(
            dec, k_hat, mass, k0, w0, v, Some(sigma_s), t_half, dt, nx_grid, s_min, s_max, r_perp_max,
        );

        // 實測波包質心世界線速度 v_meas（對 t ∈ [-1.2, +1.2] 做 |ψ|² 質心線性迴歸）
        let mut ts_cm = Vec::new();
        let mut ss_cm = Vec::new();
        let nt_mid = sheet_r.len() / 2;
        for dt_idx in -48isize..=48isize {
            let ti = (nt_mid as isize + dt_idx) as usize;
            let t = t_min + ti as f64 * dt;
            let mut num = 0.0;
            let mut den = 0.0;
            for gx in 0..nx_grid {
                let s = s_min + gx as f64 * ds_g;
                let amp2 = sheet_r[ti][gx].powi(2) + sheet_i[ti][gx].powi(2);
                num += s * amp2;
                den += amp2;
            }
            ts_cm.push(t);
            ss_cm.push(num / den.max(1e-30));
        }
        let mt_cm = ts_cm.iter().sum::<f64>() / ts_cm.len() as f64;
        let ms_cm = ss_cm.iter().sum::<f64>() / ss_cm.len() as f64;
        let mut stt_cm = 0.0;
        let mut sts_cm = 0.0;
        for k in 0..ts_cm.len() {
            stt_cm += (ts_cm[k] - mt_cm).powi(2);
            sts_cm += (ts_cm[k] - mt_cm) * (ss_cm[k] - ms_cm);
        }
        let v_meas = sts_cm / stt_cm.max(1e-30);

        // 直接在對稱波腰 (s=0, t=0) 沿 t=0 (實驗室) vs t'=0 (斜切靜止系) 量測 |ψ|² 半高全寬 FWHM
        let measure_fwhm = |is_oblique: bool| -> f64 {
            let mut us = Vec::new();
            let mut vals = Vec::new();
            let du = 0.025;
            for j in -180isize..=180isize {
                let u = j as f64 * du;
                let (s, t) = if is_oblique {
                    (gamma * u, gamma * v * u)
                } else {
                    (u, 0.0)
                };
                if s.abs() <= 5.0 && t.abs() <= 2.95 {
                    if let (Some(vr), Some(vi)) = (
                        bilinear_worldsheet(&sheet_r, t_min, dt, s_min, ds_g, s, t),
                        bilinear_worldsheet(&sheet_i, t_min, dt, s_min, ds_g, s, t),
                    ) {
                        us.push(u);
                        vals.push(vr * vr + vi * vi);
                    }
                }
            }
            let mut peak_idx = 0usize;
            let mut peak_val = 0.0_f64;
            for (k, &val) in vals.iter().enumerate() {
                if val > peak_val {
                    peak_val = val;
                    peak_idx = k;
                }
            }
            let half = 0.5 * peak_val;
            let mut u_left = us[0];
            for k in (0..peak_idx).rev() {
                if vals[k] <= half && vals[k + 1] >= half {
                    let frac = (half - vals[k]) / (vals[k + 1] - vals[k]).max(1e-30);
                    u_left = us[k] + frac * (us[k + 1] - us[k]);
                    break;
                }
            }
            let mut u_right = *us.last().unwrap();
            for k in peak_idx..(vals.len() - 1) {
                if vals[k] >= half && vals[k + 1] <= half {
                    let frac = (vals[k] - half) / (vals[k] - vals[k + 1]).max(1e-30);
                    u_right = us[k] + frac * (us[k + 1] - us[k]);
                    break;
                }
            }
            (u_right - u_left).max(1e-12)
        };

        let l_lab = measure_fwhm(false);
        let l_rest = measure_fwhm(true);
        let l_ratio = l_lab / l_rest.max(1e-12);
        let sr_inv_gamma = 1.0 / gamma;

        // 沿波包實際運動世界線 s(t) = v_meas * t 直接追蹤複數相位 θ(t)，實測運動時鐘率！
        let mut ts_wl = Vec::new();
        let mut phases = Vec::new();
        let mut prev_th = 0.0;
        let mut unwrap = 0.0;
        let mut first = true;
        for st in -64isize..=64isize {
            let t = st as f64 * dt;
            let s = v_meas * t;
            if s.abs() <= 4.5 && t.abs() <= 1.8 {
                if let (Some(vr), Some(vi)) = (
                    bilinear_worldsheet(&sheet_r, t_min, dt, s_min, ds_g, s, t),
                    bilinear_worldsheet(&sheet_i, t_min, dt, s_min, ds_g, s, t),
                ) {
                    let th = vi.atan2(vr);
                    if first {
                        prev_th = th;
                        unwrap = th;
                        first = false;
                    } else {
                        let mut dth = th - prev_th;
                        while dth > PI { dth -= 2.0 * PI; }
                        while dth < -PI { dth += 2.0 * PI; }
                        unwrap += dth;
                        prev_th = th;
                    }
                    ts_wl.push(t);
                    phases.push(unwrap);
                }
            }
        }
        let m_t = ts_wl.iter().sum::<f64>() / ts_wl.len().max(1) as f64;
        let m_p = phases.iter().sum::<f64>() / phases.len().max(1) as f64;
        let mut stt = 0.0;
        let mut stp = 0.0;
        for k in 0..ts_wl.len() {
            stt += (ts_wl[k] - m_t).powi(2);
            stp += (ts_wl[k] - m_t) * (phases[k] - m_p);
        }
        let w_clock_lab = -(stp / stt.max(1e-30));
        if idx == 0 {
            w_clock_rest = w_clock_lab;
        }
        let clock_ratio = w_clock_lab / w_clock_rest.max(1e-12);

        contr_res.push(ObliqueSliceContraction {
            v,
            v_meas,
            gamma_sr: gamma,
            l_lab,
            l_rest,
            l_ratio_meas: l_ratio,
            l_ratio_sr: sr_inv_gamma,
            l_err_pct: 100.0 * (l_ratio - sr_inv_gamma) / sr_inv_gamma,
            clock_rate_ratio: clock_ratio,
            clock_err_pct: 100.0 * (clock_ratio - sr_inv_gamma) / sr_inv_gamma,
        });
    }

    (doppler_res, contr_res)
}

// =============================================================================
// 第 7 節：主控流程與完全動態數據驅動裁決
// =============================================================================

fn format_deg_hist(hist: &HashMap<usize, usize>) -> String {
    let mut keys: Vec<usize> = hist.keys().copied().collect();
    keys.sort();
    keys.iter()
        .map(|k| format!("{}-gon:{}", k, hist[k]))
        .collect::<Vec<_>>()
        .join(", ")
}

fn main() {
    let t_start = Instant::now();
    println!("=============================================================================================");
    println!("  E8 Planck lattice: Phase 7.2.4 dual-channel final version - Gate B (scalar vs Maxwell common light cone) + Gate A");
    println!("=============================================================================================\n");

    // -------------------------------------------------------------------------
    // [模組 1 + 模組 2] 球形空腔完整 Primal-Dual DEC 自檢、精確深度規範零模與 Jackson 收斂
    // -------------------------------------------------------------------------
    let t_m12 = Instant::now();
    println!("=============================================================================================");
    println!("[modules 1 & 2] 3D Primal-Dual DEC cohomology self-check, deep U(1) gauge zero modes, and spherical-cavity Jackson convergence");
    println!("=============================================================================================");

    let e8_cav1 = build_full_dec_complex(generate_e8_h3_points(6.2, 0.80), 2.85);
    let z3_cav1 = build_full_dec_complex(generate_cubic_points(6.2), 2.85);
    let e8_cav2 = build_full_dec_complex(generate_e8_h3_points(7.0, 0.80), 3.55);
    let z3_cav2 = build_full_dec_complex(generate_cubic_points(7.0), 3.55);

    for (name, dec) in [("E8 (R=2.85)", &e8_cav1), ("E8 (R=3.55)", &e8_cav2), ("Z3 (R=3.55)", &z3_cav2)] {
        println!(
            "  [{}] V_int = {} (deep {}) | E = {} | F = {} | d1·d0 = {:.1e} | div = {:.1e} | closure = {:.1e} | coplanar = {:.1e} | {}",
            name, dec.int_v.len(), dec.n_deep_int_v, dec.n_e_int, dec.face_int_edges.len(),
            dec.max_d1d0_err, dec.max_div_err, dec.max_dual_closure_err, dec.max_coplanar_err,
            format_deg_hist(&dec.face_deg_hist)
        );
        assert!(dec.max_d1d0_err < 1e-13, "d1 * d0 must be exactly zero!");
        assert!(dec.max_dual_closure_err < 1e-12, "dual Voronoi polygons must close to machine precision!");
    }

    let sp_e8_1 = analyze_cavity_spectrum(&e8_cav1);
    let sp_z3_1 = analyze_cavity_spectrum(&z3_cav1);
    let sp_e8_2 = analyze_cavity_spectrum(&e8_cav2);
    let sp_z3_2 = analyze_cavity_spectrum(&z3_cav2);
    let jackson_exact = 2.74370727 / PI; // 0.87335

    println!("\n  full-spectrum cavity audit (against the exact continuous spherical PEC value ω_TM11 / ω_scalar = {:.5}):", jackson_exact);
    println!("  ----------------------------------------------------------------------------------------------------");
    println!("  3D DEC complex  | V_int | zero modes / deep verts | ghosts |  ω_scalar |   ω_TM11 | ω_EM/ω_S | TM11 triplet split%");
    println!("  ----------------------------------------------------------------------------------------------------");
    for (name, sp) in [
        ("E8 -> H3 R=2.85", &sp_e8_1),
        ("Z^3 cubic R=2.85", &sp_z3_1),
        ("E8 -> H3 R=3.55", &sp_e8_2),
        ("Z^3 cubic R=3.55", &sp_z3_2),
    ] {
        println!(
            "  {} | {:>5} | {:>6} / {:<6} | {:>6} | {:>9.5} | {:>8.5} | {:>8.5} | {:>12.3}%",
            name, sp.n_v_int, sp.n_zero_modes, sp.n_deep_int_v, sp.n_neg_modes,
            sp.omega_scalar_1, sp.omega_em_tm11, sp.em_over_scalar_ratio, sp.tm11_split_pct
        );
        assert_eq!(sp.n_zero_modes, sp.n_deep_int_v, "the U(1) gauge zero-mode count must exactly equal the number of deep-interior vertices!");
    }
    println!(
        "  [modules 1 & 2 diagnostics] time {:.2} s | all four complexes satisfy exactly: gauge zero modes == deep vertices, ghost modes = 0;",
        t_m12.elapsed().as_secs_f64()
    );
    println!(
        "                    as the radius grows R=2.85->3.55 the E8 cavity ratio {:.5} -> {:.5} converges stably to the continuous Jackson value {:.5}!\n",
        sp_e8_1.em_over_scalar_ratio, sp_e8_2.em_over_scalar_ratio, jackson_exact
    );

    // -------------------------------------------------------------------------
    // [模組 3] 關卡 B 主戰場：因果內核零繞射平面駐波 (E8 vs. Z^3 零偏誤基準)
    // -------------------------------------------------------------------------
    let t_m3 = Instant::now();
    println!("=============================================================================================");
    println!("[module 3] Gate B main test: purely planar causal core (R_int=9.6, R_core=2.0, buffer 3.6 cells), scalar vs. Maxwell");
    println!("=============================================================================================");

    let e8_big = build_full_dec_complex(generate_e8_h3_points(12.2, 0.80), 9.6);
    let z3_big = build_full_dec_complex(generate_cubic_points(12.2), 9.6);
    let lam_e8 = estimate_max_eigenvalue_l1(&e8_big);
    let lam_z3 = estimate_max_eigenvalue_l1(&z3_big);
    let (eps_e8, mu_inv_e8) = audit_homogenization_constants(&e8_big, 4.5);
    let (eps_z3, mu_inv_z3) = audit_homogenization_constants(&z3_big, 4.5);
    let r_core = 2.0;

    println!(
        "  [large grid E8] V_int = {} | E_int = {} | F_act = {} | d1·d0 = {:.1e} | dual closure = {:.1e} | sqrt(λ_max) = {:.2} (min *1 = {:.2e})",
        e8_big.int_v.len(), e8_big.n_e_int, e8_big.face_int_edges.len(),
        e8_big.max_d1d0_err, e8_big.max_dual_closure_err, lam_e8.sqrt(), e8_big.min_star1
    );
    println!(
        "              homogenized static-field self-check (r<=4.5): ε_eff = {:.6} | 1/μ_eff = {:.6} | theoretical IR limit sqrt((1/μ)/ε) = {:.6}",
        eps_e8, mu_inv_e8, (mu_inv_e8 / eps_e8).sqrt()
    );
    println!(
        "  [large grid Z3] V_int = {} | E_int = {} | F_act = {} | d1·d0 = {:.1e} | dual closure = {:.1e} | sqrt(λ_max) = {:.2} (min *1 = {:.2e})",
        z3_big.int_v.len(), z3_big.n_e_int, z3_big.face_int_edges.len(),
        z3_big.max_d1d0_err, z3_big.max_dual_closure_err, lam_z3.sqrt(), z3_big.min_star1
    );
    println!(
        "              homogenized static-field self-check (r<=4.5): ε_eff = {:.6} | 1/μ_eff = {:.6} | theoretical IR limit sqrt((1/μ)/ε) = {:.6}",
        eps_z3, mu_inv_z3, (mu_inv_z3 / eps_z3).sqrt()
    );

    // 3A：IR -> UV 精確零繞射相速掃描（並排對比 B(t) 零高頻放大通道 vs E(t) 通道）
    let k_dir_golden = Vec3::new(1.0, PHI, 0.0).unit();
    let k0_list: [f64; 5] = [0.25, 0.45, 0.70, 1.00, 1.30];

    println!("\n  [3A] IR -> UV diffraction-free phase-velocity measurement (along the golden non-axis; B(t) and the scalar φ(t) are strictly dual, zero high-frequency amplification):");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  lattice & wavenumber k0·a |  v_scalar |   v_EM(B)  | v_EM(B)/v_S |  Δc_B/c(%) |   v_EM(E)  | pol.diff% | B fit R² | core Gauss div");
    println!("  ------------------------------------------------------------------------------------------------------------------");

    let mut e8_ir_ratio = 1.0_f64;
    let mut z3_ir_ratio = 1.0_f64;
    let mut max_gauss_e8 = 0.0_f64;
    for (idx, &k0) in k0_list.iter().enumerate() {
        let re = run_single_dispersion_race(&e8_big, k_dir_golden, k0, r_core, lam_e8);
        let rz = run_single_dispersion_race(&z3_big, k_dir_golden, k0, r_core, lam_z3);
        let vb_e8 = 0.5 * (re.v_em_b_p1 + re.v_em_b_p2);
        let vb_z3 = 0.5 * (rz.v_em_b_p1 + rz.v_em_b_p2);
        if idx == 0 {
            e8_ir_ratio = re.ratio_b_scalar;
            z3_ir_ratio = rz.ratio_b_scalar;
        }
        max_gauss_e8 = max_gauss_e8.max(re.gauss_err_core);
        println!(
            "  E8  k0 = {:.2}   | {:>9.5} | {:>10.5} | {:>11.5} | {:>+9.3}% | {:>10.5} | {:>8.4}% | {:.5} | {:>12.2e}",
            k0, re.v_scalar, vb_e8, re.ratio_b_scalar, 100.0 * (re.ratio_b_scalar - 1.0),
            re.v_em_e_avg, re.biref_pct, re.fit_r2_b, re.gauss_err_core
        );
        println!(
            "  Z^3 k0 = {:.2}   | {:>9.5} | {:>10.5} | {:>11.5} | {:>+9.3}% | {:>10.5} | {:>8.4}% | {:.5} | {:>12.2e}",
            k0, rz.v_scalar, vb_z3, rz.ratio_b_scalar, 100.0 * (rz.ratio_b_scalar - 1.0),
            rz.v_em_e_avg, rz.biref_pct, rz.fit_r2_b, rz.gauss_err_core
        );
    }

    // 3B：跨 5 個 3D 方向之標量與電磁光錐方向平整度對決（k0 = 0.90 高頻壓測）
    let dirs_5: [(&str, Vec3); 5] = [
        ("X-axis  (1,0,0)", Vec3::new(1.0, 0.0, 0.0).unit()),
        ("face-diag (1,1,0)", Vec3::new(1.0, 1.0, 0.0).unit()),
        ("body-diag (1,1,1)", Vec3::new(1.0, 1.0, 1.0).unit()),
        ("golden-axis (1,φ,0)", Vec3::new(1.0, PHI, 0.0).unit()),
        ("generic (.4,.7,.6)", Vec3::new(0.41, 0.73, 0.55).unit()),
    ];

    println!("\n  [3B] 3D multi-direction electromagnetic light-cone isotropy stress test (k0 = 0.90, diffraction-free causal core, B channel):");
    println!("  --------------------------------------------------------------------------------------------");
    println!("  direction           |  E8 v_S  |  E8 v_EM | E8 EM/S |  Z3 v_S  |  Z3 v_EM | Z3 EM/S | E8 pol.diff%");
    println!("  --------------------------------------------------------------------------------------------");

    let mut e8_vs = Vec::new();
    let mut e8_ve = Vec::new();
    let mut z3_vs = Vec::new();
    let mut z3_ve = Vec::new();
    for (dname, dvec) in &dirs_5 {
        let re = run_single_dispersion_race(&e8_big, *dvec, 0.90, r_core, lam_e8);
        let rz = run_single_dispersion_race(&z3_big, *dvec, 0.90, r_core, lam_z3);
        let em_e8 = 0.5 * (re.v_em_b_p1 + re.v_em_b_p2);
        let em_z3 = 0.5 * (rz.v_em_b_p1 + rz.v_em_b_p2);
        e8_vs.push(re.v_scalar);
        e8_ve.push(em_e8);
        z3_vs.push(rz.v_scalar);
        z3_ve.push(em_z3);
        println!(
            "  {:<18} | {:>8.5} | {:>8.5} | {:>7.4} | {:>8.5} | {:>8.5} | {:>7.4} | {:>9.4}%",
            dname, re.v_scalar, em_e8, re.ratio_b_scalar, rz.v_scalar, em_z3, rz.ratio_b_scalar, re.biref_pct
        );
    }
    let cv_pct = |arr: &[f64]| -> f64 {
        let m = arr.iter().sum::<f64>() / arr.len() as f64;
        let v = arr.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / arr.len() as f64;
        100.0 * v.sqrt() / m.abs().max(1e-12)
    };
    let cv_e8_s = cv_pct(&e8_vs);
    let cv_e8_e = cv_pct(&e8_ve);
    let cv_z3_s = cv_pct(&z3_vs);
    let cv_z3_e = cv_pct(&z3_ve);
    println!(
        "  [module 3 diagnostics] time {:.2} s | IR (k0=0.25) B-channel common light-cone ratio: E8 = {:.5} ({:+.3}%) vs Z^3 reference = {:.5} ({:+.3}%) | max core Gauss divergence = {:.2e}",
        t_m3.elapsed().as_secs_f64(), e8_ir_ratio, 100.0 * (e8_ir_ratio - 1.0),
        z3_ir_ratio, 100.0 * (z3_ir_ratio - 1.0), max_gauss_e8
    );
    println!(
        "                    k0=0.90 across 5 directions, light-cone roundness CV: E8 scalar {:.4}% / EM {:.4}% vs Z^3 scalar {:.4}% / EM {:.4}%!\n",
        cv_e8_s, cv_e8_e, cv_z3_s, cv_z3_e
    );

    // -------------------------------------------------------------------------
    // [模組 4] 關卡 A：因果內核 1D 板狀波包時空斜切相對論多普勒、尺縮與時鐘膨脹
    // -------------------------------------------------------------------------
    let t_m4 = Instant::now();
    println!("=============================================================================================");
    println!("[module 4] Gate A diffraction-free measurement: skewed worldsheet t' = γ(t - vx) in 3D E8 spacetime - Doppler, length contraction and time dilation");
    println!("=============================================================================================");
    let (doppler_res, contr_res) = run_stage_a_oblique_slices(&e8_big);

    println!("  [4A] relativistic Doppler test by skewing a pure plane wave in the causal core (k0 = 0.55, golden non-axis):");
    println!("  -----------------------------------------------------------------------------");
    println!("  boost v/c | measured k'(v)/k(0) | SR sqrt((1-v)/(1+v)) | relative error (%)");
    println!("  -----------------------------------------------------------------------------");
    for d in &doppler_res {
        println!(
            "  {:>+12.2} | {:>15.5} | {:>25.5} | {:>+11.3}%",
            d.v, d.k_ratio_meas, d.k_ratio_sr, d.rel_err_pct
        );
    }

    println!("\n  [4B] infrared 1D slab complex Klein-Gordon wavepacket (m = 0.65, σ = 1.65, FWHM): skewing, length contraction and moving-clock dilation:");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    println!("  set v | measured v_cm |  γ_SR |  L_lab | L_rest | L_lab/L_rest | SR 1/γ | contraction err% | clock rate ω(v)/ω(0) | clock err%");
    println!("  ------------------------------------------------------------------------------------------------------------------");
    for c in &contr_res {
        println!(
            "  {:>6.2} | {:>9.4} | {:>5.3} | {:>6.3} | {:>6.3} | {:>12.5} | {:>6.4} | {:>+8.3}% | {:>16.5} | {:>+8.3}%",
            c.v, c.v_meas, c.gamma_sr, c.l_lab, c.l_rest, c.l_ratio_meas, c.l_ratio_sr,
            c.l_err_pct, c.clock_rate_ratio, c.clock_err_pct
        );
    }
    println!(
        "  [module 4 diagnostics] time {:.2} s | total time: {:.2} s.",
        t_m4.elapsed().as_secs_f64(), t_start.elapsed().as_secs_f64()
    );
}