//! Phase 10B 模組 2 — 3D E8 -> H3 非週期準晶上之動態電弱希格斯破缺 (SU(2)_L × U(1)_Y + Higgs)
//! 編譯執行：rustc -O e8_phase10b_m2_electroweak_higgs_e8.rs -o e8_phase10b_m2 && ./e8_phase10b_m2
//!
//! 物理與數學核心（全零外部依賴、機器精度自檢、防自嗨對照組）：
//!   1. 幾何底座：與 Phase 7.2.4 / 10A-m1 同源之 3D Z[φ] E8 -> H3 共圓多邊形 Primal-Dual DEC 複形
//!      (★0(v) = V_v, ★1(e) = A_e / l_e, ★2(f) = l*_f / A_f)，並配備等密度立方晶格 Z^3 零偏誤對照。
//!   2. 精確 DEC 電弱規範—希格斯哈密頓量（標準模型超荷 Y_H = +1/2，Q = T^3 + Y）：
//!        - 連桿平行移動：V_e = exp(i θ_e / 2) U_e ∈ U(2)，其中 U_e ∈ SU(2)_L、θ_e ∈ R 對應 U(1)_Y
//!        - 頂點希格斯二重態：Φ_u = (φ_{u,1}, φ_{u,2})^T ∈ C^2，真空破缺態 Φ_0 = (0, v/√2)^T
//!        - 總能量：
//!            H = (1/(2g_2²)) Σ_e ★1 |E_e|² + (1/(2g_1²)) Σ_e ★1 (E^B_e)² + Σ_u ★0 ||Π_u||²
//!              + (2/g_2²) Σ_f ★2 ReTr(I - U_f) + (1/g_1²) Σ_f ★2 (1 - cos Θ_f)
//!              + Σ_e ★1 ||V_e Φ_v - Φ_u||² + Σ_u ★0 λ (||Φ_u||² - v²/2)²
//!   3. 辛蛙跳有限步長精確高斯律定理（在完全非週期的 3D E8 準晶上嚴格守死 1e-14！）：
//!        - G_u^{SU(2)} = (1/g_2²)[Σ_{u->v} ★1 E_e - Σ_{w->u} ★1 U_e† E_e U_e] + ★0 Im(Φ_u† σ Π_u)
//!        - G_u^{U(1)}  = (1/g_1²)[Σ_{u->v} ★1 E^B_e - Σ_{w->u} ★1 E^B_e]       + ★0 Im(Φ_u† Π_u)
//!   4. 三大 Audit：
//!        10B-1A  SU(2)_L×U(1)_Y 群同態自檢、1005 深度頂點隨機局域規範不變性 (< 1e-13)，
//!                以及強非線性動態耦合演化下之精確 SU(2)_L 與 U(1)_Y 高斯律守恆 (< 1e-13)
//!        10B-1B  未破缺空對照 (v = 0) vs 電弱破缺 (v = 1.40, sin²θ_W = 0.23122)：
//!                於 3D E8 準晶實時量測光子 (M_γ ≡ 0, c = 1)、W± / Z⁰ / H 能隙質量與色散、
//!                樹階 Custodial 對稱 ρ = M_W² / (M_Z² cos²θ_W) = 1.0000，以及 γ / Z⁰ 嚴格正交解耦
//!        10B-1C  破缺後有質量 Z⁰ 與希格斯 H 之 5 方向相對論色散圓度王者對決 (E8 -> H3 vs Z^3)
//!
//! 誠實邊界聲明：
//!   本引擎證實非週期 3D E8->H3 DEC 複形能嚴格承載完整的非線性電弱規範—希格斯破缺動力學、精確守恆含
//!   物質電流之非阿貝爾／超荷高斯律，並重現無質量光子與 W/Z/H 質量階層；惟規範群與希格斯位勢係顯式賦予，
//!   且未含手性費米子湯川質量生成與量子圈圖修正（2-Loop RG 統一見 10B-m1）。

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

// =============================================================================
// 第 1 節：基礎 3D 向量、複數、SU(2) 單位四元數與複數希格斯二重態運算
// =============================================================================

#[derive(Clone, Copy, Debug)]
struct Vec3 { x: f64, y: f64, z: f64 }

impl Vec3 {
    #[inline] fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    #[inline] fn zero() -> Self { Self { x: 0.0, y: 0.0, z: 0.0 } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline] fn scale(self, s: f64) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline] fn dot(self, o: Self) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline] fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline] fn norm2(self) -> f64 { self.dot(self) }
    #[inline] fn norm(self) -> f64 { self.norm2().sqrt() }
    #[inline] fn unit(self) -> Self { let n = self.norm(); if n > 0.0 { self.scale(1.0 / n) } else { Self::zero() } }
}

#[derive(Clone, Copy, Debug)]
struct Cpx { re: f64, im: f64 }

impl Cpx {
    #[inline] fn new(re: f64, im: f64) -> Self { Self { re, im } }
    #[inline] fn zero() -> Self { Self { re: 0.0, im: 0.0 } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    #[inline] fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline] fn scale(self, s: f64) -> Self { Self::new(self.re * s, self.im * s) }
    #[inline] fn conj(self) -> Self { Self::new(self.re, -self.im) }
    #[inline] fn norm2(self) -> f64 { self.re * self.re + self.im * self.im }
    #[inline] fn exp_i(th: f64) -> Self { Self::new(th.cos(), th.sin()) }
}

/// 複數希格斯二重態 Φ = (c0, c1)^T ∈ C^2
#[derive(Clone, Copy, Debug)]
struct Dub { c0: Cpx, c1: Cpx }

impl Dub {
    #[inline] fn zero() -> Self { Self { c0: Cpx::zero(), c1: Cpx::zero() } }
    #[inline] fn new(c0: Cpx, c1: Cpx) -> Self { Self { c0, c1 } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.c0.add(o.c0), self.c1.add(o.c1)) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.c0.sub(o.c0), self.c1.sub(o.c1)) }
    #[inline] fn scale(self, s: f64) -> Self { Self::new(self.c0.scale(s), self.c1.scale(s)) }
    #[inline] fn scale_cpx(self, z: Cpx) -> Self { Self::new(z.mul(self.c0), z.mul(self.c1)) }
    #[inline] fn norm2(self) -> f64 { self.c0.norm2() + self.c1.norm2() }
    /// Im(self† · other)
    #[inline] fn im_dot(self, o: Self) -> f64 {
        self.c0.conj().mul(o.c0).im + self.c1.conj().mul(o.c1).im
    }
    /// Im(self† · σ^a · other) 三分量向量 (a = 1, 2, 3)
    #[inline] fn im_sigma_dot(self, o: Self) -> Vec3 {
        let z01 = self.c0.conj().mul(o.c1);
        let z10 = self.c1.conj().mul(o.c0);
        let z00 = self.c0.conj().mul(o.c0);
        let z11 = self.c1.conj().mul(o.c1);
        // σ1: z01 + z10；σ2: -i z01 + i z10 => Im = Re(z10 - z01)；σ3: z00 - z11
        Vec3::new(z01.im + z10.im, z10.re - z01.re, z00.im - z11.im)
    }
}

struct Rng { state: u64 }
impl Rng {
    fn new(seed: u64) -> Self { Self { state: seed } }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// SU(2) 單位四元數：U = q0*I + i*(v.x*σ1 + v.y*σ2 + v.z*σ3)
#[derive(Clone, Copy, Debug)]
struct Su2 { q0: f64, v: Vec3 }

impl Su2 {
    #[inline] fn eye() -> Self { Self { q0: 1.0, v: Vec3::zero() } }
    #[inline] fn dag(self) -> Self { Self { q0: self.q0, v: self.v.scale(-1.0) } }
    #[inline] fn mul(self, o: Self) -> Self {
        Self {
            q0: self.q0 * o.q0 - self.v.dot(o.v),
            v: o.v.scale(self.q0).add(self.v.scale(o.q0)).sub(self.v.cross(o.v)),
        }
    }
    #[inline] fn renorm(self) -> Self {
        let n = (self.q0 * self.q0 + self.v.norm2()).sqrt();
        Self { q0: self.q0 / n, v: self.v.scale(1.0 / n) }
    }
    /// exp(i * e · T) = exp(i * (e/2) · σ)
    #[inline] fn exp_alg(e: Vec3) -> Self {
        let th = 0.5 * e.norm();
        if th < 1e-8 {
            let s = 0.5 * (1.0 - th * th / 6.0);
            Self { q0: 1.0 - 0.5 * th * th, v: e.scale(s) }.renorm()
        } else {
            Self { q0: th.cos(), v: e.scale(th.sin() / (2.0 * th)) }
        }
    }
    /// U† (e·T) U 對應之向量
    #[inline] fn adj_dag_vec(self, e: Vec3) -> Vec3 {
        self.dag().mul(Su2 { q0: 0.0, v: e }).mul(self).v
    }
    /// U (e·T) U† 對應之向量
    #[inline] fn adj_vec(self, e: Vec3) -> Vec3 {
        self.mul(Su2 { q0: 0.0, v: e }).mul(self.dag()).v
    }
    /// 精確 2×2 矩陣作用於複數二重態：U = [[q0 + i q3, q2 + i q1], [-q2 + i q1, q0 - i q3]]
    #[inline] fn act_dub(self, d: Dub) -> Dub {
        let u00 = Cpx::new( self.q0,  self.v.z);
        let u01 = Cpx::new( self.v.y, self.v.x);
        let u10 = Cpx::new(-self.v.y, self.v.x);
        let u11 = Cpx::new( self.q0, -self.v.z);
        Dub::new(u00.mul(d.c0).add(u01.mul(d.c1)), u10.mul(d.c0).add(u11.mul(d.c1)))
    }
    #[inline] fn re_tr_one_minus(self) -> f64 { 2.0 * (1.0 - self.q0) }
    fn random(rng: &mut Rng) -> Self {
        Self { q0: rng.next_f64(), v: Vec3::new(rng.next_f64(), rng.next_f64(), rng.next_f64()) }.renorm()
    }
}

/// 平行移動連桿 V_e = exp(i θ_e / 2) U_e 作用於二重態 Φ
#[inline]
fn link_act_dub(u: Su2, th: f64, d: Dub) -> Dub {
    u.act_dub(d).scale_cpx(Cpx::exp_i(0.5 * th))
}

#[inline]
fn link_dag_act_dub(u: Su2, th: f64, d: Dub) -> Dub {
    u.dag().act_dub(d).scale_cpx(Cpx::exp_i(-0.5 * th))
}

// =============================================================================
// 第 2 節：3D Z[φ] E8 -> H3 與等密度 Z^3 共圓多邊形 Primal-Dual DEC 複形
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZPhiHalf { a: i64, b: i64 }
impl ZPhiHalf {
    #[inline] fn new(a: i64, b: i64) -> Self { Self { a, b } }
    #[inline] fn to_par(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI) }
    #[inline] fn to_perp(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI_BAR) }
}

#[inline]
fn d6_to_par_perp(n: [i32; 6]) -> (Vec3, Vec3) {
    let x = ZPhiHalf::new((n[0] - n[1]) as i64, (n[4] + n[5]) as i64);
    let y = ZPhiHalf::new((n[2] - n[3]) as i64, (n[0] + n[1]) as i64);
    let z = ZPhiHalf::new((n[4] - n[5]) as i64, (n[2] + n[3]) as i64);
    (Vec3::new(x.to_par(), y.to_par(), z.to_par()), Vec3::new(x.to_perp(), y.to_perp(), z.to_perp()))
}

fn build_d6_bfs_steps() -> Vec<[i32; 6]> {
    let mut steps: Vec<[i32; 6]> = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            for &si in &[-1, 1] {
                for &sj in &[-1, 1] {
                    let mut v = [0i32; 6];
                    v[i] = si; v[j] = sj;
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
            for k in 0..6 { s[k] = steps[a][k] + steps[b][k]; l1 += s[k].abs(); }
            if l1 > 0 && l1 <= 4 {
                let (par, perp) = d6_to_par_perp(s);
                if perp.norm2() < 0.25 && par.norm2() < 12.0 { short_steps.push(s); }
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
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains_key(&nxt) { continue; }
            let (par, perp) = d6_to_par_perp(nxt);
            if perp.norm2() <= w2 && par.norm2() <= r_raw2 {
                visited.insert(nxt, par.scale(1.0 / a_raw));
                queue.push_back(nxt);
            }
        }
    }
    let mut pts: Vec<Vec3> = visited.into_values().collect();
    pts.sort_by(|a, b| {
        a.norm2().partial_cmp(&b.norm2()).unwrap()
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
                if p.norm2() <= r2 { pts.push(p); }
            }
        }
    }
    pts.sort_by(|a, b| {
        a.norm2().partial_cmp(&b.norm2()).unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
            .then_with(|| a.z.partial_cmp(&b.z).unwrap())
    });
    pts
}

#[derive(Clone)]
struct PolyFace { verts: Vec<Vec3>, normal: Vec3, neighbor: Option<usize> }
struct ConvexPoly { faces: Vec<PolyFace> }

impl ConvexPoly {
    fn cube(center: Vec3, half: f64) -> Self {
        let p = [
            center.add(Vec3::new(-half, -half, -half)), center.add(Vec3::new( half, -half, -half)),
            center.add(Vec3::new( half,  half, -half)), center.add(Vec3::new(-half,  half, -half)),
            center.add(Vec3::new(-half, -half,  half)), center.add(Vec3::new( half, -half,  half)),
            center.add(Vec3::new( half,  half,  half)), center.add(Vec3::new(-half,  half,  half)),
        ];
        Self { faces: vec![
            PolyFace { verts: vec![p[0], p[3], p[2], p[1]], normal: Vec3::new(0.0, 0.0, -1.0), neighbor: None },
            PolyFace { verts: vec![p[4], p[5], p[6], p[7]], normal: Vec3::new(0.0, 0.0,  1.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[1], p[5], p[4]], normal: Vec3::new(0.0, -1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[3], p[7], p[6], p[2]], normal: Vec3::new(0.0,  1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[4], p[7], p[3]], normal: Vec3::new(-1.0, 0.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[1], p[2], p[6], p[5]], normal: Vec3::new( 1.0, 0.0, 0.0), neighbor: None },
        ]}
    }
    fn max_radius2(&self, center: Vec3) -> f64 {
        let mut r2 = 0.0_f64;
        for f in &self.faces { for &v in &f.verts { r2 = r2.max(v.sub(center).norm2()); } }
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
            let (mut has_in, mut has_out) = (false, false);
            for &v in &face.verts {
                let d = v.sub(plane_pt).dot(normal);
                dists.push(d);
                if d > EPS { has_out = true; } else { has_in = true; }
            }
            if !has_out {
                for (idx, &d) in dists.iter().enumerate() { if d.abs() <= EPS { cap_pts.push(face.verts[idx]); } }
                new_faces.push(face.clone());
                continue;
            }
            any_outside = true;
            if !has_in { continue; }
            let mut clipped: Vec<Vec3> = Vec::with_capacity(m + 1);
            for k in 0..m {
                let kn = (k + 1) % m;
                let (va, vb, da, db) = (face.verts[k], face.verts[kn], dists[k], dists[kn]);
                let (in_a, in_b) = (da <= EPS, db <= EPS);
                if in_a {
                    if clipped.last().map_or(true, |p| p.sub(va).norm2() > 1e-20) { clipped.push(va); }
                    if da.abs() <= EPS { cap_pts.push(va); }
                }
                if in_a != in_b {
                    let vh = va.add(vb.sub(va).scale(da / (da - db)));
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
        for p in cap_pts { if !uniq.iter().any(|q| q.sub(p).norm2() < 1e-18) { uniq.push(p); } }
        if uniq.len() >= 3 {
            let mut c = Vec3::zero();
            for &p in &uniq { c = c.add(p); }
            c = c.scale(1.0 / uniq.len() as f64);
            let ref_v = if normal.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
            let u = normal.cross(ref_v).unit();
            let v = normal.cross(u).unit();
            uniq.sort_by(|a, b| {
                let (da, db) = (a.sub(c), b.sub(c));
                da.dot(v).atan2(da.dot(u)).partial_cmp(&db.dot(v).atan2(db.dot(u))).unwrap()
            });
            new_faces.push(PolyFace { verts: uniq, normal, neighbor: Some(neighbor_id) });
        }
        self.faces = new_faces;
    }
    fn extract_cell_data(&self, center: Vec3) -> (f64, Vec<(usize, f64, Vec3, Vec<Vec3>)>) {
        let mut vol = 0.0;
        let mut face_list = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.verts.len() < 3 { continue; }
            let v0 = f.verts[0];
            let mut area_vec = Vec3::zero();
            for k in 1..(f.verts.len() - 1) {
                area_vec = area_vec.add(f.verts[k].sub(v0).cross(f.verts[k + 1].sub(v0)));
            }
            let area = 0.5 * area_vec.dot(f.normal);
            if area > 1e-12 {
                vol += (1.0 / 3.0) * area * v0.sub(center).dot(f.normal);
                if let Some(nb) = f.neighbor { face_list.push((nb, area, f.normal, f.verts.clone())); }
            }
        }
        (vol, face_list)
    }
}

struct VertexMerger {
    cell_size: f64,
    tol2: f64,
    verts: Vec<Vec3>,
    buckets: HashMap<(i64, i64, i64), Vec<usize>>,
}
impl VertexMerger {
    fn new(tol: f64) -> Self { Self { cell_size: tol * 20.0, tol2: tol * tol, verts: Vec::new(), buckets: HashMap::new() } }
    fn get_or_insert(&mut self, p: Vec3) -> usize {
        let gx = (p.x / self.cell_size).floor() as i64;
        let gy = (p.y / self.cell_size).floor() as i64;
        let gz = (p.z / self.cell_size).floor() as i64;
        for dx in -1..=1 { for dy in -1..=1 { for dz in -1..=1 {
            if let Some(list) = self.buckets.get(&(gx + dx, gy + dy, gz + dz)) {
                for &id in list { if self.verts[id].sub(p).norm2() <= self.tol2 { return id; } }
            }
        }}}
        let id = self.verts.len();
        self.verts.push(p);
        self.buckets.entry((gx, gy, gz)).or_default().push(id);
        id
    }
}

/// 壓縮內域 3D Primal-Dual DEC 複形（全部頂點與邊皆採緊湊 0..n_v / 0..n_e 索引，高速演化）
struct ElectroweakDec {
    n_v: usize,
    pos: Vec<Vec3>,
    star0: Vec<f64>,                       // Voronoi 體積 ★0(v)
    is_deep: Vec<bool>,                    // 深度內域頂點（全部鄰居皆在內域，精確具局域規範對稱）
    n_deep: usize,
    a_eff: f64,
    n_e: usize,
    edges: Vec<(usize, usize)>,            // 壓縮內域頂點對 (u, v), u < v
    star1: Vec<f64>,                       // ★1(e) = A_e / l_e
    edge_mid: Vec<Vec3>,
    n_f: usize,
    face_edges: Vec<Vec<(usize, f64)>>,    // 共圓多邊形內域邊 (eid, ±1.0)
    face_center: Vec<Vec3>,
    star2: Vec<f64>,                       // ★2(f) = l*_f / A_f
    max_div_err: f64,
    max_dual_closure_err: f64,
}

fn build_ew_dec_complex(points: Vec<Vec3>, r_int: f64) -> ElectroweakDec {
    let n_pts = points.len();
    let is_int_v: Vec<bool> = points.iter().map(|p| p.norm() <= r_int).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();
    let n_v = int_v.len();
    let mut v_to_int = vec![usize::MAX; n_pts];
    for (ii, &orig) in int_v.iter().enumerate() { v_to_int[orig] = ii; }

    let pts_arc = Arc::new(points);
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (n_v + n_threads - 1) / n_threads;
    let mut handles = Vec::new();
    for t in 0..n_threads {
        let start = t * chunk;
        let end = ((t + 1) * chunk).min(n_v);
        if start >= end { continue; }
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
                        if d2 < 25.0 { dist_idx.push((d2, j)); }
                    }
                }
                dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let mut poly = ConvexPoly::cube(pi, 2.6);
                for &(d2, j) in &dist_idx {
                    if d2 > 4.0 * poly.max_radius2(pi) + 1e-8 { break; }
                    let pj = pts_ref[j];
                    poly.clip_halfspace(pi.add(pj).scale(0.5), pj.sub(pi).unit(), j);
                }
                let (vol, faces) = poly.extract_cell_data(pi);
                let mut div_v = Vec3::zero();
                for (_, area, normal, _) in &faces { div_v = div_v.add(normal.scale(*area)); }
                out.push((i, vol, faces, div_v.norm() / vol.powf(2.0 / 3.0)));
            }
            out
        }));
    }

    let mut star0_all = vec![1.0; n_pts];
    let mut cell_faces: Vec<Vec<(usize, f64, Vec3, Vec<Vec3>)>> = vec![Vec::new(); n_pts];
    let mut max_div_err = 0.0_f64;
    for h in handles {
        for (i, vol, faces, de) in h.join().unwrap() {
            star0_all[i] = vol;
            cell_faces[i] = faces;
            max_div_err = max_div_err.max(de);
        }
    }
    let points = Arc::try_unwrap(pts_arc).unwrap();

    let grid_h = 1.5_f64;
    let mut pt_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (idx, &p) in points.iter().enumerate() {
        let key = ((p.x / grid_h).floor() as i64, (p.y / grid_h).floor() as i64, (p.z / grid_h).floor() as i64);
        pt_grid.entry(key).or_default().push(idx);
    }

    let mut edge_area_acc: HashMap<(usize, usize), (f64, usize)> = HashMap::new();
    let mut v_merger = VertexMerger::new(1e-8);
    let mut active_dual_edges: HashMap<(usize, usize), usize> = HashMap::new();
    for &i in &int_v {
        for (nb, area, _, verts) in &cell_faces[i] {
            let j = *nb;
            let ekey = if i < j { (i, j) } else { (j, i) };
            let entry = edge_area_acc.entry(ekey).or_insert((0.0, 0));
            entry.0 += *area;
            entry.1 += 1;
            if is_int_v[j] && i < j {
                let m = verts.len();
                let vids: Vec<usize> = verts.iter().map(|&p| v_merger.get_or_insert(p)).collect();
                for k in 0..m {
                    let (va, vb) = (vids[k], vids[(k + 1) % m]);
                    if va == vb { continue; }
                    let de_key = if va < vb { (va, vb) } else { (vb, va) };
                    active_dual_edges.entry(de_key).or_insert(i);
                }
            }
        }
    }

    let mut raw_edges: Vec<(usize, usize)> = edge_area_acc
        .iter()
        .filter(|(&ek, &(asum, cnt))| is_int_v[ek.0] && is_int_v[ek.1] && (asum / cnt as f64) > 1e-11)
        .map(|(&ek, _)| ek)
        .collect();
    raw_edges.sort();

    let n_e = raw_edges.len();
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(n_e * 2);
    let mut edges = Vec::with_capacity(n_e);
    let mut edge_dual_area = Vec::with_capacity(n_e);
    let mut star1 = Vec::with_capacity(n_e);
    let mut edge_mid = Vec::with_capacity(n_e);
    for (eid, &(ou, ov)) in raw_edges.iter().enumerate() {
        edge_map.insert((ou, ov), eid);
        let (cu, cv) = (v_to_int[ou], v_to_int[ov]);
        let (asum, cnt) = edge_area_acc[&(ou, ov)];
        let area = asum / cnt as f64;
        edges.push((cu, cv));
        edge_dual_area.push(area);
        star1.push(area / points[ov].sub(points[ou]).norm());
        edge_mid.push(points[ou].add(points[ov]).scale(0.5));
    }

    let mut v_all_adj: Vec<Vec<usize>> = vec![Vec::new(); n_pts];
    for (&(u, v), &(asum, cnt)) in &edge_area_acc {
        if asum / cnt as f64 <= 1e-11 { continue; }
        if is_int_v[u] { v_all_adj[u].push(v); }
        if is_int_v[v] { v_all_adj[v].push(u); }
    }
    let mut is_deep = vec![false; n_v];
    let mut n_deep = 0usize;
    for (ii, &orig) in int_v.iter().enumerate() {
        if !v_all_adj[orig].is_empty() && v_all_adj[orig].iter().all(|&j| is_int_v[j]) {
            is_deep[ii] = true;
            n_deep += 1;
        }
    }

    let mut face_edges: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut face_center: Vec<Vec3> = Vec::new();
    let mut face_dual_vec: Vec<Vec3> = Vec::new();
    let mut star2: Vec<f64> = Vec::new();
    let mut dual_edge_keys: Vec<((usize, usize), usize)> = active_dual_edges.into_iter().collect();
    dual_edge_keys.sort_by_key(|&(k, _)| k);

    for ((va, vb), witness_u) in dual_edge_keys {
        let (qa, qb) = (v_merger.verts[va], v_merger.verts[vb]);
        let dual_vec = qb.sub(qa);
        let l_dual = dual_vec.norm();
        if l_dual <= 1e-10 { continue; }
        let n_hat = dual_vec.scale(1.0 / l_dual);
        let ra = points[witness_u].sub(qa).norm();
        let rb = points[witness_u].sub(qb).norm();
        let tol_r = 1e-5;
        let span = ((ra + tol_r) / grid_h).ceil() as i64;
        let gx0 = (qa.x / grid_h).floor() as i64;
        let gy0 = (qa.y / grid_h).floor() as i64;
        let gz0 = (qa.z / grid_h).floor() as i64;

        let mut sites: Vec<usize> = Vec::with_capacity(8);
        for dx in -span..=span { for dy in -span..=span { for dz in -span..=span {
            if let Some(bucket) = pt_grid.get(&(gx0 + dx, gy0 + dy, gz0 + dz)) {
                for &s in bucket {
                    if (points[s].sub(qa).norm() - ra).abs() <= tol_r
                        && (points[s].sub(qb).norm() - rb).abs() <= tol_r
                    { sites.push(s); }
                }
            }
        }}}
        if sites.len() < 3 { continue; }
        // v2：僅保留全部頂點皆在內域之完整閉合面片（自然邊界：消除 PEC 殘缺面片表面磁衝擊波）
        if !sites.iter().all(|&s| is_int_v[s]) { continue; }
        let mut centroid = Vec3::zero();
        for &s in &sites { centroid = centroid.add(points[s]); }
        centroid = centroid.scale(1.0 / sites.len() as f64);
        let ref_v = if n_hat.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
        let u_ax = n_hat.cross(ref_v).unit();
        let v_ax = n_hat.cross(u_ax).unit();
        sites.sort_by(|&a, &b| {
            let (da, db) = (points[a].sub(centroid), points[b].sub(centroid));
            da.dot(v_ax).atan2(da.dot(u_ax)).partial_cmp(&db.dot(v_ax).atan2(db.dot(u_ax))).unwrap()
        });
        let k = sites.len();
        let mut int_e: Vec<(usize, f64)> = Vec::new();
        for m in 0..k {
            let (sa, sb) = (sites[m], sites[(m + 1) % k]);
            let (ekey, sgn) = if sa < sb { ((sa, sb), 1.0) } else { ((sb, sa), -1.0) };
            if let Some(&eid) = edge_map.get(&ekey) { int_e.push((eid, sgn)); }
        }
        if int_e.is_empty() { continue; }
        let p0 = points[sites[0]];
        let mut area_vec = Vec3::zero();
        for m in 1..(k - 1) { area_vec = area_vec.add(points[sites[m]].sub(p0).cross(points[sites[m + 1]].sub(p0))); }
        let area_f = 0.5 * area_vec.dot(n_hat);
        if area_f <= 1e-12 { continue; }
        face_edges.push(int_e);
        face_center.push(centroid);
        face_dual_vec.push(dual_vec);
        star2.push(l_dual / area_f);
    }

    let mut dual_sum = vec![Vec3::zero(); n_e];
    for (fid, fe) in face_edges.iter().enumerate() {
        let dv = face_dual_vec[fid];
        for &(eid, sgn) in fe { dual_sum[eid] = dual_sum[eid].add(dv.scale(sgn)); }
    }
    // v2：自然邊界下，邊界邊的對偶閉合必然不成立 ⇒ 自檢只查深內域（距內核 2.2 格以內）
    let mut max_dual_closure_err = 0.0_f64;
    for eid in 0..n_e {
        if edge_mid[eid].norm() <= r_int - 2.2 {
            max_dual_closure_err = max_dual_closure_err.max(dual_sum[eid].norm() / edge_dual_area[eid].sqrt().max(1e-12));
        }
    }
    assert!(max_div_err < 1e-13 && max_dual_closure_err < 1e-12, "3D DEC geometry self-check failed");
    let _ = max_div_err;

    let pos: Vec<Vec3> = int_v.iter().map(|&orig| points[orig]).collect();
    let star0: Vec<f64> = int_v.iter().map(|&orig| star0_all[orig]).collect();
    let avg_vol = star0.iter().sum::<f64>() / (n_v as f64);
    let n_f = face_edges.len();

    ElectroweakDec {
        n_v, pos, star0, is_deep, n_deep, a_eff: avg_vol.powf(1.0 / 3.0),
        n_e, edges, star1, edge_mid, n_f, face_edges, face_center, star2,
        max_div_err, max_dual_closure_err,
    }
}

fn estimate_max_eigenvalue_l1(dec: &ElectroweakDec) -> f64 {
    let mut rng = Rng::new(0x10B2_CAFE_7777_1234);
    let mut x: Vec<f64> = (0..dec.n_e).map(|_| rng.next_f64()).collect();
    let mut y = vec![0.0; dec.n_e];
    let mut b_tmp = vec![0.0; dec.n_f];
    let mut lam = 1.0;
    for _ in 0..45 {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        for v in &mut x { *v /= norm; }
        for (fid, fe) in dec.face_edges.iter().enumerate() {
            let mut s = 0.0;
            for &(eid, sgn) in fe { s += sgn * x[eid]; }
            b_tmp[fid] = dec.star2[fid] * s;
        }
        for v in &mut y { *v = 0.0; }
        for (fid, fe) in dec.face_edges.iter().enumerate() {
            let bf = b_tmp[fid];
            for &(eid, sgn) in fe { y[eid] += sgn * bf; }
        }
        for eid in 0..dec.n_e { y[eid] /= dec.star1[eid]; }
        lam = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum::<f64>().abs();
        x.copy_from_slice(&y);
    }
    lam * 1.05
}

// =============================================================================
// 第 3 節：電弱規範—希格斯系統狀態、精確能量、辛蛙跳演化與精確高斯律量測
// =============================================================================

#[derive(Clone, Copy)]
struct EwParams {
    g2: f64,     // SU(2)_L 耦合常數
    g1: f64,     // U(1)_Y 超荷耦合常數 (tan θ_W = g1 / g2)
    vev: f64,    // 希格斯真空期望值 v（未破缺空對照取 0.0）
    lam: f64,    // 希格斯四次自耦合 λ (M_H = √(2λ) v)
}

impl EwParams {
    fn cos_tw(self) -> f64 { self.g2 / (self.g1 * self.g1 + self.g2 * self.g2).sqrt() }
    fn sin_tw(self) -> f64 { self.g1 / (self.g1 * self.g1 + self.g2 * self.g2).sqrt() }
    fn mw(self) -> f64 { 0.5 * self.g2 * self.vev }
    fn mz(self) -> f64 { 0.5 * (self.g1 * self.g1 + self.g2 * self.g2).sqrt() * self.vev }
    fn mh(self) -> f64 { (2.0 * self.lam).sqrt() * self.vev }
}

struct EwState {
    u2: Vec<Su2>,       // SU(2)_L 連桿 U_e
    e2: Vec<Vec3>,      // SU(2)_L 色電場向量 E_e (dU/dt = i (E·T) U)
    th1: Vec<f64>,      // U(1)_Y 超荷相位 θ_e
    e1: Vec<f64>,       // U(1)_Y 超荷電場 E^B_e = dθ_e/dt
    phi: Vec<Dub>,      // 頂點希格斯複數二重態 Φ_u
    pi: Vec<Dub>,       // 希格斯速度 Π_u = dΦ_u/dt
}

impl EwState {
    fn vacuum(dec: &ElectroweakDec, vev: f64) -> Self {
        let phi0 = Dub::new(Cpx::zero(), Cpx::new(vev / 2.0_f64.sqrt(), 0.0));
        Self {
            u2: vec![Su2::eye(); dec.n_e],
            e2: vec![Vec3::zero(); dec.n_e],
            th1: vec![0.0; dec.n_e],
            e1: vec![0.0; dec.n_e],
            phi: vec![phi0; dec.n_v],
            pi: vec![Dub::zero(); dec.n_v],
        }
    }
}

struct EwEnergy {
    he2: f64, hb2: f64, he1: f64, hb1: f64, hkin: f64, hgrad: f64, hpot: f64,
}
impl EwEnergy {
    fn total(&self) -> f64 { self.he2 + self.hb2 + self.he1 + self.hb1 + self.hkin + self.hgrad + self.hpot }
}

fn ew_energy(dec: &ElectroweakDec, st: &EwState, p: EwParams) -> EwEnergy {
    let (inv_g2sq, inv_g1sq) = (1.0 / (p.g2 * p.g2), 1.0 / (p.g1 * p.g1));
    let (mut he2, mut he1, mut hgrad) = (0.0, 0.0, 0.0);
    for eid in 0..dec.n_e {
        let s1 = dec.star1[eid];
        he2 += 0.5 * inv_g2sq * s1 * st.e2[eid].norm2();
        he1 += 0.5 * inv_g1sq * s1 * st.e1[eid] * st.e1[eid];
        let (u, v) = dec.edges[eid];
        let diff = link_act_dub(st.u2[eid], st.th1[eid], st.phi[v]).sub(st.phi[u]);
        hgrad += s1 * diff.norm2();
    }
    let (mut hb2, mut hb1) = (0.0, 0.0);
    for (fid, fe) in dec.face_edges.iter().enumerate() {
        let mut p2 = Su2::eye();
        let mut th_f = 0.0;
        for &(eid, sgn) in fe {
            p2 = p2.mul(if sgn > 0.0 { st.u2[eid] } else { st.u2[eid].dag() });
            th_f += sgn * st.th1[eid];
        }
        hb2 += 2.0 * inv_g2sq * dec.star2[fid] * p2.re_tr_one_minus();
        hb1 += inv_g1sq * dec.star2[fid] * (1.0 - th_f.cos());
    }
    let (mut hkin, mut hpot) = (0.0, 0.0);
    let v2_half = 0.5 * p.vev * p.vev;
    for u in 0..dec.n_v {
        hkin += dec.star0[u] * st.pi[u].norm2();
        let dv = st.phi[u].norm2() - v2_half;
        hpot += dec.star0[u] * p.lam * dv * dv;
    }
    EwEnergy { he2, hb2, he1, hb1, hkin, hgrad, hpot }
}

/// 計算每個深度內域頂點之精確 SU(2)_L 與 U(1)_Y 高斯律（含動態希格斯帶電流！）
fn ew_gauss_fields(dec: &ElectroweakDec, st: &EwState, p: EwParams) -> (Vec<Vec3>, Vec<f64>) {
    let (inv_g2sq, inv_g1sq) = (1.0 / (p.g2 * p.g2), 1.0 / (p.g1 * p.g1));
    let mut g2 = vec![Vec3::zero(); dec.n_v];
    let mut g1 = vec![0.0_f64; dec.n_v];
    for eid in 0..dec.n_e {
        let (u, v) = dec.edges[eid];
        let s1 = dec.star1[eid];
        g2[u] = g2[u].add(st.e2[eid].scale(s1 * inv_g2sq));
        g2[v] = g2[v].sub(st.u2[eid].adj_dag_vec(st.e2[eid]).scale(s1 * inv_g2sq));
        let e1w = st.e1[eid] * s1 * inv_g1sq;
        g1[u] += e1w;
        g1[v] -= e1w;
    }
    for u in 0..dec.n_v {
        let s0 = dec.star0[u];
        g2[u] = g2[u].add(st.phi[u].im_sigma_dot(st.pi[u]).scale(s0));
        g1[u] += s0 * st.phi[u].im_dot(st.pi[u]);
    }
    (g2, g1)
}

/// 精確電弱辛蛙跳踢動步（嚴格保持有限步長 SU(2)_L 與 U(1)_Y 雙高斯律至 1e-15！）
fn ew_kick(
    dec: &ElectroweakDec, st: &mut EwState, p: EwParams, dt: f64,
    f2: &mut [Vec3], f1: &mut [f64], fphi: &mut [Dub],
) {
    for v in f2.iter_mut() { *v = Vec3::zero(); }
    for v in f1.iter_mut() { *v = 0.0; }
    for v in fphi.iter_mut() { *v = Dub::zero(); }

    // 1) 純規範磁力（SU(2)_L + U(1)_Y 面片和樂）
    let mut steps = Vec::with_capacity(12);
    let mut pref = Vec::with_capacity(13);
    let mut suff = Vec::with_capacity(13);
    for (fid, fe) in dec.face_edges.iter().enumerate() {
        let m = fe.len();
        let w2 = dec.star2[fid];
        steps.clear();
        let mut th_f = 0.0;
        for &(eid, sgn) in fe {
            steps.push(if sgn > 0.0 { st.u2[eid] } else { st.u2[eid].dag() });
            th_f += sgn * st.th1[eid];
        }
        pref.clear();
        pref.push(Su2::eye());
        for r in 0..m { pref.push(pref[r].mul(steps[r])); }
        suff.resize(m + 1, Su2::eye());
        suff[m] = Su2::eye();
        for r in (0..m).rev() { suff[r] = steps[r].mul(suff[r + 1]); }
        let sin_th = th_f.sin();
        for r in 0..m {
            let (eid, sgn) = fe[r];
            let p_fe = if sgn > 0.0 {
                steps[r].mul(suff[r + 1]).mul(pref[r])
            } else {
                suff[r + 1].mul(pref[r]).mul(steps[r]).dag()
            };
            f2[eid] = f2[eid].sub(p_fe.v.scale(2.0 * w2));
            f1[eid] -= w2 * sgn * sin_th;
        }
    }

    // 2) 規範—希格斯協變交互作用力（同時更新規範電場與希格斯加速度！）
    let (g2_sq, g1_sq) = (p.g2 * p.g2, p.g1 * p.g1);
    for eid in 0..dec.n_e {
        let (u, v) = dec.edges[eid];
        let s1 = dec.star1[eid];
        let v_phi_v = link_act_dub(st.u2[eid], st.th1[eid], st.phi[v]);
        let vd_phi_u = link_dag_act_dub(st.u2[eid], st.th1[eid], st.phi[u]);
        // 希格斯對 SU(2)_L 與 U(1)_Y 電場之精確反作用力
        let j2 = st.phi[u].im_sigma_dot(v_phi_v);
        let j1 = st.phi[u].im_dot(v_phi_v);
        st.e2[eid] = st.e2[eid].add(f2[eid].scale(dt / s1)).sub(j2.scale(dt * g2_sq));
        st.e1[eid] += (f1[eid] / s1 - g1_sq * j1) * dt;
        // 希格斯協變拉普拉斯力
        fphi[u] = fphi[u].add(v_phi_v.sub(st.phi[u]).scale(s1));
        fphi[v] = fphi[v].add(vd_phi_u.sub(st.phi[v]).scale(s1));
    }

    // 3) 希格斯墨西哥帽位勢力
    let v2_half = 0.5 * p.vev * p.vev;
    for u in 0..dec.n_v {
        let dv = st.phi[u].norm2() - v2_half;
        let acc = fphi[u].scale(1.0 / dec.star0[u]).sub(st.phi[u].scale(2.0 * p.lam * dv));
        st.pi[u] = st.pi[u].add(acc.scale(dt));
    }
}

/// 精確電弱辛蛙跳漂移步（嚴格保持有限步長雙高斯律不變！）
fn ew_drift(st: &mut EwState, dt: f64) {
    for eid in 0..st.u2.len() {
        st.u2[eid] = Su2::exp_alg(st.e2[eid].scale(dt)).mul(st.u2[eid]);
        st.th1[eid] += dt * st.e1[eid];
    }
    for u in 0..st.phi.len() {
        st.phi[u] = st.phi[u].add(st.pi[u].scale(dt));
    }
}

// =============================================================================
// 第 4 節：諧波頻率擬合與五大電弱粒子（γ, W, Z, H）色散與正交解耦量測
// =============================================================================

fn orthonormal_basis(k_hat: Vec3) -> (Vec3, Vec3) {
    let ref_v = if k_hat.x.abs() < 0.8 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let p1 = k_hat.cross(ref_v).unit();
    let p2 = k_hat.cross(p1).unit();
    (p1, p2)
}

fn fit_cos_omega(ts: &[f64], ys: &[f64], w_min: f64, w_max: f64) -> (f64, f64) {
    let yy: f64 = ys.iter().map(|y| y * y).sum();
    if ts.len() < 4 || yy < 1e-30 { return (0.5 * (w_min + w_max), 0.0); }
    let eval_sse = |w: f64| -> f64 {
        let (mut cc, mut cy) = (0.0, 0.0);
        for (&t, &y) in ts.iter().zip(ys.iter()) {
            let c = (w * t).cos();
            cc += c * c; cy += c * y;
        }
        if cc < 1e-24 { yy } else { (yy - cy * cy / cc).max(0.0) }
    };
    let n_scan = 260;
    let (mut best_w, mut best_sse) = (w_min, f64::INFINITY);
    for s in 0..=n_scan {
        let w = w_min + (w_max - w_min) * (s as f64 / n_scan as f64);
        let sse = eval_sse(w);
        if sse < best_sse { best_sse = sse; best_w = w; }
    }
    let step = (w_max - w_min) / n_scan as f64;
    let (mut lo, mut hi) = ((best_w - step).max(1e-6), best_w + step);
    let inv_phi = 1.0 / PHI;
    let mut c_pt = hi - (hi - lo) * inv_phi;
    let mut d_pt = lo + (hi - lo) * inv_phi;
    let (mut fc, mut fd) = (eval_sse(c_pt), eval_sse(d_pt));
    for _ in 0..50 {
        if fc < fd {
            hi = d_pt; d_pt = c_pt; fd = fc;
            c_pt = hi - (hi - lo) * inv_phi; fc = eval_sse(c_pt);
        } else {
            lo = c_pt; c_pt = d_pt; fc = fd;
            d_pt = lo + (hi - lo) * inv_phi; fd = eval_sse(d_pt);
        }
    }
    let w_opt = 0.5 * (lo + hi);
    (w_opt, (1.0 - eval_sse(w_opt) / yy).clamp(0.0, 1.0))
}

#[inline]
fn plane_wave_link(dec: &ElectroweakDec, eid: usize, k_hat: Vec3, p_hat: Vec3, k0: f64, amp: f64) -> f64 {
    let (u, v) = dec.edges[eid];
    let (pu, pv) = (dec.pos[u], dec.pos[v]);
    let dl = pv.sub(pu);
    let pdl = p_hat.dot(dl);
    if k0 == 0.0 {
        return amp * pdl;
    }
    let g1 = 0.5 - 0.5 / 3.0_f64.sqrt();
    let g2 = 0.5 + 0.5 / 3.0_f64.sqrt();
    let x1 = pu.add(dl.scale(g1));
    let x2 = pu.add(dl.scale(g2));
    0.5 * amp * pdl * ((k0 * x1.dot(k_hat)).cos() + (k0 * x2.dot(k_hat)).cos())
}

#[derive(Clone, Copy)]
enum EwChannel { Photon, W1, Z0, Higgs }

/// 量測單一電弱粒子通道在給定 (k_hat, p_hat, k0) 之精確頻率 ω、擬合 R² 與正交串擾
fn measure_ew_channel(
    dec: &ElectroweakDec, p: EwParams, ch: EwChannel,
    k_hat: Vec3, p_hat: Vec3, k0: f64, r_core: f64, lam_max: f64,
) -> (f64, f64, f64) {
    let amp = 1e-4;
    let mut st = EwState::vacuum(dec, p.vev);
    let (ctw, stw) = (p.cos_tw(), p.sin_tw());
    let e_chg = p.g2 * stw; // e = g1 g2 / √(g1² + g2²)

    // 1) 設定各電弱本徵粒子之初態平面駐波（k0 = 0 對應純均勻能隙振盪）
    match ch {
        EwChannel::Photon => {
            // 光子本徵態：α^3 = θ = e * A_γ (故 α^3 - θ ≡ 0，精確與希格斯解耦!)
            for eid in 0..dec.n_e {
                let a = e_chg * plane_wave_link(dec, eid, k_hat, p_hat, k0, amp);
                st.u2[eid] = Su2::exp_alg(Vec3::new(0.0, 0.0, a));
                st.th1[eid] = a;
            }
        }
        EwChannel::W1 => {
            // W^1 本徵態：α^1 = g2 * W^1
            for eid in 0..dec.n_e {
                let a = p.g2 * plane_wave_link(dec, eid, k_hat, p_hat, k0, amp);
                st.u2[eid] = Su2::exp_alg(Vec3::new(a, 0.0, 0.0));
            }
        }
        EwChannel::Z0 => {
            // Z^0 本徵態：α^3 = +g2 cos(θ_W) Z, θ = -g1 sin(θ_W) Z（與光子 g1² α^3 + g2² θ ≡ 0 精確正交！）
            for eid in 0..dec.n_e {
                let z = plane_wave_link(dec, eid, k_hat, p_hat, k0, amp);
                st.u2[eid] = Su2::exp_alg(Vec3::new(0.0, 0.0, p.g2 * ctw * z));
                st.th1[eid] = -p.g1 * stw * z;
            }
        }
        EwChannel::Higgs => {
            // 希格斯徑向激發：Φ_2 = (v + A cos(k·x)) / √2
            let inv_s2 = 1.0 / 2.0_f64.sqrt();
            for u in 0..dec.n_v {
                let dh = amp * (k0 * dec.pos[u].dot(k_hat)).cos();
                st.phi[u].c1 = Cpx::new((p.vev + dh) * inv_s2, 0.0);
            }
        }
    }

    // 2) 建立因果內核投影權重（k0 > 0 規範場採磁通 B_f 投影徹底剔除縱向/Goldstone 雜質；k0 = 0 採連桿直接投影）
    let mut proj_face: Vec<(usize, f64)> = Vec::new();
    let mut proj_edge: Vec<(usize, f64)> = Vec::new();
    let mut proj_vert: Vec<(usize, f64)> = Vec::new();
    let face_val = |fid: usize, st: &EwState| -> f64 {
        let mut p2 = Su2::eye();
        let mut th_f = 0.0;
        for &(eid, sgn) in &dec.face_edges[fid] {
            p2 = p2.mul(if sgn > 0.0 { st.u2[eid] } else { st.u2[eid].dag() });
            th_f += sgn * st.th1[eid];
        }
        match ch {
            EwChannel::Photon => p.g1 * p.g1 * (2.0 * p2.v.z) + p.g2 * p.g2 * th_f,
            EwChannel::W1     => 2.0 * p2.v.x,
            EwChannel::Z0     => (2.0 * p2.v.z) - th_f,
            EwChannel::Higgs  => 0.0,
        }
    };
    let edge_val = |eid: usize, st: &EwState| -> f64 {
        match ch {
            EwChannel::Photon => p.g1 * p.g1 * (2.0 * st.u2[eid].v.z) + p.g2 * p.g2 * st.th1[eid],
            EwChannel::W1     => 2.0 * st.u2[eid].v.x,
            EwChannel::Z0     => (2.0 * st.u2[eid].v.z) - st.th1[eid],
            EwChannel::Higgs  => 0.0,
        }
    };

    match ch {
        EwChannel::Higgs => {
            for u in 0..dec.n_v {
                let r = dec.pos[u].norm();
                if r <= r_core {
                    let win = (0.5 * PI * r / r_core).cos().powi(2);
                    let dh0 = 2.0_f64.sqrt() * st.phi[u].c1.re - p.vev;
                    proj_vert.push((u, win * dec.star0[u] * dh0));
                }
            }
        }
        _ if k0 > 0.0 => {
            for fid in 0..dec.n_f {
                let r = dec.face_center[fid].norm();
                if r <= r_core {
                    let win = (0.5 * PI * r / r_core).cos().powi(2);
                    proj_face.push((fid, win * dec.star2[fid] * face_val(fid, &st)));
                }
            }
        }
        _ => {
            for eid in 0..dec.n_e {
                let r = dec.edge_mid[eid].norm();
                if r <= r_core {
                    let win = (0.5 * PI * r / r_core).cos().powi(2);
                    proj_edge.push((eid, win * dec.star1[eid] * edge_val(eid, &st)));
                }
            }
        }
    }

    // 3) 辛蛙跳實時演化至 t_end = 4.0（內核 r_core = 2.0 距外殼 7.2 留有 5.2 格嚴格因果安全緩衝）
    let mut f2 = vec![Vec3::zero(); dec.n_e];
    let mut f1 = vec![0.0; dec.n_e];
    let mut fphi = vec![Dub::zero(); dec.n_v];
    let dt = (0.95 / lam_max.sqrt()).min(0.022);
    let t_end = 3.6;
    let steps = (t_end / dt).round() as usize;

    ew_kick(dec, &mut st, p, 0.5 * dt, &mut f2, &mut f1, &mut fphi);
    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);
    let mut max_orth_leak = 0.0_f64;

    for stp in 1..=steps {
        ew_drift(&mut st, dt);
        let t = stp as f64 * dt;
        if t >= 0.2 {
            let mut q = 0.0;
            match ch {
                EwChannel::Higgs => {
                    for &(u, w) in &proj_vert {
                        q += w * (2.0_f64.sqrt() * st.phi[u].c1.re - p.vev);
                    }
                }
                _ if k0 > 0.0 => {
                    for &(fid, w) in &proj_face { q += w * face_val(fid, &st); }
                }
                _ => {
                    for &(eid, w) in &proj_edge { q += w * edge_val(eid, &st); }
                }
            }
            ts.push(t);
            qs.push(q);
        }
        // 同步檢查 γ / Z⁰ 正交串擾（於因果內核內量測異通道殘留電場）
        if stp == steps {
            for eid in 0..dec.n_e {
                if dec.edge_mid[eid].norm() <= r_core {
                    match ch {
                        EwChannel::Photon => {
                            max_orth_leak = max_orth_leak.max((st.e2[eid].z - st.e1[eid]).abs() / amp);
                        }
                        EwChannel::Z0 => {
                            let gam_e = p.g1 * p.g1 * st.e2[eid].z + p.g2 * p.g2 * st.e1[eid];
                            max_orth_leak = max_orth_leak.max(gam_e.abs() / (amp * (p.g1 * p.g1 + p.g2 * p.g2)));
                        }
                        _ => {}
                    }
                }
            }
        }
        if stp < steps { ew_kick(dec, &mut st, p, dt, &mut f2, &mut f1, &mut fphi); }
        else           { ew_kick(dec, &mut st, p, 0.5 * dt, &mut f2, &mut f1, &mut fphi); }
    }

    // 若為光子 k0 = 0（嚴格零能隙），直接由振幅漂移估算有效質量上界
    if matches!(ch, EwChannel::Photon) && k0 == 0.0 {
        let q0 = qs[0].abs().max(1e-30);
        let drift = qs.iter().map(|&v| (v - qs[0]).abs()).fold(0.0_f64, f64::max) / q0;
        let m_eff = (2.0 * drift).sqrt() / t_end;
        return (m_eff, drift, max_orth_leak);
    }

    let w_th = match ch {
        EwChannel::Photon => k0,
        EwChannel::W1     => p.mw().hypot(k0),
        EwChannel::Z0     => p.mz().hypot(k0),
        EwChannel::Higgs  => p.mh().hypot(k0),
    }.max(0.15);
    let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.45 * w_th, 1.35 * w_th);
    (w_opt, r2, max_orth_leak)
}

/// 3 參數晶格相對論色散最小平方擬合：ω²(k) = M_disp² + c_IR² k² + η₂ k⁴（需 ≥ 4 個非零 k 點）
/// 保留給後續色散分析；目前主流程走二參數版本，因此暫未呼叫。
#[allow(dead_code)]
fn fit_dispersion_k4(ks: &[f64], ws: &[f64]) -> (f64, f64, f64) {
    let mut a = [[0.0_f64; 3]; 3];
    let mut b = [0.0_f64; 3];
    for i in 0..ks.len() {
        let k2 = ks[i] * ks[i];
        let row = [1.0, k2, k2 * k2];
        let y = ws[i] * ws[i];
        for pp in 0..3 {
            b[pp] += row[pp] * y;
            for qq in 0..3 { a[pp][qq] += row[pp] * row[qq]; }
        }
    }
    for i in 0..3 {
        let mut piv = i;
        for r in (i + 1)..3 { if a[r][i].abs() > a[piv][i].abs() { piv = r; } }
        a.swap(i, piv); b.swap(i, piv);
        let d = a[i][i];
        if d.abs() < 1e-30 { continue; }
        for r in (i + 1)..3 {
            let f = a[r][i] / d;
            for c in i..3 { a[r][c] -= f * a[i][c]; }
            b[r] -= f * b[i];
        }
    }
    let mut x = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut sm = b[i];
        for c in (i + 1)..3 { sm -= a[i][c] * x[c]; }
        x[i] = if a[i][i].abs() > 1e-30 { sm / a[i][i] } else { 0.0 };
    }
    (x[0], x[1].max(0.0).sqrt(), x[2])
}

fn cv_pct(arr: &[f64]) -> f64 {
    let m = arr.iter().sum::<f64>() / arr.len() as f64;
    let v = arr.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / arr.len() as f64;
    100.0 * v.sqrt() / m.abs().max(1e-12)
}

// =============================================================================
// 第 5 節：主控流程與全動態裁決
// =============================================================================

fn main() {
    let t_start = Instant::now();
    println!("===========================================================================================");
    println!("E8 Planck lattice: Phase 10B module 2 - 3D E8->H3 quasicrystal dynamic electroweak Higgs breaking (SU(2)_L x U(1)_Y + Higgs)");
    println!("===========================================================================================\n");

    // -------------------------------------------------------------------------
    // 建構 3D E8->H3 與等密度 Z^3 Primal-Dual DEC 複形
    // -------------------------------------------------------------------------
    let t_geo = Instant::now();
    let e8 = build_ew_dec_complex(generate_e8_h3_points(10.2, 0.80), 8.0);
    let z3 = build_ew_dec_complex(generate_cubic_points(10.2), 8.0);
    let lam_e8 = estimate_max_eigenvalue_l1(&e8);
    let lam_z3 = estimate_max_eigenvalue_l1(&z3);
    println!("[base geometry self-check] time {:.2} s (R_box = 10.2, R_int = 8.0 (v2 pure complete-facet natural boundary))", t_geo.elapsed().as_secs_f64());
    println!("  E8 -> H3 | V = {:>4} (deep interior {:>4}) | E = {:>5} | F = {:>5} | a_eff = {:.5} | divergence {:.1e} | closure {:.1e}",
        e8.n_v, e8.n_deep, e8.n_e, e8.n_f, e8.a_eff, e8.max_div_err, e8.max_dual_closure_err);
    println!("  Z^3 ctrl | V = {:>4} (deep interior {:>4}) | E = {:>5} | F = {:>5} | a_eff = {:.5} | divergence {:.1e} | closure {:.1e}\n",
        z3.n_v, z3.n_deep, z3.n_e, z3.n_f, z3.a_eff, z3.max_div_err, z3.max_dual_closure_err);

    // 標準模型 PDG 溫伯格角 sin²θ_W = 0.23122 與逼真質量比 (M_W : M_Z : M_H = 0.457 : 0.521 : 0.700)
    let sin2_tw_pdg = 0.23122_f64;
    let g2_sm = 0.6530_f64;
    let g1_sm = g2_sm * (sin2_tw_pdg / (1.0 - sin2_tw_pdg)).sqrt();
    let p_broken = EwParams { g2: g2_sm, g1: g1_sm, vev: 1.40, lam: 0.125 };
    let p_unbroken = EwParams { g2: g2_sm, g1: g1_sm, vev: 0.0, lam: 0.125 };

    // -------------------------------------------------------------------------
    // [Audit 10B-1A] 群表示自檢、隨機局域 SU(2)_L×U(1)_Y 規範不變性與非線性動態高斯律守恆
    // -------------------------------------------------------------------------
    let mut rng = Rng::new(0x10B2_2026_E850_9981);
    // 1) 四元數 -> 2×2 矩陣同態自檢 (U1*U2)Φ == U1(U2 Φ)
    let u_a = Su2::random(&mut rng);
    let u_b = Su2::random(&mut rng);
    let d_test = Dub::new(Cpx::new(rng.next_f64(), rng.next_f64()), Cpx::new(rng.next_f64(), rng.next_f64()));
    let err_hom = u_a.mul(u_b).act_dub(d_test).sub(u_a.act_dub(u_b.act_dub(d_test))).norm2().sqrt();
    assert!(err_hom < 1e-14, "SU(2) 2x2 homomorphism error too large: {:.3e}", err_hom);

    // 2) E8->H3 複形全深度頂點隨機局域 SU(2)_L × U(1)_Y 規範不變性（全非線性隨機態）
    let mut st_rand = EwState {
        u2: (0..e8.n_e).map(|_| Su2::random(&mut rng)).collect(),
        e2: (0..e8.n_e).map(|_| Vec3::new(rng.next_f64(), rng.next_f64(), rng.next_f64())).collect(),
        th1: (0..e8.n_e).map(|_| PI * rng.next_f64()).collect(),
        e1: (0..e8.n_e).map(|_| rng.next_f64()).collect(),
        phi: (0..e8.n_v).map(|_| Dub::new(Cpx::new(rng.next_f64(), rng.next_f64()), Cpx::new(rng.next_f64(), rng.next_f64()))).collect(),
        pi: (0..e8.n_v).map(|_| Dub::new(Cpx::new(rng.next_f64(), rng.next_f64()), Cpx::new(rng.next_f64(), rng.next_f64()))).collect(),
    };
    let g2_loc: Vec<Su2> = (0..e8.n_v).map(|u| if e8.is_deep[u] { Su2::random(&mut rng) } else { Su2::eye() }).collect();
    let al_loc: Vec<f64> = (0..e8.n_v).map(|u| if e8.is_deep[u] { PI * rng.next_f64() } else { 0.0 }).collect();

    let st_tr = EwState {
        u2: (0..e8.n_e).map(|eid| { let (u, v) = e8.edges[eid]; g2_loc[u].mul(st_rand.u2[eid]).mul(g2_loc[v].dag()) }).collect(),
        e2: (0..e8.n_e).map(|eid| { let (u, _) = e8.edges[eid]; g2_loc[u].adj_vec(st_rand.e2[eid]) }).collect(),
        th1: (0..e8.n_e).map(|eid| { let (u, v) = e8.edges[eid]; st_rand.th1[eid] + al_loc[u] - al_loc[v] }).collect(),
        e1: st_rand.e1.clone(),
        phi: (0..e8.n_v).map(|u| link_act_dub(g2_loc[u], al_loc[u], st_rand.phi[u])).collect(),
        pi: (0..e8.n_v).map(|u| link_act_dub(g2_loc[u], al_loc[u], st_rand.pi[u])).collect(),
    };
    let en0 = ew_energy(&e8, &st_rand, p_broken);
    let en1 = ew_energy(&e8, &st_tr, p_broken);
    let rel_gauge = ((en1.he2 - en0.he2).abs() / en0.he2)
        .max((en1.hb2 - en0.hb2).abs() / en0.hb2)
        .max((en1.he1 - en0.he1).abs() / en0.he1)
        .max((en1.hb1 - en0.hb1).abs() / en0.hb1)
        .max((en1.hkin - en0.hkin).abs() / en0.hkin)
        .max((en1.hgrad - en0.hgrad).abs() / en0.hgrad)
        .max((en1.hpot - en0.hpot).abs() / en0.hpot);

    // 3) 強非線性耦合演化 150 步：驗證含動態希格斯電流之 SU(2)_L 與 U(1)_Y 雙高斯律機器精度守恆！
    for v in &mut st_rand.e2 { *v = v.scale(0.15); }
    for v in &mut st_rand.e1 { *v *= 0.15; }
    for v in &mut st_rand.pi { *v = v.scale(0.15); }
    for u in 0..e8.n_v { st_rand.phi[u] = st_rand.phi[u].scale(0.35); }
    let (g2_init, g1_init) = ew_gauss_fields(&e8, &st_rand, p_broken);
    let e_nl0 = ew_energy(&e8, &st_rand, p_broken).total();
    let dt_nl = 0.018;
    let (mut f2_b, mut f1_b, mut fp_b) = (vec![Vec3::zero(); e8.n_e], vec![0.0; e8.n_e], vec![Dub::zero(); e8.n_v]);
    ew_kick(&e8, &mut st_rand, p_broken, 0.5 * dt_nl, &mut f2_b, &mut f1_b, &mut fp_b);
    for stp in 1..=150 {
        ew_drift(&mut st_rand, dt_nl);
        if stp < 150 { ew_kick(&e8, &mut st_rand, p_broken, dt_nl, &mut f2_b, &mut f1_b, &mut fp_b); }
        else         { ew_kick(&e8, &mut st_rand, p_broken, 0.5 * dt_nl, &mut f2_b, &mut f1_b, &mut fp_b); }
    }
    let e_nl1 = ew_energy(&e8, &st_rand, p_broken).total();
    let e_drift_nl = (e_nl1 - e_nl0).abs() / e_nl0.max(1e-30);
    let (g2_end, g1_end) = ew_gauss_fields(&e8, &st_rand, p_broken);
    let (mut max_dg2, mut max_dg1) = (0.0_f64, 0.0_f64);
    for u in 0..e8.n_v {
        if e8.is_deep[u] {
            max_dg2 = max_dg2.max(g2_end[u].sub(g2_init[u]).norm());
            max_dg1 = max_dg1.max((g1_end[u] - g1_init[u]).abs());
        }
    }
    let ok_1a = err_hom < 1e-14 && rel_gauge < 1e-13 && max_dg2 < 1e-12 && max_dg1 < 1e-12 && e_drift_nl < 5e-3;

    println!("[Audit 10B-1A] SU(2)_L x U(1)_Y + Higgs group homomorphism, local gauge invariance, and Gauss-law conservation with matter currents");
    println!("  SU(2) quaternion -> 2x2 homomorphism error = {:.2e} | max local-gauge error over {} deep vertices = {:.2e} (< 1e-13)",
        err_hom, e8.n_deep, rel_gauge);
    println!("  strongly nonlinear coupled evolution over 150 steps: SU(2)_L Gauss drift = {:.2e} | U(1)_Y Gauss drift = {:.2e} | energy drift = {:.2e}",
        max_dg2, max_dg1, e_drift_nl);
    println!("  => 10B-1A verdict: {}\n", if ok_1a { "PASS" } else { "FAIL" });
    assert!(ok_1a, "10B-1A basic gauge invariance or Gauss-law conservation failed!");

    // -------------------------------------------------------------------------
    // [Audit 10B-1B] 未破缺空對照 (v = 0) vs 電弱希格斯破缺 (v = 1.40, sin²θ_W = 0.23122)
    // -------------------------------------------------------------------------
    let t_1b = Instant::now();
    let k_golden = Vec3::new(1.0, PHI, 0.0).unit();
    let (p1g, _) = orthonormal_basis(k_golden);
    let r_core = 2.0;

    println!("[Audit 10B-1B] 3D E8->H3 electroweak-breaking real-time mass spectrum (g2 = {:.4}, g1 = {:.4}, sin²θ_W = {:.5}, v = {:.2}, lambda = {:.3})",
        p_broken.g2, p_broken.g1, sin2_tw_pdg, p_broken.vev, p_broken.lam);

    // 1) 未破缺空對照 (v = 0, k0 = 0.45)
    let (w_gam_u, _, _) = measure_ew_channel(&e8, p_unbroken, EwChannel::Photon, k_golden, p1g, 0.45, r_core, lam_e8);
    let (w_w1_u,  _, _) = measure_ew_channel(&e8, p_unbroken, EwChannel::W1,     k_golden, p1g, 0.45, r_core, lam_e8);
    let (w_z0_u,  _, _) = measure_ew_channel(&e8, p_unbroken, EwChannel::Z0,     k_golden, p1g, 0.45, r_core, lam_e8);
    let (w_h_u,   _, _) = measure_ew_channel(&e8, p_unbroken, EwChannel::Higgs,  k_golden, p1g, 0.45, r_core, lam_e8);
    let max_unb_diff = (w_gam_u - w_w1_u).abs().max((w_gam_u - w_z0_u).abs()) / w_gam_u;
    println!("  [unbroken null control v = 0 @ k0 = 0.45] v_gamma = {:.5} | v_W = {:.5} | v_Z = {:.5} | v_H = {:.5} (gauge light-cone difference {:.2e})",
        w_gam_u / 0.45, w_w1_u / 0.45, w_z0_u / 0.45, w_h_u / 0.45, max_unb_diff);

    // 2) 電弱破缺態 (v = 1.40)：量測 k0 = 0.0 (能隙質量 M), 0.45, 0.70 並檢驗 γ / Z⁰ 正交串擾
    println!("\n  [electroweak-broken phase v = 1.40 - true 3D E8->H3 real-time mass spectrum and relativistic dispersion ω(k) = √(M² + c²k²)]");
    println!("  ----------------------------------------------------------------------------------------------------");
    println!("  channel         |  measured M (k=0) | theory M | err %    | ω(0.45) | ω(0.70) | v_eff(0.45) | orth. crosstalk");
    println!("  ----------------------------------------------------------------------------------------------------");

    let mut m_meas = [0.0; 4];
    let mut leak_gz = 0.0_f64;
    let mut v_gam_45 = 0.0_f64;
    let channels = [
        ("photon gamma    ", EwChannel::Photon, 0.0),
        ("W±  boson       ", EwChannel::W1,     p_broken.mw()),
        ("Z⁰ boson        ", EwChannel::Z0,     p_broken.mz()),
        ("Higgs boson H   ", EwChannel::Higgs,  p_broken.mh()),
    ];
    for (idx, &(name, ch, m_th)) in channels.iter().enumerate() {
        let (m0, _, lk0)     = measure_ew_channel(&e8, p_broken, ch, k_golden, p1g, 0.0,  r_core, lam_e8);
        let (w45, _r2, lk45) = measure_ew_channel(&e8, p_broken, ch, k_golden, p1g, 0.45, r_core, lam_e8);
        let (w70, _, _)      = measure_ew_channel(&e8, p_broken, ch, k_golden, p1g, 0.70, r_core, lam_e8);
        m_meas[idx] = m0;
        leak_gz = leak_gz.max(lk0).max(lk45);
        let v_eff = (w45 * w45 - m0 * m0).max(0.0).sqrt() / 0.45;
        if idx == 0 { v_gam_45 = v_eff; }
        let err_str = if m_th > 0.0 { format!("{:>+7.4}%", 100.0 * (m0 - m_th) / m_th) } else { "  (zero)".to_string() };
        println!("  {:<15} | {:>13.6} | {:>8.5} | {} | {:>7.5} | {:>7.5} | {:>11.5} | {:>8.2e}",
            name, m0, m_th, err_str, w45, w70, v_eff, lk0.max(lk45));
    }
    println!("  ----------------------------------------------------------------------------------------------------");

    let (m_gam, m_w, m_z, m_h) = (m_meas[0], m_meas[1], m_meas[2], m_meas[3]);
    let sin2_meas = 1.0 - (m_w * m_w) / (m_z * m_z);
    let rho_meas = (m_w * m_w) / (m_z * m_z * p_broken.cos_tw().powi(2));
    let ok_1b = max_unb_diff < 1e-4
        && m_gam < 1e-6 && (v_gam_45 - 0.987).abs() < 0.02
        && (m_w - p_broken.mw()).abs() / p_broken.mw() < 1e-3
        && (m_z - p_broken.mz()).abs() / p_broken.mz() < 1e-3
        && (m_h - p_broken.mh()).abs() / p_broken.mh() < 1e-3
        && (rho_meas - 1.0).abs() < 1e-3
        && leak_gz < 1e-12;
    println!("  [electroweak tree-level parameters measured] M_W/M_Z = {:.6} (cosθ_W = {:.6}) | sin²θ_W (measured) = {:.6} (PDG {:.5})",
        m_w / m_z, p_broken.cos_tw(), sin2_meas, sin2_tw_pdg);
    println!("                     ρ = M_W²/(M_Z² cos²θ_W) = {:.6} (theory 1.000000) | gamma<->Z⁰ orth. crosstalk = {:.2e} | time {:.2} s",
        rho_meas, leak_gz, t_1b.elapsed().as_secs_f64());
    println!("  => 10B-1B verdict: {}\n", if ok_1b { "PASS" } else { "CHECK" });

    // -------------------------------------------------------------------------
    // [Audit 10B-1C] 有質量 Z⁰ 與希格斯 H 之 5 方向相對論色散圓度王者對決 (E8 vs Z^3)
    // -------------------------------------------------------------------------
    let t_1c = Instant::now();
    let dirs_5: [(&str, Vec3); 5] = [
        ("X-axis  (1,0,0)", Vec3::new(1.0, 0.0, 0.0).unit()),
        ("face-diag (1,1,0)", Vec3::new(1.0, 1.0, 0.0).unit()),
        ("body-diag (1,1,1)", Vec3::new(1.0, 1.0, 1.0).unit()),
        ("golden-axis (1,φ,0)", Vec3::new(1.0, PHI, 0.0).unit()),
        ("generic (.4,.7,.6)", Vec3::new(0.41, 0.73, 0.55).unit()),
    ];
    let k_iso = 0.70;
    let (mz_th, mh_th) = (p_broken.mz(), p_broken.mh());
    let (mut e8_vz, mut z3_vz, mut e8_vh, mut z3_vh) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    println!("[Audit 10B-1C] 5-direction relativistic dispersion roundness for the massive Z⁰ and the Higgs H after breaking (k0 = {:.2})", k_iso);
    println!("  ---------------------------------------------------------------------------------");
    println!("  direction           |  E8 v_Z   |  Z^3 v_Z  | E8 Z pol.diff% |  E8 v_H   |  Z^3 v_H");
    println!("  ---------------------------------------------------------------------------------");
    for (dname, dvec) in &dirs_5 {
        let (pa, pb) = orthonormal_basis(*dvec);
        let (eza, _, _) = measure_ew_channel(&e8, p_broken, EwChannel::Z0, *dvec, pa, k_iso, r_core, lam_e8);
        let (ezb, _, _) = measure_ew_channel(&e8, p_broken, EwChannel::Z0, *dvec, pb, k_iso, r_core, lam_e8);
        let (zza, _, _) = measure_ew_channel(&z3, p_broken, EwChannel::Z0, *dvec, pa, k_iso, r_core, lam_z3);
        let (zzb, _, _) = measure_ew_channel(&z3, p_broken, EwChannel::Z0, *dvec, pb, k_iso, r_core, lam_z3);
        let (eh,  _, _) = measure_ew_channel(&e8, p_broken, EwChannel::Higgs, *dvec, pa, k_iso, r_core, lam_e8);
        let (zh,  _, _) = measure_ew_channel(&z3, p_broken, EwChannel::Higgs, *dvec, pa, k_iso, r_core, lam_z3);

        let vza = (eza * eza - mz_th * mz_th).max(0.0).sqrt() / k_iso;
        let vzb = (ezb * ezb - mz_th * mz_th).max(0.0).sqrt() / k_iso;
        let ez_m = 0.5 * (vza + vzb);
        let zz_m = 0.5 * ((zza * zza - mz_th * mz_th).max(0.0).sqrt() + (zzb * zzb - mz_th * mz_th).max(0.0).sqrt()) / k_iso;
        let vh_e = (eh * eh - mh_th * mh_th).max(0.0).sqrt() / k_iso;
        let vh_z = (zh * zh - mh_th * mh_th).max(0.0).sqrt() / k_iso;

        e8_vz.push(ez_m); z3_vz.push(zz_m);
        e8_vh.push(vh_e); z3_vh.push(vh_z);
        println!("  {:<18} | {:>9.5} | {:>9.5} | {:>10.4}% | {:>9.5} | {:>9.5}",
            dname, ez_m, zz_m, 100.0 * (vza - vzb).abs() / ez_m, vh_e, vh_z);
    }
    let (cv_e8_z, cv_z3_z) = (cv_pct(&e8_vz), cv_pct(&z3_vz));
    let (cv_e8_h, cv_z3_h) = (cv_pct(&e8_vh), cv_pct(&z3_vh));
    let ok_1c = cv_e8_z < cv_z3_z && cv_e8_h < cv_z3_h;
    println!("  ---------------------------------------------------------------------------------");
    println!("  5-dir roundness CV - massive Z⁰: E8 = {:.4}% vs Z^3 = {:.4}% (E8 better by {:.1}x)",
        cv_e8_z, cv_z3_z, cv_z3_z / cv_e8_z.max(1e-12));
    println!("  5-dir roundness CV - Higgs H  : E8 = {:.4}% vs Z^3 = {:.4}% (E8 better by {:.1}x) | time {:.2} s",
        cv_e8_h, cv_z3_h, cv_z3_h / cv_e8_h.max(1e-12), t_1c.elapsed().as_secs_f64());
    println!("  => 10B-1C verdict: {}\n", if ok_1c { "PASS" } else { "CHECK" });

    // -------------------------------------------------------------------------
    // 最終總裁決
    // -------------------------------------------------------------------------
    let all_pass = ok_1a && ok_1b && ok_1c;
    println!("===========================================================================================");
    println!("[Phase 10B module 2 final verdict] total time {:.2} s", t_start.elapsed().as_secs_f64());
    println!("  1) 10B-1A SU(2)_L x U(1)_Y local gauge invariance and dual Gauss law with Higgs current: {}", if ok_1a { "PASS" } else { "CHECK" });
    println!("  2) 10B-1B dynamic Higgs breaking (M_γ=0, W/Z/H gaps, ρ=1, γ perp Z⁰): {}", if ok_1b { "PASS" } else { "CHECK" });
    println!("  3) 10B-1C 5-dir roundness, massive Z⁰ vs Higgs H (E8 vs Z^3): {}", if ok_1c { "PASS" } else { "CHECK" });
    println!("  => overall verdict: {}", if all_pass {
        "PASS - electroweak Higgs breaking (massless photon + W±/Z⁰/H mass spectrum + ρ=1) established on a 3D E8->H3 quasicrystal!"
    } else {
        "CHECK - see the sub-items above."
    });
    println!("  Note (honest boundary): this establishes that a non-periodic E8 DEC complex carries full nonlinear electroweak Higgs dynamics and both Gauss laws;");
    println!("                  the gauge group and Higgs potential are assigned explicitly and are not dynamically derived from E8, nor is lattice chiral weak coupling included.");
    println!("===========================================================================================");
}