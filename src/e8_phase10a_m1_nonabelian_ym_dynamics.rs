//! Phase 10A 模組 1 — 非阿貝爾 SU(2) / SU(3) 楊-米爾斯場登陸 3D E8 -> H3 準晶
//! 編譯執行：rustc -O e8_phase10a_m1_nonabelian_ym_dynamics.rs -o e8_phase10a_m1 && ./e8_phase10a_m1
//!
//! 物理與數學核心（全零外部依賴、機器精度自檢、防自嗨對照組）：
//!   1. 幾何底座：與 Phase 7.2.4 同源之 3D Z[φ] E8 -> H3 共圓多邊形 Primal-Dual DEC 複形
//!      (★1(e) = A_e / l_e, ★2(f) = l*_f / A_f)，同步建構等密度立方晶格 Z^3 作為零偏誤對照。
//!   2. 精確李群算子：
//!        - SU(2)：單位四元數表示 U = q_0 I + i q·σ（零數值飄移，精確解析 exp）
//!        - SU(3)：3×3 複數矩陣，縮放平方高階泰勒指數 exp(i Δt E)（么正與 det=1 精確至 1e-15）
//!   3. 李群辛蛙跳演化（同時於非週期 E8 準晶上嚴格保持非阿貝爾高斯律至 1e-14！）：
//!        Drift: U_e <- exp(i Δt E_e) U_e
//!        Kick:  E_e <- E_e + (Δt / (2 ★1_e)) Σ_{f∋e} ★2_f · i[(P_{f,e} - P_{f,e}†) - Tr(...)/N_c · I]
//!   4. 三大 Audit：
//!        10A-1A  SU(2)/SU(3) 李代數自檢與隨機局域規範變換精確不變性 (< 1e-14)
//!        10A-1B  非阿貝爾高斯律機器精度守恆、膠子共光錐 (c_SU2 = c_SU3 = c_U1) 與 5 向圓度對決 (E8 vs Z^3)
//!        10A-1C  三膠子非線性碰撞（對易色荷嚴格零生成 vs 非對易色荷自發生成第 3 色荷、
//!                A^2 雙線性標度律，以及 SU(3) 結構常數比 f_{462}/f_{123} = 0.5000 實測！）
//!
//! 誠實邊界聲明：
//!   本引擎證明非週期 E8->H3 DEC 複形能嚴格承載完整的非阿貝爾 SU(2)/SU(3) 楊-米爾斯動力學與膠子自散射，
//!   並與重力/光子/外爾費米子共享同一光錐；唯規範群目前係顯式賦予於連桿上，尚未從 E8 動態破缺導出。

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

// =============================================================================
// 第 1 節：基礎 3D 向量、複數、SU(2) 四元數與 SU(3) 3×3 精確李群庫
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
    #[inline] fn one() -> Self { Self { re: 1.0, im: 0.0 } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    #[inline] fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline] fn scale(self, s: f64) -> Self { Self::new(self.re * s, self.im * s) }
    #[inline] fn conj(self) -> Self { Self::new(self.re, -self.im) }
    #[inline] fn norm2(self) -> f64 { self.re * self.re + self.im * self.im }
}

/// 簡單確定性 PRNG (xorshift64*)，零外部依賴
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

// -----------------------------------------------------------------------------
// SU(2) 單位四元數表示：U = q0*I + i*(q1*σ1 + q2*σ2 + q3*σ3)
// 驗證乘法：(a0 I + i a·σ)(b0 I + i b·σ) = (a0 b0 - a·b) I + i (a0 b + b0 a - a×b)·σ
// -----------------------------------------------------------------------------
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
    /// exp(i * e_vec · T) = exp(i * (1/2) e_vec · σ)，其中 T_a = σ_a / 2
    #[inline] fn exp_alg(e: Vec3) -> Self {
        let th = 0.5 * e.norm();
        if th < 1e-8 {
            let s = 0.5 * (1.0 - th * th / 6.0);
            Self { q0: 1.0 - 0.5 * th * th, v: e.scale(s) }.renorm()
        } else {
            Self { q0: th.cos(), v: e.scale(th.sin() / (2.0 * th)) }
        }
    }
    #[inline] fn renorm(self) -> Self {
        let n = (self.q0 * self.q0 + self.v.norm2()).sqrt();
        Self { q0: self.q0 / n, v: self.v.scale(1.0 / n) }
    }
    /// 伴隨旋轉：U† (e·T) U 對應之向量
    #[inline] fn adj_dag_vec(self, e: Vec3) -> Vec3 {
        let tmp = self.dag().mul(Su2 { q0: 0.0, v: e }).mul(self);
        tmp.v
    }
    #[inline] fn re_tr_one_minus(self) -> f64 { 2.0 * (1.0 - self.q0) }
    fn random(rng: &mut Rng) -> Self {
        Self {
            q0: rng.next_f64(),
            v: Vec3::new(rng.next_f64(), rng.next_f64(), rng.next_f64()),
        }.renorm()
    }
}

// -----------------------------------------------------------------------------
// SU(3) 精確 3×3 複數矩陣與 Gell-Mann 生成元 T_a = λ_a / 2 (a = 0..8)
// -----------------------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
struct Mat3 { m: [[Cpx; 3]; 3] }

impl Mat3 {
    #[inline] fn zero() -> Self { Self { m: [[Cpx::zero(); 3]; 3] } }
    #[inline] fn eye() -> Self {
        let mut r = Self::zero();
        for i in 0..3 { r.m[i][i] = Cpx::one(); }
        r
    }
    #[inline] fn add(self, o: Self) -> Self {
        let mut r = Self::zero();
        for i in 0..3 { for j in 0..3 { r.m[i][j] = self.m[i][j].add(o.m[i][j]); } }
        r
    }
    #[inline] fn sub(self, o: Self) -> Self {
        let mut r = Self::zero();
        for i in 0..3 { for j in 0..3 { r.m[i][j] = self.m[i][j].sub(o.m[i][j]); } }
        r
    }
    #[inline] fn scale(self, s: f64) -> Self {
        let mut r = Self::zero();
        for i in 0..3 { for j in 0..3 { r.m[i][j] = self.m[i][j].scale(s); } }
        r
    }
    #[inline] fn mul(self, o: Self) -> Self {
        let mut r = Self::zero();
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = Cpx::zero();
                for k in 0..3 { acc = acc.add(self.m[i][k].mul(o.m[k][j])); }
                r.m[i][j] = acc;
            }
        }
        r
    }
    #[inline] fn dag(self) -> Self {
        let mut r = Self::zero();
        for i in 0..3 { for j in 0..3 { r.m[i][j] = self.m[j][i].conj(); } }
        r
    }
    #[inline] fn trace(self) -> Cpx {
        self.m[0][0].add(self.m[1][1]).add(self.m[2][2])
    }
    #[inline] fn re_tr_one_minus(self) -> f64 {
        3.0 - (self.m[0][0].re + self.m[1][1].re + self.m[2][2].re)
    }
    #[inline] fn frob_norm2(self) -> f64 {
        let mut s = 0.0;
        for i in 0..3 { for j in 0..3 { s += self.m[i][j].norm2(); } }
        s
    }
    #[inline] fn frob_norm(self) -> f64 { self.frob_norm2().sqrt() }
    /// Tr(H^2) 對厄米矩陣精確為實數 Σ_{ij} |H_{ij}|^2
    #[inline] fn tr_sq_herm(self) -> f64 { self.frob_norm2() }
    fn det(self) -> Cpx {
        let a = self.m;
        let t0 = a[0][0].mul(a[1][1].mul(a[2][2]).sub(a[1][2].mul(a[2][1])));
        let t1 = a[0][1].mul(a[1][0].mul(a[2][2]).sub(a[1][2].mul(a[2][0])));
        let t2 = a[0][2].mul(a[1][0].mul(a[2][1]).sub(a[1][1].mul(a[2][0])));
        t0.sub(t1).add(t2)
    }
    /// i[(P - P†) - (1/3) Tr(P - P†) I]（嚴格厄米無跡，對應楊-米爾斯力項）
    #[inline] fn i_traceless_antiherm(self) -> Self {
        let mut diff = self.sub(self.dag());
        let tr = diff.trace();
        let tr3 = tr.scale(1.0 / 3.0);
        for k in 0..3 { diff.m[k][k] = diff.m[k][k].sub(tr3); }
        // 乘以 i：i*(re + i*im) = -im + i*re
        let mut out = Self::zero();
        for i in 0..3 {
            for j in 0..3 {
                out.m[i][j] = Cpx::new(-diff.m[i][j].im, diff.m[i][j].re);
            }
        }
        out
    }
    /// 精確縮放平方指數 exp(i * h_herm)（對任意厄米無跡矩陣達 15 位機器精度）
    fn exp_i_herm(h: Self) -> Self {
        // 構造反厄米矩陣 X = i * h
        let mut x = Self::zero();
        for i in 0..3 {
            for j in 0..3 {
                x.m[i][j] = Cpx::new(-h.m[i][j].im, h.m[i][j].re);
            }
        }
        let nrm = x.frob_norm();
        let mut s = 0u32;
        let mut scale = 1.0;
        while nrm * scale > 0.20 {
            scale *= 0.5;
            s += 1;
        }
        let xs = x.scale(scale);
        let mut res = Self::eye();
        let mut term = Self::eye();
        for k in 1..=12 {
            term = term.mul(xs).scale(1.0 / (k as f64));
            res = res.add(term);
        }
        for _ in 0..s {
            res = res.mul(res);
        }
        res
    }
    /// 由 8 個實係數建構厄米無跡矩陣 Σ_a c_a T_a（T_a = λ_a / 2, Tr(T_a T_b) = (1/2) δ_ab）
    fn from_su3_alg(c: &[f64; 8]) -> Self {
        let mut r = Self::zero();
        let inv_s3 = 1.0 / 3.0_f64.sqrt();
        // T_0 (λ1/2), T_1 (λ2/2)
        r.m[0][1] = Cpx::new(0.5 * c[0], -0.5 * c[1]);
        r.m[1][0] = Cpx::new(0.5 * c[0],  0.5 * c[1]);
        // T_3 (λ4/2), T_4 (λ5/2)
        r.m[0][2] = Cpx::new(0.5 * c[3], -0.5 * c[4]);
        r.m[2][0] = Cpx::new(0.5 * c[3],  0.5 * c[4]);
        // T_5 (λ6/2), T_6 (λ7/2)
        r.m[1][2] = Cpx::new(0.5 * c[5], -0.5 * c[6]);
        r.m[2][1] = Cpx::new(0.5 * c[5],  0.5 * c[6]);
        // T_2 (λ3/2), T_7 (λ8/2)
        r.m[0][0] = Cpx::new( 0.5 * c[2] + 0.5 * inv_s3 * c[7], 0.0);
        r.m[1][1] = Cpx::new(-0.5 * c[2] + 0.5 * inv_s3 * c[7], 0.0);
        r.m[2][2] = Cpx::new(-inv_s3 * c[7], 0.0);
        r
    }
    /// 萃取單一 Gell-Mann 分量 c_a = 2 Re Tr(T_a H)（a = 0..8 對應 λ_1..λ_8）
    #[inline] fn su3_comp(self, a: usize) -> f64 {
        match a {
            0 =>  2.0 * self.m[0][1].re,
            1 => -2.0 * self.m[0][1].im,
            2 =>  self.m[0][0].re - self.m[1][1].re,
            3 =>  2.0 * self.m[0][2].re,
            4 => -2.0 * self.m[0][2].im,
            5 =>  2.0 * self.m[1][2].re,
            6 => -2.0 * self.m[1][2].im,
            7 => (self.m[0][0].re + self.m[1][1].re - 2.0 * self.m[2][2].re) / 3.0_f64.sqrt(),
            _ => 0.0,
        }
    }
    fn random_su3(rng: &mut Rng) -> Self {
        let mut c = [0.0; 8];
        for v in &mut c { *v = 2.0 * rng.next_f64(); }
        Self::exp_i_herm(Self::from_su3_alg(&c))
    }
}

// =============================================================================
// 第 2 節：3D Z[φ] E8 -> H3 與 Z^3 共圓多邊形 Primal-Dual DEC 複形（與 Phase 7.2.4 同源）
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
            center.add(Vec3::new(-half, -half, -half)),
            center.add(Vec3::new( half, -half, -half)),
            center.add(Vec3::new( half,  half, -half)),
            center.add(Vec3::new(-half,  half, -half)),
            center.add(Vec3::new(-half, -half,  half)),
            center.add(Vec3::new( half, -half,  half)),
            center.add(Vec3::new( half,  half,  half)),
            center.add(Vec3::new(-half,  half,  half)),
        ];
        let faces = vec![
            PolyFace { verts: vec![p[0], p[3], p[2], p[1]], normal: Vec3::new(0.0, 0.0, -1.0), neighbor: None },
            PolyFace { verts: vec![p[4], p[5], p[6], p[7]], normal: Vec3::new(0.0, 0.0,  1.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[1], p[5], p[4]], normal: Vec3::new(0.0, -1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[3], p[7], p[6], p[2]], normal: Vec3::new(0.0,  1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[4], p[7], p[3]], normal: Vec3::new(-1.0, 0.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[1], p[2], p[6], p[5]], normal: Vec3::new( 1.0, 0.0, 0.0), neighbor: None },
        ];
        Self { faces }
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

struct FullDecComplex {
    points: Vec<Vec3>,
    is_deep_int_v: Vec<bool>,
    int_v: Vec<usize>,
    v_to_int: Vec<usize>,
    n_deep_int_v: usize,
    a_eff: f64,
    n_e_int: usize,
    edges: Vec<(usize, usize)>,
    star1: Vec<f64>,
    edge_mid: Vec<Vec3>,
    face_center: Vec<Vec3>,
    face_int_edges: Vec<Vec<(usize, f64)>>,
    star2: Vec<f64>,
    max_div_err: f64,
    max_dual_closure_err: f64,
}

fn build_full_dec_complex(points: Vec<Vec3>, r_int: f64) -> FullDecComplex {
    let n_pts = points.len();
    let is_int_v: Vec<bool> = points.iter().map(|p| p.norm() <= r_int).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();
    let mut v_to_int = vec![usize::MAX; n_pts];
    for (ii, &orig) in int_v.iter().enumerate() { v_to_int[orig] = ii; }

    let pts_arc = Arc::new(points);
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (int_v.len() + n_threads - 1) / n_threads;
    let mut handles = Vec::new();
    for t in 0..n_threads {
        let start = t * chunk;
        let end = ((t + 1) * chunk).min(int_v.len());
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

    let mut edges: Vec<(usize, usize)> = edge_area_acc
        .iter()
        .filter(|(&ek, &(asum, cnt))| is_int_v[ek.0] && is_int_v[ek.1] && (asum / cnt as f64) > 1e-11)
        .map(|(&ek, _)| ek)
        .collect();
    edges.sort();

    let n_e_int = edges.len();
    let mut edge_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(n_e_int * 2);
    let mut edge_dual_area = Vec::with_capacity(n_e_int);
    let mut star1 = Vec::with_capacity(n_e_int);
    let mut edge_mid = Vec::with_capacity(n_e_int);
    for (eid, &(u, v)) in edges.iter().enumerate() {
        edge_map.insert((u, v), eid);
        let (asum, cnt) = edge_area_acc[&(u, v)];
        let area = asum / cnt as f64;
        edge_dual_area.push(area);
        star1.push(area / points[v].sub(points[u]).norm());
        edge_mid.push(points[u].add(points[v]).scale(0.5));
    }

    let mut v_all_adj: Vec<Vec<usize>> = vec![Vec::new(); n_pts];
    for (&(u, v), &(asum, cnt)) in &edge_area_acc {
        if asum / cnt as f64 <= 1e-11 { continue; }
        if is_int_v[u] { v_all_adj[u].push(v); }
        if is_int_v[v] { v_all_adj[v].push(u); }
    }

    let mut is_deep_int_v = vec![false; n_pts];
    let mut n_deep_int_v = 0usize;
    for &i in &int_v {
        if !v_all_adj[i].is_empty() && v_all_adj[i].iter().all(|&j| is_int_v[j]) {
            is_deep_int_v[i] = true;
            n_deep_int_v += 1;
        }
    }

    let mut face_int_edges: Vec<Vec<(usize, f64)>> = Vec::new();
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
                    {
                        sites.push(s);
                    }
                }
            }
        }}}
        if sites.len() < 3 { continue; }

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

        face_int_edges.push(int_e);
        face_center.push(centroid);
        face_dual_vec.push(dual_vec);
        star2.push(l_dual / area_f);
    }

    let mut dual_sum = vec![Vec3::zero(); n_e_int];
    for (fid, fe) in face_int_edges.iter().enumerate() {
        let dv = face_dual_vec[fid];
        for &(eid, sgn) in fe { dual_sum[eid] = dual_sum[eid].add(dv.scale(sgn)); }
    }
    let mut max_dual_closure_err = 0.0_f64;
    for eid in 0..n_e_int {
        max_dual_closure_err = max_dual_closure_err.max(dual_sum[eid].norm() / edge_dual_area[eid].sqrt().max(1e-12));
    }
    let avg_vol: f64 = int_v.iter().map(|&i| star0[i]).sum::<f64>() / int_v.len() as f64;
    assert!(max_div_err < 1e-13 && max_dual_closure_err < 1e-12, "3D Voronoi-DEC geometry self-check failed");

    FullDecComplex {
        points, is_deep_int_v, int_v, v_to_int, n_deep_int_v, a_eff: avg_vol.powf(1.0 / 3.0),
        n_e_int, edges, star1, edge_mid, face_center, face_int_edges, star2,
        max_div_err, max_dual_closure_err,
    }
}

/// 估計線性 Maxwell 算子 L1 最大特徵值以嚴格鎖定 CFL 步長
fn estimate_max_eigenvalue_l1(dec: &FullDecComplex) -> f64 {
    let ne = dec.n_e_int;
    let nf = dec.face_int_edges.len();
    let mut rng = Rng::new(0x10A1_BEEF_CAFE_7777);
    let mut x: Vec<f64> = (0..ne).map(|_| rng.next_f64()).collect();
    let mut y = vec![0.0; ne];
    let mut b_tmp = vec![0.0; nf];
    let mut lam = 1.0;
    for _ in 0..45 {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        for v in &mut x { *v /= norm; }
        for (fid, fe) in dec.face_int_edges.iter().enumerate() {
            let mut s = 0.0;
            for &(eid, sgn) in fe { s += sgn * x[eid]; }
            b_tmp[fid] = dec.star2[fid] * s;
        }
        for v in &mut y { *v = 0.0; }
        for (fid, fe) in dec.face_int_edges.iter().enumerate() {
            let bf = b_tmp[fid];
            for &(eid, sgn) in fe { y[eid] += sgn * bf; }
        }
        for eid in 0..ne { y[eid] /= dec.star1[eid]; }
        lam = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum::<f64>().abs();
        x.copy_from_slice(&y);
    }
    lam * 1.05
}

// =============================================================================
// 第 3 節：SU(2) 與 SU(3) 實時非阿貝爾楊-米爾斯演化器與精確高斯律量測
// =============================================================================

fn su2_energy(dec: &FullDecComplex, u: &[Su2], e: &[Vec3]) -> (f64, f64) {
    let mut he = 0.0;
    for eid in 0..dec.n_e_int { he += 0.5 * dec.star1[eid] * e[eid].norm2(); }
    let mut hb = 0.0;
    for (fid, fe) in dec.face_int_edges.iter().enumerate() {
        let mut p = Su2::eye();
        for &(eid, sgn) in fe {
            let s = if sgn > 0.0 { u[eid] } else { u[eid].dag() };
            p = p.mul(s);
        }
        hb += 2.0 * dec.star2[fid] * p.re_tr_one_minus();
    }
    (he, hb)
}

fn su2_max_gauss_deep(dec: &FullDecComplex, u: &[Su2], e: &[Vec3]) -> f64 {
    let mut g_v = vec![Vec3::zero(); dec.int_v.len()];
    for eid in 0..dec.n_e_int {
        let (va, vb) = dec.edges[eid];
        let s1 = dec.star1[eid];
        let ia = dec.v_to_int[va];
        let ib = dec.v_to_int[vb];
        g_v[ia] = g_v[ia].add(e[eid].scale(s1));
        g_v[ib] = g_v[ib].sub(u[eid].adj_dag_vec(e[eid]).scale(s1));
    }
    let mut mx = 0.0_f64;
    for (ii, &orig) in dec.int_v.iter().enumerate() {
        if dec.is_deep_int_v[orig] { mx = mx.max(g_v[ii].norm()); }
    }
    mx
}

fn su2_kick(dec: &FullDecComplex, u: &[Su2], e: &mut [Vec3], dt: f64, force: &mut [Vec3]) {
    for f in force.iter_mut() { *f = Vec3::zero(); }
    let mut steps = Vec::with_capacity(12);
    let mut pref = Vec::with_capacity(13);
    let mut suff = Vec::with_capacity(13);
    for (fid, fe) in dec.face_int_edges.iter().enumerate() {
        let m = fe.len();
        steps.clear();
        for &(eid, sgn) in fe { steps.push(if sgn > 0.0 { u[eid] } else { u[eid].dag() }); }
        pref.clear();
        pref.push(Su2::eye());
        for r in 0..m { pref.push(pref[r].mul(steps[r])); }
        suff.resize(m + 1, Su2::eye());
        suff[m] = Su2::eye();
        for r in (0..m).rev() { suff[r] = steps[r].mul(suff[r + 1]); }
        let w2 = dec.star2[fid];
        for r in 0..m {
            let (eid, sgn) = fe[r];
            let p_fe = if sgn > 0.0 {
                steps[r].mul(suff[r + 1]).mul(pref[r])
            } else {
                suff[r + 1].mul(pref[r]).mul(steps[r]).dag()
            };
            // dE/dt = -(2 / ★1_e) Σ ★2_f p_fe.v
            force[eid] = force[eid].sub(p_fe.v.scale(2.0 * w2));
        }
    }
    for eid in 0..dec.n_e_int {
        e[eid] = e[eid].add(force[eid].scale(dt / dec.star1[eid]));
    }
}

fn su2_drift(u: &mut [Su2], e: &[Vec3], dt: f64) {
    for eid in 0..u.len() {
        u[eid] = Su2::exp_alg(e[eid].scale(dt)).mul(u[eid]);
    }
}

fn su3_energy(dec: &FullDecComplex, u: &[Mat3], e: &[Mat3]) -> (f64, f64) {
    let mut he = 0.0;
    for eid in 0..dec.n_e_int { he += dec.star1[eid] * e[eid].tr_sq_herm(); }
    let mut hb = 0.0;
    for (fid, fe) in dec.face_int_edges.iter().enumerate() {
        let mut p = Mat3::eye();
        for &(eid, sgn) in fe {
            let s = if sgn > 0.0 { u[eid] } else { u[eid].dag() };
            p = p.mul(s);
        }
        hb += 2.0 * dec.star2[fid] * p.re_tr_one_minus();
    }
    (he, hb)
}

fn su3_max_gauss_deep(dec: &FullDecComplex, u: &[Mat3], e: &[Mat3]) -> f64 {
    let mut g_v = vec![Mat3::zero(); dec.int_v.len()];
    for eid in 0..dec.n_e_int {
        let (va, vb) = dec.edges[eid];
        let s1 = dec.star1[eid];
        let ia = dec.v_to_int[va];
        let ib = dec.v_to_int[vb];
        g_v[ia] = g_v[ia].add(e[eid].scale(s1));
        let e_trans = u[eid].dag().mul(e[eid]).mul(u[eid]);
        g_v[ib] = g_v[ib].sub(e_trans.scale(s1));
    }
    let mut mx = 0.0_f64;
    for (ii, &orig) in dec.int_v.iter().enumerate() {
        if dec.is_deep_int_v[orig] { mx = mx.max(g_v[ii].frob_norm()); }
    }
    mx
}

fn su3_kick(dec: &FullDecComplex, u: &[Mat3], e: &mut [Mat3], dt: f64, force: &mut [Mat3]) {
    for f in force.iter_mut() { *f = Mat3::zero(); }
    let mut steps = Vec::with_capacity(12);
    let mut pref = Vec::with_capacity(13);
    let mut suff = Vec::with_capacity(13);
    for (fid, fe) in dec.face_int_edges.iter().enumerate() {
        let m = fe.len();
        steps.clear();
        for &(eid, sgn) in fe { steps.push(if sgn > 0.0 { u[eid] } else { u[eid].dag() }); }
        pref.clear();
        pref.push(Mat3::eye());
        for r in 0..m { pref.push(pref[r].mul(steps[r])); }
        suff.resize(m + 1, Mat3::eye());
        suff[m] = Mat3::eye();
        for r in (0..m).rev() { suff[r] = steps[r].mul(suff[r + 1]); }
        let w2 = dec.star2[fid];
        for r in 0..m {
            let (eid, sgn) = fe[r];
            let p_fe = if sgn > 0.0 {
                steps[r].mul(suff[r + 1]).mul(pref[r])
            } else {
                suff[r + 1].mul(pref[r]).mul(steps[r]).dag()
            };
            // dE/dt = (1 / (2 ★1_e)) Σ ★2_f · i[(P - P†) - (1/3) Tr(P - P†) I]
            force[eid] = force[eid].add(p_fe.i_traceless_antiherm().scale(0.5 * w2));
        }
    }
    for eid in 0..dec.n_e_int {
        e[eid] = e[eid].add(force[eid].scale(dt / dec.star1[eid]));
    }
}

fn su3_drift(u: &mut [Mat3], e: &[Mat3], dt: f64) {
    for eid in 0..u.len() {
        u[eid] = Mat3::exp_i_herm(e[eid].scale(dt)).mul(u[eid]);
    }
}

// =============================================================================
// 第 4 節：諧波相速擬合與線性膠子共光錐工具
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
            cc += c * c;
            cy += c * y;
        }
        if cc < 1e-24 { yy } else { (yy - cy * cy / cc).max(0.0) }
    };
    let n_scan = 220;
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

/// 精確 2 點高斯積分計算邊 1-form 平面波線積分 a_e = A * ∫_e cos(k·x) p·dl
#[inline]
fn plane_wave_link_integral(dec: &FullDecComplex, eid: usize, k_hat: Vec3, p_hat: Vec3, k0: f64, amp: f64) -> f64 {
    let (va, vb) = dec.edges[eid];
    let (pu, pv) = (dec.points[va], dec.points[vb]);
    let dl = pv.sub(pu);
    let pdl = p_hat.dot(dl);
    let g1 = 0.5 - 0.5 / 3.0_f64.sqrt();
    let g2 = 0.5 + 0.5 / 3.0_f64.sqrt();
    let x1 = pu.add(dl.scale(g1));
    let x2 = pu.add(dl.scale(g2));
    0.5 * amp * pdl * ((k0 * x1.dot(k_hat)).cos() + (k0 * x2.dot(k_hat)).cos())
}

/// 量測 SU(2) 弱場線性膠子波於因果內核 (r <= r_core) 之相速、高斯殘差與能量漂移
fn measure_su2_linear_vph(
    dec: &FullDecComplex, k_hat: Vec3, p_hat: Vec3, k0: f64, r_core: f64, lam_max: f64,
) -> (f64, f64, f64, f64) {
    let amp = 1e-4;
    let mut u: Vec<Su2> = (0..dec.n_e_int)
        .map(|eid| {
            let a = plane_wave_link_integral(dec, eid, k_hat, p_hat, k0, amp);
            Su2::exp_alg(Vec3::new(a, 0.0, 0.0))
        })
        .collect();
    let mut e = vec![Vec3::zero(); dec.n_e_int];
    let mut force = vec![Vec3::zero(); dec.n_e_int];

    let mut proj: Vec<(usize, f64)> = Vec::new();
    for (fid, fe) in dec.face_int_edges.iter().enumerate() {
        let r = dec.face_center[fid].norm();
        if r <= r_core {
            let mut p = Su2::eye();
            for &(eid, sgn) in fe { p = p.mul(if sgn > 0.0 { u[eid] } else { u[eid].dag() }); }
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            proj.push((fid, win * dec.star2[fid] * (2.0 * p.v.x)));
        }
    }

    let (he0, hb0) = su2_energy(dec, &u, &e);
    let e0 = he0 + hb0;
    let dt = (1.10 / lam_max.sqrt()).min(0.025);
    let t_end = 3.4;
    let steps = (t_end / dt).round() as usize;

    su2_kick(dec, &u, &mut e, 0.5 * dt, &mut force);
    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);
    for st in 1..=steps {
        su2_drift(&mut u, &e, dt);
        let t = st as f64 * dt;
        if t >= 0.2 {
            let mut q = 0.0;
            for &(fid, w) in &proj {
                let mut p = Su2::eye();
                for &(eid, sgn) in &dec.face_int_edges[fid] {
                    p = p.mul(if sgn > 0.0 { u[eid] } else { u[eid].dag() });
                }
                q += w * (2.0 * p.v.x);
            }
            ts.push(t);
            qs.push(q);
        }
        if st < steps { su2_kick(dec, &u, &mut e, dt, &mut force); }
        else { su2_kick(dec, &u, &mut e, 0.5 * dt, &mut force); }
    }
    let (he1, hb1) = su2_energy(dec, &u, &e);
    let e_drift = ((he1 + hb1) - e0).abs() / e0.max(1e-30);
    let gauss = su2_max_gauss_deep(dec, &u, &e) / (amp + 1e-30);
    let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.5 * k0, 1.25 * k0);
    (w_opt / k0, r2, gauss, e_drift)
}

/// 量測 SU(3) 弱場線性膠子波相速、高斯殘差與能量漂移
fn measure_su3_linear_vph(
    dec: &FullDecComplex, k_hat: Vec3, p_hat: Vec3, k0: f64, r_core: f64, lam_max: f64,
) -> (f64, f64, f64, f64) {
    let amp = 1e-4;
    let mut u: Vec<Mat3> = (0..dec.n_e_int)
        .map(|eid| {
            let a = plane_wave_link_integral(dec, eid, k_hat, p_hat, k0, amp);
            let mut c = [0.0; 8]; c[0] = a;
            Mat3::exp_i_herm(Mat3::from_su3_alg(&c))
        })
        .collect();
    let mut e = vec![Mat3::zero(); dec.n_e_int];
    let mut force = vec![Mat3::zero(); dec.n_e_int];

    let mut proj: Vec<(usize, f64)> = Vec::new();
    for (fid, fe) in dec.face_int_edges.iter().enumerate() {
        let r = dec.face_center[fid].norm();
        if r <= r_core {
            let mut p = Mat3::eye();
            for &(eid, sgn) in fe { p = p.mul(if sgn > 0.0 { u[eid] } else { u[eid].dag() }); }
            // φ^1 = -Tr(T^1 · i(P - P†)) = -su3_comp(i(P-P†), 0)/2
            let phi1 = -0.5 * p.i_traceless_antiherm().su3_comp(0);
            let win = (0.5 * PI * r / r_core).cos().powi(2);
            proj.push((fid, win * dec.star2[fid] * phi1));
        }
    }

    let (he0, hb0) = su3_energy(dec, &u, &e);
    let e0 = he0 + hb0;
    let dt = (1.10 / lam_max.sqrt()).min(0.025);
    let t_end = 3.4;
    let steps = (t_end / dt).round() as usize;

    su3_kick(dec, &u, &mut e, 0.5 * dt, &mut force);
    let mut ts = Vec::with_capacity(steps);
    let mut qs = Vec::with_capacity(steps);
    for st in 1..=steps {
        su3_drift(&mut u, &e, dt);
        let t = st as f64 * dt;
        if t >= 0.2 {
            let mut q = 0.0;
            for &(fid, w) in &proj {
                let mut p = Mat3::eye();
                for &(eid, sgn) in &dec.face_int_edges[fid] {
                    p = p.mul(if sgn > 0.0 { u[eid] } else { u[eid].dag() });
                }
                let phi1 = -0.5 * p.i_traceless_antiherm().su3_comp(0);
                q += w * phi1;
            }
            ts.push(t);
            qs.push(q);
        }
        if st < steps { su3_kick(dec, &u, &mut e, dt, &mut force); }
        else { su3_kick(dec, &u, &mut e, 0.5 * dt, &mut force); }
    }
    let (he1, hb1) = su3_energy(dec, &u, &e);
    let e_drift = ((he1 + hb1) - e0).abs() / e0.max(1e-30);
    let gauss = su3_max_gauss_deep(dec, &u, &e) / (amp + 1e-30);
    let (w_opt, r2) = fit_cos_omega(&ts, &qs, 0.5 * k0, 1.25 * k0);
    (w_opt / k0, r2, gauss, e_drift)
}

// =============================================================================
// 第 5 節：Audit 10A-1C — 三膠子非線性碰撞（SU(2) 與 SU(3) 活體結構常數實測）
// =============================================================================

#[inline]
fn wavepacket_link_val(
    dec: &FullDecComplex, eid: usize, center: Vec3, k_hat: Vec3, p_hat: Vec3,
    k0: f64, sigma: f64, amp: f64,
) -> f64 {
    let (va, vb) = dec.edges[eid];
    let dl = dec.points[vb].sub(dec.points[va]);
    let mid = dec.edge_mid[eid];
    let rel = mid.sub(center);
    let env = (-0.5 * rel.norm2() / (sigma * sigma)).exp();
    amp * p_hat.dot(dl) * env * (k0 * rel.dot(k_hat)).cos()
}

/// SU(2) 雙膠子波包正面對撞：col2 = 0 (對易空對照 T1+T1) 或 col2 = 1 (非對易 T1+T2 -> 自發生成 T3!)
fn collide_su2_gluons(
    dec: &FullDecComplex, amp: f64, non_abelian: bool, lam_max: f64,
) -> (f64, f64, f64) {
    let k_hat = Vec3::new(1.0, PHI, 0.0).unit();
    let (p1, p2) = orthonormal_basis(k_hat);
    let c1 = k_hat.scale(-1.5);
    let c2 = k_hat.scale( 1.5);
    let (k0, sigma) = (1.10, 0.95);

    let mut u: Vec<Su2> = (0..dec.n_e_int)
        .map(|eid| {
            let a1 = wavepacket_link_val(dec, eid, c1, k_hat, p1, k0, sigma, amp);
            let a2 = wavepacket_link_val(dec, eid, c2, k_hat, p2, k0, sigma, amp);
            let alg = if non_abelian { Vec3::new(a1, a2, 0.0) } else { Vec3::new(a1 + a2, 0.0, 0.0) };
            Su2::exp_alg(alg)
        })
        .collect();
    let mut e = vec![Vec3::zero(); dec.n_e_int];
    let mut force = vec![Vec3::zero(); dec.n_e_int];

    let (he0, hb0) = su2_energy(dec, &u, &e);
    let e0 = he0 + hb0;
    let dt = (0.90 / lam_max.sqrt()).min(0.022);
    let steps = (2.4 / dt).round() as usize;

    su2_kick(dec, &u, &mut e, 0.5 * dt, &mut force);
    for st in 1..=steps {
        su2_drift(&mut u, &e, dt);
        if st < steps { su2_kick(dec, &u, &mut e, dt, &mut force); }
        else { su2_kick(dec, &u, &mut e, 0.5 * dt, &mut force); }
    }
    let (he1, hb1) = su2_energy(dec, &u, &e);
    let e_drift = ((he1 + hb1) - e0).abs() / e0.max(1e-30);
    let gauss = su2_max_gauss_deep(dec, &u, &e) / (amp + 1e-30);

    // 量測內核 (r <= 3.5) 中第 3 色通道 E^(3) 之均方根色電場振幅
    let mut e3_sq = 0.0;
    for eid in 0..dec.n_e_int {
        if dec.edge_mid[eid].norm() <= 3.5 {
            e3_sq += dec.star1[eid] * e[eid].z * e[eid].z;
        }
    }
    (e3_sq.sqrt(), gauss, e_drift)
}

/// SU(3) 雙膠子波包正面對撞：輸入兩道波包的 Gell-Mann 索引 (ca, cb) 與觀測之目標生成色通道 ct
fn collide_su3_gluons(
    dec: &FullDecComplex, amp: f64, ca: usize, cb: usize, ct: usize, lam_max: f64,
) -> (f64, f64, f64) {
    let k_hat = Vec3::new(1.0, PHI, 0.0).unit();
    let (p1, p2) = orthonormal_basis(k_hat);
    let c1 = k_hat.scale(-1.5);
    let c2 = k_hat.scale( 1.5);
    let (k0, sigma) = (1.10, 0.95);

    let mut u: Vec<Mat3> = (0..dec.n_e_int)
        .map(|eid| {
            let a1 = wavepacket_link_val(dec, eid, c1, k_hat, p1, k0, sigma, amp);
            let a2 = wavepacket_link_val(dec, eid, c2, k_hat, p2, k0, sigma, amp);
            let mut coef = [0.0; 8];
            coef[ca] += a1;
            coef[cb] += a2;
            Mat3::exp_i_herm(Mat3::from_su3_alg(&coef))
        })
        .collect();
    let mut e = vec![Mat3::zero(); dec.n_e_int];
    let mut force = vec![Mat3::zero(); dec.n_e_int];

    let (he0, hb0) = su3_energy(dec, &u, &e);
    let e0 = he0 + hb0;
    let dt = (0.90 / lam_max.sqrt()).min(0.022);
    let steps = (2.4 / dt).round() as usize;

    su3_kick(dec, &u, &mut e, 0.5 * dt, &mut force);
    for st in 1..=steps {
        su3_drift(&mut u, &e, dt);
        if st < steps { su3_kick(dec, &u, &mut e, dt, &mut force); }
        else { su3_kick(dec, &u, &mut e, 0.5 * dt, &mut force); }
    }
    let (he1, hb1) = su3_energy(dec, &u, &e);
    let e_drift = ((he1 + hb1) - e0).abs() / e0.max(1e-30);
    let gauss = su3_max_gauss_deep(dec, &u, &e) / (amp + 1e-30);

    let mut et_sq = 0.0;
    for eid in 0..dec.n_e_int {
        if dec.edge_mid[eid].norm() <= 3.5 {
            let ec = e[eid].su3_comp(ct);
            et_sq += dec.star1[eid] * ec * ec;
        }
    }
    (et_sq.sqrt(), gauss, e_drift)
}

fn cv_pct(arr: &[f64]) -> f64 {
    let m = arr.iter().sum::<f64>() / arr.len() as f64;
    let v = arr.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / arr.len() as f64;
    100.0 * v.sqrt() / m.abs().max(1e-12)
}

// =============================================================================
// 第 6 節：主控流程與全動態裁決
// =============================================================================

fn main() {
    let t_start = Instant::now();
    println!("==========================================================================================");
    println!("E8 Planck lattice: Phase 10A module 1 - non-Abelian SU(2)/SU(3) Yang-Mills fields on a 3D E8->H3 quasicrystal");
    println!("==========================================================================================\n");

    // -------------------------------------------------------------------------
    // 建構 3D E8->H3 與等密度 Z^3 Primal-Dual DEC 複形
    // -------------------------------------------------------------------------
    let t_geo = Instant::now();
    let e8 = build_full_dec_complex(generate_e8_h3_points(9.4, 0.80), 7.2);
    let z3 = build_full_dec_complex(generate_cubic_points(9.4), 7.2);
    let lam_e8 = estimate_max_eigenvalue_l1(&e8);
    let lam_z3 = estimate_max_eigenvalue_l1(&z3);
    println!("[base geometry self-check] time {:.2} s (R_box = 9.4, R_int = 7.2)", t_geo.elapsed().as_secs_f64());
    println!("  E8 -> H3 | V = {:>4} (deep interior {:>4}) | E = {:>5} | F = {:>5} | a_eff = {:.5} | divergence {:.1e} | dual closure {:.1e}",
        e8.int_v.len(), e8.n_deep_int_v, e8.n_e_int, e8.face_int_edges.len(), e8.a_eff, e8.max_div_err, e8.max_dual_closure_err);
    println!("  Z^3 ctrl | V = {:>4} (deep interior {:>4}) | E = {:>5} | F = {:>5} | a_eff = {:.5} | divergence {:.1e} | dual closure {:.1e}\n",
        z3.int_v.len(), z3.n_deep_int_v, z3.n_e_int, z3.face_int_edges.len(), z3.a_eff, z3.max_div_err, z3.max_dual_closure_err);

    // -------------------------------------------------------------------------
    // [Audit 10A-1A] SU(2)/SU(3) 群代數與隨機局域規範變換精確不變性
    // -------------------------------------------------------------------------
    let mut rng = Rng::new(0x10A1_2026_E850_3321);
    // 1) SU(3) 群元素么正性、det=1 與 [T_1, T_2] = i T_3, [T_4, T_6] = (i/2) T_2 檢驗
    let u_rand = Mat3::random_su3(&mut rng);
    let err_unit = u_rand.dag().mul(u_rand).sub(Mat3::eye()).frob_norm();
    let err_det = u_rand.det().sub(Cpx::one()).norm2().sqrt();
    let gen = |a: usize| { let mut c = [0.0; 8]; c[a] = 1.0; Mat3::from_su3_alg(&c) };
    let comm12 = gen(0).mul(gen(1)).sub(gen(1).mul(gen(0))); // 應為 i T_3
    let t3 = gen(2);
    let mut i_t3 = Mat3::zero();
    for i in 0..3 { for j in 0..3 { i_t3.m[i][j] = Cpx::new(-t3.m[i][j].im, t3.m[i][j].re); } }
    let err_f123 = comm12.sub(i_t3).frob_norm();
    let comm46 = gen(3).mul(gen(5)).sub(gen(5).mul(gen(3))); // 應為 (i/2) T_2
    let t2 = gen(1);
    let mut half_i_t2 = Mat3::zero();
    for i in 0..3 { for j in 0..3 { half_i_t2.m[i][j] = Cpx::new(-0.5 * t2.m[i][j].im, 0.5 * t2.m[i][j].re); } }
    let err_f462 = comm46.sub(half_i_t2).frob_norm();
    assert!(err_unit < 1e-14 && err_det < 1e-14 && err_f123 < 1e-15 && err_f462 < 1e-15);

    // 2) E8->H3 複形上隨機局域 SU(2) 規範不變性（全深內域頂點獨立隨機 g_v ∈ SU(2)）
    let u2_orig: Vec<Su2> = (0..e8.n_e_int).map(|_| Su2::random(&mut rng)).collect();
    let e2_orig: Vec<Vec3> = (0..e8.n_e_int)
        .map(|_| Vec3::new(rng.next_f64(), rng.next_f64(), rng.next_f64())).collect();
    let g2_site: Vec<Su2> = (0..e8.points.len())
        .map(|v| if e8.is_deep_int_v[v] { Su2::random(&mut rng) } else { Su2::eye() }).collect();
    let u2_tr: Vec<Su2> = (0..e8.n_e_int)
        .map(|eid| { let (va, vb) = e8.edges[eid]; g2_site[va].mul(u2_orig[eid]).mul(g2_site[vb].dag()) }).collect();
    let e2_tr: Vec<Vec3> = (0..e8.n_e_int)
        .map(|eid| { let (va, _) = e8.edges[eid]; g2_site[va].dag().adj_dag_vec(e2_orig[eid]) }).collect();
    let (he2_0, hb2_0) = su2_energy(&e8, &u2_orig, &e2_orig);
    let (he2_1, hb2_1) = su2_energy(&e8, &u2_tr, &e2_tr);
    let rel_g2 = ((he2_1 - he2_0).abs() / he2_0).max((hb2_1 - hb2_0).abs() / hb2_0);

    // 3) E8->H3 複形上隨機局域 SU(3) 規範不變性（全深內域頂點獨立隨機 g_v ∈ SU(3)）
    let u3_orig: Vec<Mat3> = (0..e8.n_e_int).map(|_| Mat3::random_su3(&mut rng)).collect();
    let e3_orig: Vec<Mat3> = (0..e8.n_e_int).map(|_| {
        let mut c = [0.0; 8]; for v in &mut c { *v = rng.next_f64(); } Mat3::from_su3_alg(&c)
    }).collect();
    let g3_site: Vec<Mat3> = (0..e8.points.len())
        .map(|v| if e8.is_deep_int_v[v] { Mat3::random_su3(&mut rng) } else { Mat3::eye() }).collect();
    let u3_tr: Vec<Mat3> = (0..e8.n_e_int)
        .map(|eid| { let (va, vb) = e8.edges[eid]; g3_site[va].mul(u3_orig[eid]).mul(g3_site[vb].dag()) }).collect();
    let e3_tr: Vec<Mat3> = (0..e8.n_e_int)
        .map(|eid| { let (va, _) = e8.edges[eid]; g3_site[va].mul(e3_orig[eid]).mul(g3_site[va].dag()) }).collect();
    let (he3_0, hb3_0) = su3_energy(&e8, &u3_orig, &e3_orig);
    let (he3_1, hb3_1) = su3_energy(&e8, &u3_tr, &e3_tr);
    let rel_g3 = ((he3_1 - he3_0).abs() / he3_0).max((hb3_1 - hb3_0).abs() / hb3_0);
    let ok_1a = rel_g2 < 1e-13 && rel_g3 < 1e-13;

    println!("[Audit 10A-1A] SU(2)/SU(3) group algebra and random local gauge invariance on the E8 quasicrystal");
    println!("  SU(3) group self-check: ||U^dag U - I|| = {:.2e} | |det(U)-1| = {:.2e} | [T1,T2] err {:.1e} | [T4,T6] err {:.1e}",
        err_unit, err_det, err_f123, err_f462);
    println!("  local gauge invariance ({} deep-interior vertices, independent random transformations):", e8.n_deep_int_v);
    println!("    SU(2) max(|dH_E|/H_E, |dH_B|/H_B) = {:.2e} (threshold < 1e-13)", rel_g2);
    println!("    SU(3) max(|dH_E|/H_E, |dH_B|/H_B) = {:.2e} (threshold < 1e-13)", rel_g3);
    println!("  => 10A-1A verdict: {}\n", if ok_1a { "PASS" } else { "FAIL" });

    // -------------------------------------------------------------------------
    // [Audit 10A-1B] 非阿貝爾高斯律守恆、膠子共光錐 (SU2/SU3) 與 5 向圓度對決
    // -------------------------------------------------------------------------
    let t_1b = Instant::now();
    println!("[Audit 10A-1B] weak-field linearized gluon light cone (k0 = 0.45, 0.70), non-Abelian Gauss law, and 5-direction roundness");
    let k_golden = Vec3::new(1.0, PHI, 0.0).unit();
    let (p1g, _) = orthonormal_basis(k_golden);
    let (v2_45, r2_2_45, g2_45, ed2_45) = measure_su2_linear_vph(&e8, k_golden, p1g, 0.45, 2.0, lam_e8);
    let (v3_45, r2_3_45, g3_45, ed3_45) = measure_su3_linear_vph(&e8, k_golden, p1g, 0.45, 2.0, lam_e8);
    let (v2_70, _, g2_70, _)            = measure_su2_linear_vph(&e8, k_golden, p1g, 0.70, 2.0, lam_e8);
    let (v3_70, _, g3_70, _)            = measure_su3_linear_vph(&e8, k_golden, p1g, 0.70, 2.0, lam_e8);
    let (vz_45, _, gz_45, _)            = measure_su2_linear_vph(&z3, k_golden, p1g, 0.45, 2.0, lam_z3);
    let (vz_70, _, _, _)                = measure_su2_linear_vph(&z3, k_golden, p1g, 0.70, 2.0, lam_z3);

    // k0^2 -> 0 Richardson 紅外外推
    let extrap = |v45: f64, v70: f64| (0.70_f64.powi(2) * v45 - 0.45_f64.powi(2) * v70) / (0.70_f64.powi(2) - 0.45_f64.powi(2));
    let v2_0 = extrap(v2_45, v2_70);
    let v3_0 = extrap(v3_45, v3_70);
    let vz_0 = extrap(vz_45, vz_70);
    let diff_23 = (v2_45 - v3_45).abs().max((v2_70 - v3_70).abs());

    println!("  [weak-field light cone and non-Abelian Gauss law (along the golden non-axis, r_core = 2.0)]");
    println!("  ------------------------------------------------------------------------------------------");
    println!("  group/lattice   | v(0.45)  | v(0.70)  | v(0) extrap | fit R² | non-Abelian Gauss residual | energy drift");
    println!("  ------------------------------------------------------------------------------------------");
    println!("  E8  SU(2) weak  | {:>8.5} | {:>8.5} | {:>9.5} | {:.5} | {:>16.2e} | {:.2e}",
        v2_45, v2_70, v2_0, r2_2_45, g2_45.max(g2_70), ed2_45);
    println!("  E8  SU(3) strong| {:>8.5} | {:>8.5} | {:>9.5} | {:.5} | {:>16.2e} | {:.2e}",
        v3_45, v3_70, v3_0, r2_3_45, g3_45.max(g3_70), ed3_45);
    println!("  Z^3 SU(2) ctrl  | {:>8.5} | {:>8.5} | {:>9.5} |   ---   | {:>16.2e} |   ---",
        vz_45, vz_70, vz_0, gz_45);
    println!("  ------------------------------------------------------------------------------------------");
    println!("  SU(2) vs SU(3) IR light-cone difference = {:.2e} (threshold < 1e-4); E8 extrapolated v_gluon(0) = {:.5} (reference c = 1.000)",
        diff_23, v3_0);

    // 5 方向膠子光錐圓度對決 (k0 = 0.70, SU(2) 代表雙偏振均值)
    let dirs_5: [(&str, Vec3); 5] = [
        ("X-axis  (1,0,0)", Vec3::new(1.0, 0.0, 0.0).unit()),
        ("face-diag (1,1,0)", Vec3::new(1.0, 1.0, 0.0).unit()),
        ("body-diag (1,1,1)", Vec3::new(1.0, 1.0, 1.0).unit()),
        ("golden-axis (1,phi,0)", Vec3::new(1.0, PHI, 0.0).unit()),
        ("generic (.4,.7,.6)", Vec3::new(0.41, 0.73, 0.55).unit()),
    ];
    let mut e8_v5 = Vec::new();
    let mut z3_v5 = Vec::new();
    println!("\n  [5-direction non-Abelian gluon light-cone roundness stress test (k0 = 0.70, two-polarization mean)]");
    println!("  ------------------------------------------------------------------");
    println!("  direction              |  E8 v_gluon |  Z^3 v_gluon | E8 pol.diff%");
    println!("  ------------------------------------------------------------------");
    for (dname, dvec) in &dirs_5 {
        let (pa, pb) = orthonormal_basis(*dvec);
        let (ea, _, _, _) = measure_su2_linear_vph(&e8, *dvec, pa, 0.70, 2.0, lam_e8);
        let (eb, _, _, _) = measure_su2_linear_vph(&e8, *dvec, pb, 0.70, 2.0, lam_e8);
        let (za, _, _, _) = measure_su2_linear_vph(&z3, *dvec, pa, 0.70, 2.0, lam_z3);
        let (zb, _, _, _) = measure_su2_linear_vph(&z3, *dvec, pb, 0.70, 2.0, lam_z3);
        let em = 0.5 * (ea + eb);
        let zm = 0.5 * (za + zb);
        e8_v5.push(em);
        z3_v5.push(zm);
        // 方向名最長是 "golden-axis (1,phi,0)" = 21 字元；欄寬必須 >= 21 才不會把 | 推歪
        println!("  {:<22} | {:>11.5} | {:>12.5} | {:>9.4}%", dname, em, zm, 100.0 * (ea - eb).abs() / em);
    }
    let cv_e8 = cv_pct(&e8_v5);
    let cv_z3 = cv_pct(&z3_v5);
    let ok_1b = g2_45.max(g3_45) < 1e-12 && diff_23 < 1e-4 && (v3_0 - 1.0).abs() < 0.015 && cv_e8 < cv_z3;
    println!("  ------------------------------------------------------------------");
    println!("  5-dir roundness CV: E8 = {:.4}% vs Z^3 = {:.4}% (E8 better by {:.1}x) | time {:.2} s",
        cv_e8, cv_z3, cv_z3 / cv_e8.max(1e-12), t_1b.elapsed().as_secs_f64());
    println!("  => 10A-1B verdict: {}\n", if ok_1b { "PASS" } else { "CHECK" });

    // -------------------------------------------------------------------------
    // [Audit 10A-1C] 三膠子非線性碰撞（光波不互撞 vs 膠子自發生成第 3 色荷）
    // -------------------------------------------------------------------------
    let t_1c = Instant::now();
    println!("[Audit 10A-1C] non-Abelian three-gluon head-on collision (E8->H3, golden axis, orthogonal polarizations p1 perp p2, r_core = 3.5)");
    let (ctrl2, g_ctrl2, _) = collide_su2_gluons(&e8, 0.20, false, lam_e8);
    let (ctrl3, g_ctrl3, _) = collide_su3_gluons(&e8, 0.20, 0, 0, 2, lam_e8);
    println!("  [null control - commuting colour charge T1 + T1 @ A = 0.20]");
    println!("    SU(2) 3rd colour channel ||E^(3)|| = {:.2e} (Gauss residual {:.2e})", ctrl2, g_ctrl2);
    println!("    SU(3) 3rd colour channel ||E^(3)|| = {:.2e} (Gauss residual {:.2e})", ctrl3, g_ctrl3);

    println!("\n  [non-commuting gluon head-on collision: SU(2) W1+W2->W3 and SU(3) λ1+λ2->λ3 vs λ4+λ6->λ2]");
    println!("  ----------------------------------------------------------------------------------------------------");
    println!("   amplitude A | SU(2) ||E3|| | SU(3) A(λ1+λ2->λ3) | SU(3) B(λ4+λ6->λ2) | B/A ratio (theory 0.5) | max Gauss residual");
    println!("  ----------------------------------------------------------------------------------------------------");
    let amps = [0.05_f64, 0.10, 0.20, 0.40];
    let mut s2_amps = Vec::new();
    let mut s3a_amps = Vec::new();
    let mut ratio_ba_low = 0.0_f64;
    let mut max_g_coll = 0.0_f64;

    for (idx, &amp) in amps.iter().enumerate() {
        let (e2_3, g2, _)  = collide_su2_gluons(&e8, amp, true, lam_e8);
        let (e3_a, g3a, _) = collide_su3_gluons(&e8, amp, 0, 1, 2, lam_e8); // λ1 + λ2 -> λ3 (f = 1)
        let (e3_b, g3b, _) = collide_su3_gluons(&e8, amp, 3, 5, 1, lam_e8); // λ4 + λ6 -> λ2 (f = 1/2)
        let r_ba = e3_b / e3_a.max(1e-30);
        if idx == 0 { ratio_ba_low = r_ba; }
        let mg = g2.max(g3a).max(g3b);
        max_g_coll = max_g_coll.max(mg);
        s2_amps.push(e2_3);
        s3a_amps.push(e3_a);
        println!("  {:>7.2} | {:>12.5e} | {:>18.5e} | {:>18.5e} | {:>17.5} | {:>12.2e}",
            amp, e2_3, e3_a, e3_b, r_ba, mg);
    }
    println!("  ----------------------------------------------------------------------------------------------------");

    // 計算小振幅區 (A = 0.05 -> 0.10 -> 0.20) 雙線性標度指數 p（||E^(3)|| ∝ A^p，理論 p = 2.00）
    let p_su2 = (s2_amps[1] / s2_amps[0]).ln() / (amps[1] / amps[0]).ln();
    let p_su3 = (s3a_amps[1] / s3a_amps[0]).ln() / (amps[1] / amps[0]).ln();
    let ok_1c = ctrl2 < 1e-14 && ctrl3 < 1e-14
        && (p_su2 - 2.0).abs() < 0.05 && (p_su3 - 2.0).abs() < 0.05
        && (ratio_ba_low - 0.5).abs() < 0.01
        && max_g_coll < 1e-12;

    println!("  three-gluon bilinear scaling exponent (A=0.05->0.10, theory 2.000): SU(2) p = {:.4} | SU(3) p = {:.4}", p_su2, p_su3);
    println!("  SU(3) structure-constant ratio measured live: f_462 / f_123 = {:.5} (theory 0.50000, error {:+.3}%)",
        ratio_ba_low, 100.0 * (ratio_ba_low - 0.5) / 0.5);
    println!("  max non-Abelian Gauss residual over the whole strong-field collision = {:.2e} | time {:.2} s", max_g_coll, t_1c.elapsed().as_secs_f64());
    println!("  => 10A-1C verdict: {}\n", if ok_1c { "PASS" } else { "CHECK" });

    // -------------------------------------------------------------------------
    // 最終總裁決
    // -------------------------------------------------------------------------
    let all_pass = ok_1a && ok_1b && ok_1c;
    println!("==========================================================================================");
    println!("[Phase 10A module 1 final verdict] total time {:.2} s", t_start.elapsed().as_secs_f64());
    println!("  1) 10A-1A SU(2)/SU(3) group algebra and E8 local gauge invariance: {}", if ok_1a { "PASS" } else { "CHECK" });
    println!("  2) 10A-1B non-Abelian Gauss law, gluon light cone and 5-dir roundness: {}", if ok_1b { "PASS" } else { "CHECK" });
    println!("  3) 10A-1C three-gluon nonlinear collision and f_462/f_123: {}", if ok_1c { "PASS" } else { "CHECK" });
    println!("  => overall verdict: {}", if all_pass {
        "PASS - non-Abelian SU(2)/SU(3) Yang-Mills fields on a 3D E8->H3 quasicrystal!"
    } else {
        "CHECK - see the failing sub-items above."
    });
    println!("  Note (honest boundary): this establishes that a non-periodic E8 DEC complex carries non-Abelian Yang-Mills dynamics and gluon self-collisions;");
    println!("                  the gauge group is assigned explicitly to links and is not dynamically derived from E8 breaking; quark confinement is in 10A-m2.");
    println!("==========================================================================================");
}