//! ============================================================================
//! E8 普朗克晶格：觀察者黑洞湧現宇宙 Phase 1 MVP 驗證引擎
//! ============================================================================
//! 零外部依賴，直接使用 rustc 編譯執行：
//!     rustc -O e8_planck_mvp.rs -o e8_planck_mvp && ./e8_planck_mvp
//!
//! 本程式嚴格落實《E8 普朗克晶格計算框架規格書 (v1.0)》的 Phase 1 核心任務：
//! 1. 精確二次代數整數環 Z[phi]（使用 i64 儲存、i128 精確判號），杜絕視窗邊界浮點漂移。
//! 2. 利用 Icosian 環構造 E8 晶格：
//!    - 驗證 8 個簡單根的 Gram 矩陣嚴格等於 E8 Cartan 矩陣。
//!    - 透過 BFS 展開驗證前 4 層殼點數精準吻合模形式 Theta_{E8}(tau) = E4(tau)：
//!      1, 240, 2160, 6720。
//! 3. 實作零誤差 E8 -> H4 (4D) 準晶切割投影，以及原生空間切片 q0 = 0 的
//!    E8 ∩ {q0=0} = D6 -> H3 (3D 二十面體) 準晶投影。
//! 4. 建立同等體積、同等點密度的立方晶格對照組 (Z^3 與 Z^4)，執行統一測試管線：
//!    - 平面波數值色散關係與方向各向異性殘差 delta_c(k_hat) / c
//!    - 勞倫茲破缺展開係數 (eta_1 奇次宇稱檢查、eta_2 二階色散檢查)
//!    - Phase 1.5：統一 CSR 幾何加權拉普拉斯（Raw 鍵圖 vs. Coifman-Lafon 密度正規化高斯核）
//!    - Phase 1.5：隨機 Bulk 熱源去樞紐譜維度流 d_s(sigma)
//!    - Phase 1.5：3D 真實時域 Velocity-Verlet 球面波前圓度與定向波包群速度 PK
//!    - Phase 1.6：精確 3D Voronoi 凸多面體裁切與 DEC 餘切/對偶面拉普拉斯（w_ij = A_ij / d_ij, m_i = V_i）
//!    - Phase 2 / 2.1：DEC 量子標量場基態 Block-Chebyshev 求解器、16 一般觀察者系綜面積律與 κ ± σ 定標
//! ============================================================================

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::ops::{Add, Mul, Neg, Sub};
use std::time::Instant;

// ----------------------------------------------------------------------------
// 數學常數：黃金比例與 E8 -> H4 雙子空間縮放因子
// ----------------------------------------------------------------------------
// 對於 Icosian 向量 q，令其四維歐氏範數平方 N(q) = A + B*phi ∈ Z[phi]。
// 為了讓 8 維範數平方滿足 ||v||_E8^2 = c_par^2 * N(q) + c_perp^2 * N(q_conj) = 2A，
// 解線性方程組可得唯一正縮放常數：
//     c_par^2  = 2 / (sqrt(5) * phi)
//     c_perp^2 = 2 * phi / sqrt(5) = phi^2 * c_par^2
// ----------------------------------------------------------------------------

fn golden_ratio() -> f64 {
    0.5 * (1.0 + 5.0_f64.sqrt())
}

fn c_par_scale() -> f64 {
    let phi = golden_ratio();
    (2.0 / (5.0_f64.sqrt() * phi)).sqrt()
}

fn c_perp_scale() -> f64 {
    let phi = golden_ratio();
    (2.0 * phi / 5.0_f64.sqrt()).sqrt()
}

// ============================================================================
// 第一部分：精確代數整數環 Z[phi] = { a + b*phi | a, b ∈ Z }
// ============================================================================

/// 表示代數整數 a + b * phi，其中 phi^2 = phi + 1。
/// 由於 phi 為無理數，(a, b) 的整數表示是全局唯一的，可直接作為 HashMap 鍵值。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZPhi {
    a: i64,
    b: i64,
}

impl ZPhi {
    const ZERO: Self = Self { a: 0, b: 0 };
    const ONE: Self = Self { a: 1, b: 0 };
    const TWO: Self = Self { a: 2, b: 0 };
    const PHI: Self = Self { a: 0, b: 1 };
    /// phi^{-1} = phi - 1
    const INV_PHI: Self = Self { a: -1, b: 1 };

    #[inline]
    const fn new(a: i64, b: i64) -> Self {
        Self { a, b }
    }

    /// Galois 共軛映射：phi -> 1 - phi = -phi^{-1}
    /// (a + b*phi) -> a + b*(1 - phi) = (a + b) - b*phi
    #[inline]
    const fn conj(self) -> Self {
        Self {
            a: self.a + self.b,
            b: -self.b,
        }
    }

    /// 轉換為雙精度浮點數（僅於最終輸出、波傳播與幾何視覺化階段使用）
    #[inline]
    fn to_f64(self) -> f64 {
        (self.a as f64) + (self.b as f64) * golden_ratio()
    }

    /// 精確判斷 a + b*phi 與 0 的大小關係（完全無浮點誤差）：
    /// a + b*phi = ((2a + b) + b*sqrt(5)) / 2
    /// 令 u = 2a + b, v = b (轉為 i128 防止平方溢位)，比較 u + v*sqrt(5) 與 0。
    #[inline]
    fn cmp_zero(self) -> Ordering {
        let u: i128 = 2 * (self.a as i128) + (self.b as i128);
        let v: i128 = self.b as i128;

        if u == 0 && v == 0 {
            return Ordering::Equal;
        }
        if u >= 0 && v >= 0 {
            return Ordering::Greater;
        }
        if u <= 0 && v <= 0 {
            return Ordering::Less;
        }

        // u 與 v 異號時，平方比較 u^2 與 5*v^2（因 sqrt(5) 無理，兩者絕不相等）
        let u2 = u * u;
        let five_v2 = 5 * v * v;
        if u > 0 {
            if u2 > five_v2 {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        } else if five_v2 > u2 {
            Ordering::Greater
        } else {
            Ordering::Less
        }
    }
}

impl Add for ZPhi {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            a: self.a + rhs.a,
            b: self.b + rhs.b,
        }
    }
}

impl Sub for ZPhi {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            a: self.a - rhs.a,
            b: self.b - rhs.b,
        }
    }
}

impl Neg for ZPhi {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            a: -self.a,
            b: -self.b,
        }
    }
}

impl Mul for ZPhi {
    type Output = Self;
    /// (a1 + b1*phi)(a2 + b2*phi) = (a1*a2 + b1*b2) + (a1*b2 + b1*a2 + b1*b2)*phi
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.b * rhs.b,
            b: self.a * rhs.b + self.b * rhs.a + self.b * rhs.b,
        }
    }
}

impl PartialOrd for ZPhi {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ZPhi {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        (*self - *other).cmp_zero()
    }
}

// ============================================================================
// 第二部分：Icosian 向量表示（儲存 2*q ∈ Z[phi]^4，全程無分母）與 E8 結構
// ============================================================================

/// 儲存放大兩倍後的四維 Icosian 座標：v = 2*q = (x0, x1, x2, x3) ∈ Z[phi]^4。
/// 所有 E8 格點（包含半整數旋量根）放大 2 倍後皆為純 Z[phi] 整數座標。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Icosian2x([ZPhi; 4]);

impl Icosian2x {
    const ZERO: Self = Self([ZPhi::ZERO; 4]);

    #[inline]
    const fn new(c0: ZPhi, c1: ZPhi, c2: ZPhi, c3: ZPhi) -> Self {
        Self([c0, c1, c2, c3])
    }

    #[inline]
    fn scale_phi(self) -> Self {
        Self([
            self.0[0] * ZPhi::PHI,
            self.0[1] * ZPhi::PHI,
            self.0[2] * ZPhi::PHI,
            self.0[3] * ZPhi::PHI,
        ])
    }

    /// 計算 4 * (q1 · q2) ∈ Z[phi]
    #[inline]
    fn dot_4x(self, other: Self) -> ZPhi {
        self.0[0] * other.0[0]
            + self.0[1] * other.0[1]
            + self.0[2] * other.0[2]
            + self.0[3] * other.0[3]
    }

    /// 計算平行空間未縮放範數平方：4 * N(q) ∈ Z[phi]
    /// 真實歐氏距離平方為 ||P_par(v)||^2 = (c_par^2 / 4) * norm_sq_par_4x()
    #[inline]
    fn norm_sq_par_4x(self) -> ZPhi {
        self.dot_4x(self)
    }

    /// 計算垂直內部空間未縮放範數平方：4 * N(q_conj) = conj(4 * N(q)) ∈ Z[phi]
    /// 真實歐氏距離平方為 ||P_perp(v)||^2 = (c_perp^2 / 4) * norm_sq_perp_4x()
    #[inline]
    fn norm_sq_perp_4x(self) -> ZPhi {
        self.norm_sq_par_4x().conj()
    }

    /// 精確 E8 內積：<v1, v2>_{E8} = 2 * A，其中 q1 · q2 = A + B*phi。
    /// 因為 dot_4x = 4*A + 4*B*phi，故 E8 內積恆等於 dot_4x.a / 2。
    #[inline]
    fn e8_inner(self, other: Self) -> i64 {
        let d = self.dot_4x(other);
        debug_assert!(d.a % 2 == 0, "E8 lattice-point inner product: the 4A term must be even");
        d.a / 2
    }

    /// 精確 E8 範數平方：||v||_{E8}^2 ∈ 2Z_{\ge 0}
    #[inline]
    fn e8_norm_sq(self) -> i64 {
        self.e8_inner(self)
    }

    /// 投影至物理平行空間 E_par ⊂ R^4
    #[inline]
    fn to_par_4d(self) -> [f64; 4] {
        let s = 0.5 * c_par_scale();
        [
            s * self.0[0].to_f64(),
            s * self.0[1].to_f64(),
            s * self.0[2].to_f64(),
            s * self.0[3].to_f64(),
        ]
    }

    /// 投影至內部垂直空間 E_perp ⊂ R^4
    #[inline]
    fn to_perp_4d(self) -> [f64; 4] {
        let s = 0.5 * c_perp_scale();
        [
            s * self.0[0].conj().to_f64(),
            s * self.0[1].conj().to_f64(),
            s * self.0[2].conj().to_f64(),
            s * self.0[3].conj().to_f64(),
        ]
    }
}

impl Add for Icosian2x {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl Sub for Icosian2x {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}

/// 4 個元素的全部 12 個偶排列（用於生成 96 個黃金比例單位 Icosian）
const EVEN_PERMS_4: [[usize; 4]; 12] = [
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 2, 1, 0],
];

/// 生成全部 120 個單位 Icosian（600-cell 頂點，對應 E8 中平行步長較短的 120 條根）
fn generate_unit_icosians() -> Vec<Icosian2x> {
    let mut roots = Vec::with_capacity(120);

    // 1. 8 個軸向根：(±2, 0, 0, 0) 之排列
    for axis in 0..4 {
        for &sign in &[ZPhi::TWO, -ZPhi::TWO] {
            let mut v = [ZPhi::ZERO; 4];
            v[axis] = sign;
            roots.push(Icosian2x(v));
        }
    }

    // 2. 16 個半整數根：(±1, ±1, ±1, ±1)
    for mask in 0..16u8 {
        let mut v = [ZPhi::ZERO; 4];
        for i in 0..4 {
            v[i] = if (mask >> i) & 1 == 0 {
                ZPhi::ONE
            } else {
                -ZPhi::ONE
            };
        }
        roots.push(Icosian2x(v));
    }

    // 3. 96 個黃金比例根：(±phi, ±1, ±phi^{-1}, 0) 之偶排列
    let base = [ZPhi::PHI, ZPhi::ONE, ZPhi::INV_PHI, ZPhi::ZERO];
    for perm in &EVEN_PERMS_4 {
        for sign_mask in 0..8u8 {
            let mut v = [ZPhi::ZERO; 4];
            for pos in 0..4 {
                let src = perm[pos];
                let val = base[src];
                v[pos] = if src == 3 {
                    ZPhi::ZERO
                } else if (sign_mask >> src) & 1 == 0 {
                    val
                } else {
                    -val
                };
            }
            roots.push(Icosian2x(v));
        }
    }

    assert_eq!(roots.len(), 120);
    roots
}

/// 生成 E8 全部 240 個根向量：
/// - 前 120 個為單位 Icosian（短平行鍵、長垂直鍵）
/// - 後 120 個為 phi 倍單位 Icosian（長平行鍵、短垂直鍵）
fn generate_e8_roots() -> (Vec<Icosian2x>, Vec<Icosian2x>) {
    let short_par = generate_unit_icosians();
    let long_par: Vec<Icosian2x> = short_par.iter().map(|&r| r.scale_phi()).collect();

    let mut all = Vec::with_capacity(240);
    all.extend_from_slice(&short_par);
    all.extend_from_slice(&long_par);

    // 驗證唯一性與 E8 範數恆等式 ||P_par||^2 + ||P_perp||^2 == ||v||_E8^2 == 2
    let uniq: HashSet<Icosian2x> = all.iter().copied().collect();
    assert_eq!(uniq.len(), 240, "E8 root-vector count must be exactly 240");

    for &r in &all {
        assert_eq!(r.e8_norm_sq(), 2, "E8 root norm square must equal 2");
        let p = r.to_par_4d();
        let q = r.to_perp_4d();
        let norm8: f64 =
            p.iter().map(|x| x * x).sum::<f64>() + q.iter().map(|x| x * x).sum::<f64>();
        assert!(
            (norm8 - 2.0).abs() < 1e-12,
            "8D orthogonal-projection norm-conservation check failed: {}",
            norm8
        );
    }

    (short_par, all)
}

/// 數學自檢 1 & 2：
/// (A) 驗證 H4 簡單根與其 phi 倍構成的 8 個向量嚴格給出 E8 Cartan 矩陣。
/// (B) 透過 BFS 展開驗證 E8 前 4 層球殼點數精準吻合模形式 Theta_{E8}(tau) = E4(tau)。
fn verify_e8_cartan_and_modular_shells(all_roots: &[Icosian2x]) {
    println!("=========================================================================");
    println!("[Self-check stage] E8 algebraic structure, Cartan matrix and modular form Theta_{{E8}}(tau) = E4(tau)");
    println!("=========================================================================");

    // H4 的 4 個簡單根（放大 2 倍儲存）
    let r1 = Icosian2x::new(ZPhi::TWO, ZPhi::ZERO, ZPhi::ZERO, ZPhi::ZERO);
    let r2 = Icosian2x::new(-ZPhi::ONE, -ZPhi::ONE, -ZPhi::ONE, -ZPhi::ONE);
    let r3 = Icosian2x::new(ZPhi::ZERO, ZPhi::TWO, ZPhi::ZERO, ZPhi::ZERO);
    let r4 = Icosian2x::new(ZPhi::ZERO, -ZPhi::PHI, ZPhi::INV_PHI, ZPhi::ONE);

    // 排列為標準 E8 Dynkin 圖順序：主鏈 0-1-2-3-4-5-6，分支 7 接在節點 2 上
    let basis = [
        r1.scale_phi(),
        r2.scale_phi(),
        r3.scale_phi(),
        r4.scale_phi(),
        r3,
        r2,
        r1,
        r4,
    ];

    let expected_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (2, 7)];
    for i in 0..8 {
        for j in 0..8 {
            let g = basis[i].e8_inner(basis[j]);
            let exp = if i == j {
                2
            } else if expected_edges.contains(&(i, j)) || expected_edges.contains(&(j, i)) {
                -1
            } else {
                0
            };
            assert_eq!(
                g, exp,
                "E8 Cartan matrix element ({}, {}) expected {} but got {}",
                i, j, exp, g
            );
        }
    }
    println!("  [PASS] Gram matrix of the 8-dimensional Icosian basis strictly equals the E8 Cartan matrix (det = 1).");

    // 驗證模形式前 4 層球殼計數：240 * sigma_3(n) => [1, 240, 2160, 6720]
    // 數學上可證明任意範數平方 <= 6 的 E8 向量，與某個範數平方 <= 4 的向量僅差一條根。
    let t0 = Instant::now();
    let mut visited: HashSet<Icosian2x> = HashSet::with_capacity(12000);
    let mut queue: VecDeque<Icosian2x> = VecDeque::new();
    let mut shell_counts = [0usize; 4]; // n = 0, 1, 2, 3 對應 norm^2 = 0, 2, 4, 6

    visited.insert(Icosian2x::ZERO);
    queue.push_back(Icosian2x::ZERO);
    shell_counts[0] = 1;

    while let Some(curr) = queue.pop_front() {
        let curr_n2 = curr.e8_norm_sq();
        if curr_n2 > 4 {
            continue;
        }
        for &r in all_roots {
            let nxt = curr + r;
            let n2 = nxt.e8_norm_sq();
            if n2 <= 6 && visited.insert(nxt) {
                shell_counts[(n2 / 2) as usize] += 1;
                if n2 <= 4 {
                    queue.push_back(nxt);
                }
            }
        }
    }

    let expected_shells = [1usize, 240, 2160, 6720];
    assert_eq!(
        shell_counts, expected_shells,
        "E8 shell counts do not match the E4(tau) coefficients!"
    );
    println!(
        "  [PASS] Theta_{{E8}}(tau) = 1 + {}q + {}q^2 + {}q^3 + ... exactly matches E4(tau) (time {:.1} ms)",
        shell_counts[1],
        shell_counts[2],
        shell_counts[3],
        t0.elapsed().as_secs_f64() * 1000.0
    );
    println!(
        "  [INFO] short parallel root bond length L_short = {:.6}, corresponding perpendicular step = {:.6}\n",
        c_par_scale(),
        c_perp_scale()
    );
}

// ============================================================================
// 第三部分：統一晶格切片資料結構與精確切割投影生成器
// ============================================================================

/// 統一表示 3D 或 4D 的有限離散時空／空間點集與其對稱鍵結圖
struct LatticePatch {
    name: String,
    dim: usize,
    /// 所有頂點在物理空間的歐氏座標（3D 時第 4 分量固定為 0.0）
    coords: Vec<[f64; 4]>,
    /// 無向鄰接表（每個頂點的最近鄰索引）
    adj: Vec<Vec<usize>>,
    /// 球形區域半徑 R_par
    radius: f64,
    /// 由體積與點數計算出的等效平均格距 a_eff = (V / N)^(1/d)
    a_eff: f64,
}

impl LatticePatch {
    /// 回傳位於球體內部（遠離邊界）的 Bulk 頂點索引，消除邊界截斷效應
    fn bulk_indices(&self, frac: f64) -> Vec<usize> {
        let r_lim2 = (self.radius * frac).powi(2);
        self.coords
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let r2: f64 = p[..self.dim].iter().map(|x| x * x).sum();
                if r2 <= r_lim2 && !self.adj[i].is_empty() {
                    Some(i)
                } else {
                    None
                }
            })
            .collect()
    }
}

fn ball_volume(dim: usize, r: f64) -> f64 {
    match dim {
        3 => (4.0 / 3.0) * PI * r.powi(3),
        4 => 0.5 * PI * PI * r.powi(4),
        _ => panic!("only 3D and 4D are supported"),
    }
}

/// 透過精確 Z[phi] 視窗條件生成 E8 準晶體（dim=4 對應 E8->H4，dim=3 對應 q0=0 之 D6->H3 切片）
fn build_e8_quasicrystal(
    name: &str,
    dim: usize,
    all_roots: &[Icosian2x],
    short_par_roots: &[Icosian2x],
    par_thresh_4x: ZPhi,
    perp_thresh_4x: ZPhi,
) -> LatticePatch {
    // 篩選屬於目標維度的根向量（3D 切片強制 q0 = 0）
    let bfs_roots: Vec<Icosian2x> = if dim == 4 {
        all_roots.to_vec()
    } else {
        all_roots
            .iter()
            .copied()
            .filter(|r| r.0[0] == ZPhi::ZERO)
            .collect()
    };
    let bond_roots: Vec<Icosian2x> = if dim == 4 {
        short_par_roots.to_vec()
    } else {
        short_par_roots
            .iter()
            .copied()
            .filter(|r| r.0[0] == ZPhi::ZERO)
            .collect()
    };

    // 步驟 1：使用全部 BFS 根向量（含短垂直步長根）確保視窗內點集完全連通、無孤島
    let mut index_map: HashMap<Icosian2x, usize> = HashMap::new();
    let mut points_exact: Vec<Icosian2x> = Vec::new();
    let mut queue: VecDeque<Icosian2x> = VecDeque::new();

    index_map.insert(Icosian2x::ZERO, 0);
    points_exact.push(Icosian2x::ZERO);
    queue.push_back(Icosian2x::ZERO);

    while let Some(curr) = queue.pop_front() {
        for &r in &bfs_roots {
            let nxt = curr + r;
            // 關鍵：視窗與物理球半徑判定 100% 採用精確 Z[phi] 代數不等式，零浮點誤差
            if nxt.norm_sq_perp_4x() <= perp_thresh_4x
                && nxt.norm_sq_par_4x() <= par_thresh_4x
                && !index_map.contains_key(&nxt)
            {
                let id = points_exact.len();
                index_map.insert(nxt, id);
                points_exact.push(nxt);
                queue.push_back(nxt);
            }
        }
    }

    // 步驟 2：建立物理座標與 O(N) 原生短平行鍵（等鍵長 L_short）鄰接圖
    let n = points_exact.len();
    let mut coords = Vec::with_capacity(n);
    let mut adj = vec![Vec::new(); n];

    for (i, &p) in points_exact.iter().enumerate() {
        let p4 = p.to_par_4d();
        let c = if dim == 4 {
            p4
        } else {
            // 3D 切片取 (q1, q2, q3)，確保第 4 軸歸零
            [p4[1], p4[2], p4[3], 0.0]
        };
        coords.push(c);

        for &b in &bond_roots {
            if let Some(&j) = index_map.get(&(p + b)) {
                adj[i].push(j);
            }
        }
    }

    let r_par = (0.25 * c_par_scale().powi(2) * par_thresh_4x.to_f64()).sqrt();
    let vol = ball_volume(dim, r_par);
    let a_eff = (vol / (n as f64)).powf(1.0 / (dim as f64));

    LatticePatch {
        name: name.to_string(),
        dim,
        coords,
        adj,
        radius: r_par,
        a_eff,
    }
}

/// 建立同等體積、同等點密度的標準立方晶格（Z^3 或 Z^4）作為嚴格對照組
fn build_cubic_control(name: &str, dim: usize, radius: f64, spacing: f64) -> LatticePatch {
    let lim = (radius / spacing).ceil() as i32;
    let r2_max = radius * radius;
    let mut index_map: HashMap<[i32; 4], usize> = HashMap::new();
    let mut grid_pts: Vec<[i32; 4]> = Vec::new();
    let mut coords: Vec<[f64; 4]> = Vec::new();

    if dim == 3 {
        for x in -lim..=lim {
            for y in -lim..=lim {
                for z in -lim..=lim {
                    let fx = (x as f64) * spacing;
                    let fy = (y as f64) * spacing;
                    let fz = (z as f64) * spacing;
                    if fx * fx + fy * fy + fz * fz <= r2_max {
                        let key = [x, y, z, 0];
                        let id = grid_pts.len();
                        index_map.insert(key, id);
                        grid_pts.push(key);
                        coords.push([fx, fy, fz, 0.0]);
                    }
                }
            }
        }
    } else {
        for x in -lim..=lim {
            for y in -lim..=lim {
                for z in -lim..=lim {
                    for w in -lim..=lim {
                        let fx = (x as f64) * spacing;
                        let fy = (y as f64) * spacing;
                        let fz = (z as f64) * spacing;
                        let fw = (w as f64) * spacing;
                        if fx * fx + fy * fy + fz * fz + fw * fw <= r2_max {
                            let key = [x, y, z, w];
                            let id = grid_pts.len();
                            index_map.insert(key, id);
                            grid_pts.push(key);
                            coords.push([fx, fy, fz, fw]);
                        }
                    }
                }
            }
        }
    }

    let n = grid_pts.len();
    let mut adj = vec![Vec::new(); n];
    for (i, &g) in grid_pts.iter().enumerate() {
        for axis in 0..dim {
            for &delta in &[-1, 1] {
                let mut nb = g;
                nb[axis] += delta;
                if let Some(&j) = index_map.get(&nb) {
                    adj[i].push(j);
                }
            }
        }
    }

    let vol = ball_volume(dim, radius);
    let a_eff = (vol / (n as f64)).powf(1.0 / (dim as f64));

    LatticePatch {
        name: name.to_string(),
        dim,
        coords,
        adj,
        radius,
        a_eff,
    }
}

// ============================================================================
// 第四部分：方向色散各向異性、LIV 展開係數與譜維度流計算
// ============================================================================

/// 簡易確定性 SplitMix64 偽隨機數產生器（用於 4D 球面均勻方向採樣，確保結果完全可重現）
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// 生成球面均勻測試波向量方向（顯式包含軸向與體對角線以捕捉立方極值）
fn sample_unit_directions(dim: usize, count: usize) -> Vec<[f64; 4]> {
    let mut dirs = Vec::with_capacity(count + 6);

    // 顯式加入正交軸向與體對角線
    dirs.push([1.0, 0.0, 0.0, 0.0]);
    dirs.push([0.0, 1.0, 0.0, 0.0]);
    dirs.push([0.0, 0.0, 1.0, 0.0]);
    if dim == 3 {
        let inv_s3 = 1.0 / 3.0_f64.sqrt();
        dirs.push([inv_s3, inv_s3, inv_s3, 0.0]);
        // Fibonacci 球面均勻採樣
        let ga = PI * (3.0 - 5.0_f64.sqrt());
        for i in 0..count {
            let z = 1.0 - 2.0 * ((i as f64) + 0.5) / (count as f64);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = ga * (i as f64);
            dirs.push([r * theta.cos(), r * theta.sin(), z, 0.0]);
        }
    } else {
        dirs.push([0.0, 0.0, 0.0, 1.0]);
        dirs.push([0.5, 0.5, 0.5, 0.5]);
        // 4D 超球面 S^3 均勻採樣（標準四維常態分佈正規化）
        let mut rng = SplitMix64(0xE8_0000_2026_1121);
        for _ in 0..count {
            let v = [
                rng.next_normal(),
                rng.next_normal(),
                rng.next_normal(),
                rng.next_normal(),
            ];
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
            if norm > 1e-12 {
                dirs.push([v[0] / norm, v[1] / norm, v[2] / norm, v[3] / norm]);
            }
        }
    }
    dirs
}

struct DispersionStats {
    k_tilde: f64,
    c_mean: f64,
    aniso_max_min_pct: f64,
    aniso_rms_pct: f64,
    parity_imag_max: f64,
}

/// 評估離散拉普拉斯算子在平面波下的色散關係、各向異性誤差與宇稱破缺殘差
fn evaluate_dispersion(
    patch: &LatticePatch,
    bulk: &[usize],
    dirs: &[[f64; 4]],
    k_tilde_list: &[f64],
) -> (Vec<DispersionStats>, f64) {
    // 預先收集所有 Bulk 頂點出發的鍵向量 Δx，大幅加速內迴圈
    let mut bond_deltas: Vec<[f64; 4]> = Vec::new();
    let mut sum_dx2 = 0.0_f64;
    for &i in bulk {
        let pi = patch.coords[i];
        for &j in &patch.adj[i] {
            let pj = patch.coords[j];
            let dx = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2], pj[3] - pi[3]];
            let r2: f64 = dx[..patch.dim].iter().map(|x| x * x).sum();
            sum_dx2 += r2;
            bond_deltas.push(dx);
        }
    }

    // 正規化係數，確保在長波極限 k -> 0 時球面平均相速度精準等於 1.0
    let norm_factor = (2.0 * (patch.dim as f64)) / sum_dx2;

    let mut results = Vec::with_capacity(k_tilde_list.len());
    for &k_tilde in k_tilde_list {
        let k_mag = k_tilde / patch.a_eff;
        let mut c_vals = Vec::with_capacity(dirs.len());
        let mut parity_max = 0.0_f64;

        for d in dirs {
            let kv = [k_mag * d[0], k_mag * d[1], k_mag * d[2], k_mag * d[3]];
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;

            for dx in &bond_deltas {
                let phase = kv[0] * dx[0] + kv[1] * dx[1] + kv[2] * dx[2] + kv[3] * dx[3];
                sum_re += 1.0 - phase.cos();
                sum_im += phase.sin();
            }

            let omega2 = (norm_factor * sum_re).max(0.0);
            let c_phase = omega2.sqrt() / k_mag;
            c_vals.push(c_phase);

            // 虛部殘差衡量一階奇次宇稱破缺項 eta_1
            let imag_res = (norm_factor * sum_im).abs() / (k_mag * k_mag);
            if imag_res > parity_max {
                parity_max = imag_res;
            }
        }

        let c_mean: f64 = c_vals.iter().sum::<f64>() / (c_vals.len() as f64);
        let c_min = c_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let c_max = c_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let var: f64 = c_vals
            .iter()
            .map(|&c| {
                let r = (c - c_mean) / c_mean;
                r * r
            })
            .sum::<f64>()
            / (c_vals.len() as f64);

        results.push(DispersionStats {
            k_tilde,
            c_mean,
            aniso_max_min_pct: 100.0 * (c_max - c_min) / c_mean,
            aniso_rms_pct: 100.0 * var.sqrt(),
            parity_imag_max: parity_max,
        });
    }

    // 從最小兩個非零波向量估算二階色散展開係數 eta_2：omega^2 / k^2 ≈ 1 + eta_2 * (k * a_eff)^2
    let s0 = &results[0];
    let eta2 = (s0.c_mean * s0.c_mean - 1.0) / (s0.k_tilde * s0.k_tilde);

    (results, eta2)
}

// ============================================================================
// 第五部分（Phase 1.5）：統一加權拉普拉斯算子、去樞紐譜維度與真實時域波包引擎
// ============================================================================

/// 統一的幾何加權稀疏拉普拉斯算子（CSR 壓縮格式）：
///   (L u)_i = scale * (off_diag_sum_i * u_i - sum_{j != i} w_ij * u_j) / mass_i
/// 嚴格滿足關於權重內積 <u, v>_mass = sum_i mass_i * u_i * v_i 的自伴性與正半定性，
/// 且經 Bulk 校準後在長波極限精準對應連續物理拉普拉斯 -Δ（物理波速 c = 1）。
struct WeightedLaplacian {
    name: String,
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    weights: Vec<f64>,
    /// 每個頂點的對角質量權重 D_i（扮演對偶 Voronoi 體積元素 ⋆_0）
    mass: Vec<f64>,
    /// 每個頂點的非對角權重總和 sum_{j != i} w_ij
    off_diag_sum: Vec<f64>,
    /// 全局物理縮放係數（單位：[length]^{-2}）
    scale: f64,
    /// Gershgorin 特徵值嚴格上界（保證顯式時間積分絕不發散）
    max_eig_bound: f64,
}

impl WeightedLaplacian {
    /// 計算稀疏矩陣向量乘法 out = L u
    #[inline]
    fn apply(&self, u: &[f64], out: &mut [f64]) {
        for i in 0..self.n {
            let m = self.mass[i];
            if m <= 0.0 {
                out[i] = 0.0;
                continue;
            }
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut sum = 0.0_f64;
            for idx in start..end {
                sum += self.weights[idx] * u[self.col_idx[idx]];
            }
            out[i] = self.scale * (self.off_diag_sum[i] * u[i] - sum) / m;
        }
    }

    /// 計算守恆型離散總波動能量 H = 1/2 <v, v>_mass + 1/2 <u, L u>_mass
    fn total_wave_energy(&self, u: &[f64], v: &[f64], lu: &[f64]) -> f64 {
        let mut ke = 0.0_f64;
        let mut pe = 0.0_f64;
        for i in 0..self.n {
            let m = self.mass[i];
            ke += m * v[i] * v[i];
            pe += m * u[i] * lu[i];
        }
        0.5 * (ke + pe)
    }

    /// 計算單一頂點上的非負局域能量密度 E_i（sum_i E_i 精準等於總能量 H）
    #[inline]
    fn node_energy(&self, i: usize, u: &[f64], v: &[f64]) -> f64 {
        let ke = 0.5 * self.mass[i] * v[i] * v[i];
        let start = self.row_ptr[i];
        let end = self.row_ptr[i + 1];
        let ui = u[i];
        let mut pe_sum = 0.0_f64;
        for idx in start..end {
            let du = ui - u[self.col_idx[idx]];
            pe_sum += self.weights[idx] * du * du;
        }
        ke + 0.25 * self.scale * pe_sum
    }
}

/// 輔助函式：對建構完成的 CSR 權重在 Bulk 區校準連續極限縮放常數 scale
fn calibrate_physical_scale(
    patch: &LatticePatch,
    row_ptr: &[usize],
    col_idx: &[usize],
    weights: &[f64],
    mass: &[f64],
    bulk: &[usize],
) -> f64 {
    let mut m2_sum = 0.0_f64;
    let mut count = 0usize;
    let inv_2d = 1.0 / (2.0 * (patch.dim as f64));

    for &i in bulk {
        let m = mass[i];
        if m <= 0.0 {
            continue;
        }
        let pi = patch.coords[i];
        let mut w_r2 = 0.0_f64;
        for idx in row_ptr[i]..row_ptr[i + 1] {
            let pj = patch.coords[col_idx[idx]];
            let mut r2 = 0.0_f64;
            for a in 0..patch.dim {
                let d = pj[a] - pi[a];
                r2 += d * d;
            }
            w_r2 += weights[idx] * r2;
        }
        if w_r2 > 0.0 {
            m2_sum += inv_2d * w_r2 / m;
            count += 1;
        }
    }

    assert!(count > 0, "Bulk calibration region has no valid vertices");
    let m2_avg = m2_sum / (count as f64);
    1.0 / m2_avg
}

/// 由原始無權重鄰接圖建立物理正規化的 Raw Bond Graph 拉普拉斯算子
fn build_raw_laplacian(patch: &LatticePatch, bulk: &[usize]) -> WeightedLaplacian {
    let n = patch.coords.len();
    let total_edges: usize = patch.adj.iter().map(|v| v.len()).sum();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(total_edges);
    let mut weights = Vec::with_capacity(total_edges);
    let mut mass = Vec::with_capacity(n);
    let mut off_diag_sum = Vec::with_capacity(n);

    row_ptr.push(0);
    for nb in &patch.adj {
        for &j in nb {
            col_idx.push(j);
            weights.push(1.0);
        }
        let deg = nb.len() as f64;
        mass.push(deg);
        off_diag_sum.push(deg);
        row_ptr.push(col_idx.len());
    }

    let scale = calibrate_physical_scale(patch, &row_ptr, &col_idx, &weights, &mass, bulk);
    WeightedLaplacian {
        name: format!("{} [Raw bond graph]", patch.name),
        n,
        row_ptr,
        col_idx,
        weights,
        mass,
        off_diag_sum,
        scale,
        max_eig_bound: 2.0 * scale,
    }
}
// ----------------------------------------------------------------------------
// Phase 1.6：精確 3D Voronoi 凸多面體半空間裁切與離散外微分 (DEC) 拉普拉斯算子
// ----------------------------------------------------------------------------

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_norm2(a: [f64; 3]) -> f64 {
    v3_dot(a, a)
}
/// 計算 3D 共面凸多邊形沿指定外法向量 n 之精確有向面積
fn polygon_area_3d(verts: &[[f64; 3]], normal: [f64; 3]) -> f64 {
    if verts.len() < 3 {
        return 0.0;
    }
    let v0 = verts[0];
    let mut area2 = 0.0_f64;
    for k in 1..(verts.len() - 1) {
        let e1 = v3_sub(verts[k], v0);
        let e2 = v3_sub(verts[k + 1], v0);
        area2 += v3_dot(v3_cross(e1, e2), normal);
    }
    0.5 * area2
}

/// 3D 凸多面體之單一多邊形面（頂點依外法向右手 CCW 排序）
struct PolyFace {
    verts: Vec<[f64; 3]>,
    normal: [f64; 3],
    /// 對應之鄰居頂點索引；若為初始盒面或全域外邊界面則為 None
    neighbor: Option<usize>,
}

/// 3D 凸多面體（以局部座標表示，對應晶格頂點恆位於原點 0）
struct ConvexPolyhedron3D {
    faces: Vec<PolyFace>,
    /// 當前多面體所有頂點距原點最大距離平方，用於 Voronoi 安全半徑提前終止
    max_v_r2: f64,
}
impl ConvexPolyhedron3D {
    /// 初始化為邊長 2*b 之軸對齊立方體 [-b, b]^3
    fn new_cube(b: f64) -> Self {
        let faces = vec![
            PolyFace {
                verts: vec![[b, -b, -b], [b, b, -b], [b, b, b], [b, -b, b]],
                normal: [1.0, 0.0, 0.0],
                neighbor: None,
            },
            PolyFace {
                verts: vec![[-b, -b, -b], [-b, -b, b], [-b, b, b], [-b, b, -b]],
                normal: [-1.0, 0.0, 0.0],
                neighbor: None,
            },
            PolyFace {
                verts: vec![[-b, b, -b], [-b, b, b], [b, b, b], [b, b, -b]],
                normal: [0.0, 1.0, 0.0],
                neighbor: None,
            },
            PolyFace {
                verts: vec![[-b, -b, -b], [b, -b, -b], [b, -b, b], [-b, -b, b]],
                normal: [0.0, -1.0, 0.0],
                neighbor: None,
            },
            PolyFace {
                verts: vec![[-b, -b, b], [b, -b, b], [b, b, b], [-b, b, b]],
                normal: [0.0, 0.0, 1.0],
                neighbor: None,
            },
            PolyFace {
                verts: vec![[-b, -b, -b], [-b, b, -b], [b, b, -b], [b, -b, -b]],
                normal: [0.0, 0.0, -1.0],
                neighbor: None,
            },
        ];
        Self {
            faces,
            max_v_r2: 3.0 * b * b,
        }
    }

    /// 以半空間 n · x <= h 裁切凸多面體（n 為單位外法向量，h > 0）。
    /// 完全免疫高度對稱晶格（如 Z^3 與 E8->H3）之多平面共點退化情況。
    fn clip_halfspace(&mut self, normal: [f64; 3], h: f64, neighbor: Option<usize>) {
        const EPS: f64 = 1e-11;

        // 快速排斥：若所有頂點皆已落在半空間內或邊界上，則無需裁切
        let mut max_s = f64::NEG_INFINITY;
        for f in &self.faces {
            for &v in &f.verts {
                let s = v3_dot(normal, v) - h;
                if s > max_s {
                    max_s = s;
                }
            }
        }
        if max_s <= EPS {
            return;
        }

        let mut next_faces: Vec<PolyFace> = Vec::with_capacity(self.faces.len() + 1);
        let mut cap_pts: Vec<[f64; 3]> = Vec::new();
        let mut new_max_r2 = 0.0_f64;

        for f in self.faces.drain(..) {
            let m = f.verts.len();
            let mut s_vals = Vec::with_capacity(m);
            let mut any_in = false;
            let mut any_out = false;
            for &v in &f.verts {
                let s = v3_dot(normal, v) - h;
                if s <= EPS {
                    any_in = true;
                } else {
                    any_out = true;
                }
                s_vals.push(s);
            }

            if !any_in {
                continue;
            }
            if !any_out {
                for (k, &v) in f.verts.iter().enumerate() {
                    if s_vals[k].abs() <= EPS {
                        cap_pts.push(v);
                    }
                    let r2 = v3_norm2(v);
                    if r2 > new_max_r2 {
                        new_max_r2 = r2;
                    }
                }
                next_faces.push(f);
                continue;
            }

            // Sutherland-Hodgman 2D 多邊形裁切
            let mut clipped: Vec<[f64; 3]> = Vec::with_capacity(m + 1);
            for k in 0..m {
                let nxt = (k + 1) % m;
                let a = f.verts[k];
                let b = f.verts[nxt];
                let sa = s_vals[k];
                let sb = s_vals[nxt];
                let in_a = sa <= EPS;
                let in_b = sb <= EPS;

                if in_a {
                    if sa.abs() <= EPS {
                        cap_pts.push(a);
                    }
                    if in_b {
                        clipped.push(b);
                        if sb.abs() <= EPS {
                            cap_pts.push(b);
                        }
                    } else if sa < -EPS {
                        let t = -sa / (sb - sa);
                        let p = [
                            a[0] + t * (b[0] - a[0]),
                            a[1] + t * (b[1] - a[1]),
                            a[2] + t * (b[2] - a[2]),
                        ];
                        clipped.push(p);
                        cap_pts.push(p);
                    }
                } else if in_b {
                    if sb < -EPS {
                        let t = -sa / (sb - sa);
                        let p = [
                            a[0] + t * (b[0] - a[0]),
                            a[1] + t * (b[1] - a[1]),
                            a[2] + t * (b[2] - a[2]),
                        ];
                        clipped.push(p);
                        cap_pts.push(p);
                    } else {
                        cap_pts.push(b);
                    }
                    clipped.push(b);
                }
            }

            // 去除相鄰重合頂點（包含首尾相接處）
            let mut clean: Vec<[f64; 3]> = Vec::with_capacity(clipped.len());
            for p in clipped {
                if let Some(&last) = clean.last() {
                    if v3_norm2(v3_sub(p, last)) < 1e-18 {
                        continue;
                    }
                }
                clean.push(p);
            }
            if clean.len() >= 2 && v3_norm2(v3_sub(*clean.last().unwrap(), clean[0])) < 1e-18 {
                clean.pop();
            }

            if clean.len() >= 3 && polygon_area_3d(&clean, f.normal) > 1e-13 {
                for &v in &clean {
                    let r2 = v3_norm2(v);
                    if r2 > new_max_r2 {
                        new_max_r2 = r2;
                    }
                }
                next_faces.push(PolyFace {
                    verts: clean,
                    normal: f.normal,
                    neighbor: f.neighbor,
                });
            }
        }

        // 由切面交點集合重建嚴格 CCW 排序之新封口面
        if cap_pts.len() >= 3 {
            let mut uniq: Vec<[f64; 3]> = Vec::new();
            for p in cap_pts {
                // 投影回精確切平面 n · x = h 消除累積浮點漂移
                let corr = v3_dot(normal, p) - h;
                let pp = [
                    p[0] - corr * normal[0],
                    p[1] - corr * normal[1],
                    p[2] - corr * normal[2],
                ];
                if !uniq.iter().any(|&q| v3_norm2(v3_sub(pp, q)) < 1e-14) {
                    uniq.push(pp);
                }
            }

            if uniq.len() >= 3 {
                let inv_k = 1.0 / (uniq.len() as f64);
                let mut c = [0.0_f64; 3];
                for &p in &uniq {
                    c[0] += p[0] * inv_k;
                    c[1] += p[1] * inv_k;
                    c[2] += p[2] * inv_k;
                }

                // 構造滿足 u × v = normal 之平面正交基底
                let ref_axis = if normal[0].abs() < 0.8 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let u_raw = v3_cross(normal, ref_axis);
                let u_inv = 1.0 / v3_norm2(u_raw).sqrt();
                let u = [u_raw[0] * u_inv, u_raw[1] * u_inv, u_raw[2] * u_inv];
                let v = v3_cross(normal, u);

                uniq.sort_by(|&p1, &p2| {
                    let d1 = v3_sub(p1, c);
                    let d2 = v3_sub(p2, c);
                    let a1 = v3_dot(d1, v).atan2(v3_dot(d1, u));
                    let a2 = v3_dot(d2, v).atan2(v3_dot(d2, u));
                    a1.partial_cmp(&a2).unwrap_or(Ordering::Equal)
                });

                if polygon_area_3d(&uniq, normal) > 1e-13 {
                    for &pt in &uniq {
                        let r2 = v3_norm2(pt);
                        if r2 > new_max_r2 {
                            new_max_r2 = r2;
                        }
                    }
                    next_faces.push(PolyFace {
                        verts: uniq,
                        normal,
                        neighbor,
                    });
                }
            }
        }

        self.faces = next_faces;
        self.max_v_r2 = new_max_r2;
    }

    /// 計算胞腔精確體積 V = sum_f (1/3) A_f h_f、所有鄰居面權重 w_ij = A_ij / d_ij、
    /// 高斯散度封閉殘差 ||sum_f A_f n_f||，以及是否觸碰外部邊界盒
    fn finalize_metrics(&self) -> (f64, Vec<(usize, f64, f64)>, f64, bool) {
        let mut volume = 0.0_f64;
        let mut div_vec = [0.0_f64; 3];
        let mut nb_faces = Vec::with_capacity(self.faces.len());
        let mut touched_boundary = false;

        for f in &self.faces {
            let area = polygon_area_3d(&f.verts, f.normal);
            if area <= 1e-14 {
                continue;
            }
            let h = v3_dot(f.verts[0], f.normal);
            volume += (area * h) / 3.0;
            div_vec[0] += area * f.normal[0];
            div_vec[1] += area * f.normal[1];
            div_vec[2] += area * f.normal[2];

            if let Some(j) = f.neighbor {
                // 對 Voronoi 中垂面，h = d_ij / 2，故 d_ij = 2 * h
                let d_ij = 2.0 * h;
                nb_faces.push((j, area / d_ij, d_ij));
            } else {
                touched_boundary = true;
            }
        }

        let div_res = v3_norm2(div_vec).sqrt();
        (volume, nb_faces, div_res, touched_boundary)
    }
}
/// 生成 26 面近似球形之全域凸包外法向量（6 立方軸 + 8 八面體對角 + 12 菱形十二面體面）
fn global_bounding_normals_26() -> Vec<[f64; 3]> {
    let mut normals = Vec::with_capacity(26);
    for dx in -1..=1i32 {
        for dy in -1..=1i32 {
            for dz in -1..=1i32 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let v = [dx as f64, dy as f64, dz as f64];
                let inv = 1.0 / v3_norm2(v).sqrt();
                normals.push([v[0] * inv, v[1] * inv, v[2] * inv]);
            }
        }
    }
    normals
}

/// Phase 1.6 核心建構器：精確 3D Voronoi / 離散外微分 (DEC) 拉普拉斯算子
///   - 邊權重：w_ij = A_ij / ||x_j - x_i||（對偶 Voronoi 共享面面積除以原始 Delaunay 邊長）
///   - 節點質量：m_i = V_i（精確 3D Voronoi 胞腔體積，對應霍奇星 ⋆_0）
///   - 物理縮放：scale = 1.0（由高斯散度定理保證天生對齊連續極限 -Δ，零經驗校準參數）
fn build_voronoi_dec_laplacian(patch: &LatticePatch, bulk: &[usize]) -> WeightedLaplacian {
    assert_eq!(
        patch.dim, 3,
        "Phase 1.6 exact Voronoi DEC is currently implemented on 3D spatial slices"
    );
    let t0 = Instant::now();
    let n = patch.coords.len();
    let a_eff = patch.a_eff;

    // 空間雜湊加速候選鄰居檢索（搜尋半徑 4.4 a_eff 遠大於準晶 Voronoi 雙倍外接半徑）
    let r_search = 4.4 * a_eff;
    let r_search2 = r_search * r_search;
    let cell_size = 2.2 * a_eff;
    let inv_cell = 1.0 / cell_size;

    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::with_capacity(n);
    let mut keys: Vec<[i32; 3]> = Vec::with_capacity(n);
    for (i, p) in patch.coords.iter().enumerate() {
        let k = [
            (p[0] * inv_cell).floor() as i32,
            (p[1] * inv_cell).floor() as i32,
            (p[2] * inv_cell).floor() as i32,
        ];
        keys.push(k);
        grid.entry(k).or_default().push(i);
    }

    // 預先篩選可能與搜尋球相交的 3D 桶偏移量（顯著減少無效查表）
    let mut bucket_offsets = Vec::new();
    for dx in -2..=2i32 {
        for dy in -2..=2i32 {
            for dz in -2..=2i32 {
                let mx = (dx.abs() - 1).max(0) as f64 * cell_size;
                let my = (dy.abs() - 1).max(0) as f64 * cell_size;
                let mz = (dz.abs() - 1).max(0) as f64 * cell_size;
                if mx * mx + my * my + mz * mz <= r_search2 {
                    bucket_offsets.push([dx, dy, dz]);
                }
            }
        }
    }

    let global_normals = global_bounding_normals_26();
    let r_global_bound = patch.radius + 0.45 * a_eff;
    let init_cube_half = 3.137 * a_eff; // 取非整數倍常數避免與立方晶格面重合

    let mut is_bulk = vec![false; n];
    for &i in bulk {
        is_bulk[i] = true;
    }

    let mut mass = vec![0.0_f64; n];
    let mut directed_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

    let mut max_bulk_div_res = 0.0_f64;
    let mut max_bulk_trace_err = 0.0_f64;
    let mut bulk_boundary_touches = 0usize;
    let mut bulk_incomplete = 0usize;
    let mut min_edge_len = f64::INFINITY;
    let mut bulk_vol_sum = 0.0_f64;

    let mut candidates: Vec<(f64, usize, [f64; 3])> = Vec::with_capacity(256);

    for i in 0..n {
        let pi = [patch.coords[i][0], patch.coords[i][1], patch.coords[i][2]];
        let ki = keys[i];

        candidates.clear();
        for &[dx, dy, dz] in &bucket_offsets {
            let nb_key = [ki[0] + dx, ki[1] + dy, ki[2] + dz];
            if let Some(bucket) = grid.get(&nb_key) {
                for &j in bucket {
                    if j == i {
                        continue;
                    }
                    let pj = patch.coords[j];
                    let rel = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                    let d2 = v3_norm2(rel);
                    if d2 <= r_search2 {
                        candidates.push((d2, j, rel));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));

        let mut cell = ConvexPolyhedron3D::new_cube(init_cube_half);

        // 先套用全域 26 面凸包限制（內部頂點將由快速排斥直接跳過，外殼頂點則共享統一精確邊界）
        for &gn in &global_normals {
            let h_g = r_global_bound - v3_dot(gn, pi);
            cell.clip_halfspace(gn, h_g, None);
        }

        // 依距離遞增執行半空間裁切，觸發 Voronoi 安全半徑定理即提前結束
        let mut exact_early_exit = false;
        for &(d2, j, rel) in &candidates {
            if d2 > 4.0 * cell.max_v_r2 + 1e-9 {
                exact_early_exit = true;
                break;
            }
            let d = d2.sqrt();
            let inv_d = 1.0 / d;
            let n_ij = [rel[0] * inv_d, rel[1] * inv_d, rel[2] * inv_d];
            cell.clip_halfspace(n_ij, 0.5 * d, Some(j));
        }

        let (vol, nb_faces, div_res, touched_bound) = cell.finalize_metrics();
        mass[i] = vol;

        if is_bulk[i] {
            bulk_vol_sum += vol;
            let norm_div = div_res / (a_eff * a_eff);
            if norm_div > max_bulk_div_res {
                max_bulk_div_res = norm_div;
            }
            if touched_bound {
                bulk_boundary_touches += 1;
            }
            if !exact_early_exit && 4.0 * cell.max_v_r2 >= r_search2 {
                bulk_incomplete += 1;
            }
            let mut sum_w_d2 = 0.0_f64;
            for &(_, w, d) in &nb_faces {
                sum_w_d2 += w * d * d;
                if d < min_edge_len {
                    min_edge_len = d;
                }
            }
            let tr_err = (sum_w_d2 / (6.0 * vol) - 1.0).abs();
            if tr_err > max_bulk_trace_err {
                max_bulk_trace_err = tr_err;
            }
        }

        let mut list = Vec::with_capacity(nb_faces.len());
        for (j, w, _) in nb_faces {
            list.push((j, w));
        }
        directed_edges[i] = list;
    }

    // 對偶邊權重精確對稱化 w_sym = 0.5 * (w_ij + w_ji)，並檢驗 Bulk 對偶面對稱誤差
    let mut edge_map: HashMap<(usize, usize), (f64, f64)> = HashMap::with_capacity(n * 8);
    for (i, list) in directed_edges.iter().enumerate() {
        for &(j, w) in list {
            if i < j {
                edge_map.entry((i, j)).or_insert((0.0, 0.0)).0 = w;
            } else {
                edge_map.entry((j, i)).or_insert((0.0, 0.0)).1 = w;
            }
        }
    }

    let mut sym_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut max_bulk_sym_err = 0.0_f64;
    for (&(i, j), &(wij, wji)) in &edge_map {
        let w_sym = 0.5 * (wij + wji);
        if is_bulk[i] && is_bulk[j] {
            let err = (wij - wji).abs() / w_sym.max(1e-12);
            if err > max_bulk_sym_err {
                max_bulk_sym_err = err;
            }
        }
        if w_sym > 1e-13 {
            sym_adj[i].push((j, w_sym));
            sym_adj[j].push((i, w_sym));
        }
    }

    let total_edges: usize = sym_adj.iter().map(|v| v.len()).sum();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(total_edges);
    let mut weights = Vec::with_capacity(total_edges);
    let mut off_diag_sum = Vec::with_capacity(n);
    let mut max_eig_bound = 0.0_f64;

    row_ptr.push(0);
    for i in 0..n {
        sym_adj[i].sort_unstable_by_key(|&(j, _)| j);
        let mut s = 0.0_f64;
        for &(j, w) in &sym_adj[i] {
            col_idx.push(j);
            weights.push(w);
            s += w;
        }
        off_diag_sum.push(s);
        row_ptr.push(col_idx.len());
        if mass[i] > 0.0 {
            let gersh = 2.0 * s / mass[i];
            if gersh > max_eig_bound {
                max_eig_bound = gersh;
            }
        }
    }

    let bulk_expected_vol = ball_volume(3, patch.radius * 0.65);
    println!(
        "  [DEC Voronoi self-check] {:<24} | time {:.2} s | divergence residual {:.2e} | trace-identity error {:.2e} | dual-symmetry error {:.2e}",
        patch.name,
        t0.elapsed().as_secs_f64(),
        max_bulk_div_res,
        max_bulk_trace_err,
        max_bulk_sym_err
    );
    println!(
        "                     Bulk boundary zero-touch: {} (unconverged: {}) | volume ratio: {:.4} | d_min/a_eff = {:.3} | sqrt(λ_max)*a = {:.2}",
        if bulk_boundary_touches == 0 {
            "PASS"
        } else {
            "WARN"
        },
        bulk_incomplete,
        bulk_vol_sum / bulk_expected_vol,
        min_edge_len / a_eff,
        max_eig_bound.sqrt() * a_eff
    );

    WeightedLaplacian {
        name: format!("{} [DEC Voronoi]", patch.name),
        n,
        row_ptr,
        col_idx,
        weights,
        mass,
        off_diag_sum,
        scale: 1.0, // DEC 霍奇星算子天生精準對應連續 -Δ，無需任何經驗校準係數
        max_eig_bound,
    }
}

/// 使用 O(N) 空間雜湊網格建立 Coifman-Lafon (alpha = 1) 密度正規化高斯核幾何拉普拉斯算子：
///   1. 空間歐氏高斯親和度 K_ij = exp(-||x_i - x_j||^2 / (2 * sigma_k^2))，涵蓋完整局域幾何鄰域。
///   2. 估計局域採樣密度 q_i = 1 + sum_{j != i} K_ij，進行 alpha=1 雙邊正規化 w_ij = K_ij / (q_i * q_j)。
///   3. 嚴格消除不均勻採樣密度引入的一階漂移項，並在對偶質量權重 D_i 下保持精確自伴性。
fn build_geometric_laplacian(
    patch: &LatticePatch,
    bulk: &[usize],
    sigma_ratio: f64,
    cut_sigma_mult: f64,
) -> WeightedLaplacian {
    let n = patch.coords.len();
    let dim = patch.dim;
    let sigma_k = sigma_ratio * patch.a_eff;
    let r_cut = cut_sigma_mult * sigma_k;
    let r_cut2 = r_cut * r_cut;
    let inv_2s2 = 0.5 / (sigma_k * sigma_k);
    let inv_cell = 1.0 / r_cut;

    // 步驟 1：建立 3D/4D 空間雜湊表加速最近鄰搜尋
    let mut grid: HashMap<[i32; 4], Vec<usize>> = HashMap::with_capacity(n);
    let mut keys: Vec<[i32; 4]> = Vec::with_capacity(n);
    for (i, p) in patch.coords.iter().enumerate() {
        let mut k = [0i32; 4];
        for a in 0..dim {
            k[a] = (p[a] * inv_cell).floor() as i32;
        }
        keys.push(k);
        grid.entry(k).or_default().push(i);
    }

    // 步驟 2：收集所有截斷球內鄰居並計算局域採樣密度 q_i（含自權重 K_ii = 1）
    let mut raw_nbrs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut q = vec![1.0_f64; n];

    let dw_range = if dim == 4 { -1..=1 } else { 0..=0 };
    for i in 0..n {
        let pi = patch.coords[i];
        let ki = keys[i];
        let mut list = Vec::new();

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for dw in dw_range.clone() {
                        let nb_key = [ki[0] + dx, ki[1] + dy, ki[2] + dz, ki[3] + dw];
                        if let Some(bucket) = grid.get(&nb_key) {
                            for &j in bucket {
                                if j == i {
                                    continue;
                                }
                                let pj = patch.coords[j];
                                let mut r2 = 0.0_f64;
                                for a in 0..dim {
                                    let d = pj[a] - pi[a];
                                    r2 += d * d;
                                }
                                if r2 <= r_cut2 {
                                    let kij = (-r2 * inv_2s2).exp();
                                    list.push((j, kij));
                                    q[i] += kij;
                                }
                            }
                        }
                    }
                }
            }
        }
        raw_nbrs[i] = list;
    }

    // 步驟 3：執行 Coifman-Lafon alpha=1 雙邊正規化並打包為 CSR 格式
    let total_edges: usize = raw_nbrs.iter().map(|v| v.len()).sum();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(total_edges);
    let mut weights = Vec::with_capacity(total_edges);
    let mut mass = Vec::with_capacity(n);
    let mut off_diag_sum = Vec::with_capacity(n);

    row_ptr.push(0);
    for i in 0..n {
        let inv_qi = 1.0 / q[i];
        let mut off_sum = 0.0_f64;
        for &(j, kij) in &raw_nbrs[i] {
            let wij = kij * inv_qi / q[j];
            col_idx.push(j);
            weights.push(wij);
            off_sum += wij;
        }
        let self_w = inv_qi * inv_qi;
        mass.push(self_w + off_sum);
        off_diag_sum.push(off_sum);
        row_ptr.push(col_idx.len());
    }

    let scale = calibrate_physical_scale(patch, &row_ptr, &col_idx, &weights, &mass, bulk);
    WeightedLaplacian {
        name: format!("{} [Geo kernel]", patch.name),
        n,
        row_ptr,
        col_idx,
        weights,
        mass,
        off_diag_sum,
        scale,
        max_eig_bound: 2.0 * scale,
    }
}

/// 算子微觀局部診斷指標：檢驗是否存在隱藏的一階漂移與局域波速各向異性起伏
struct OperatorDiagnostics {
    avg_neighbors: f64,
    drift_rms: f64,
    trace_err_rms: f64,
    tensor_aniso_rms: f64,
}

fn diagnose_operator(
    patch: &LatticePatch,
    op: &WeightedLaplacian,
    bulk: &[usize],
) -> OperatorDiagnostics {
    let dim = patch.dim;
    let mut deg_sum = 0usize;
    let mut drift_sq_sum = 0.0_f64;
    let mut trace_err_sq_sum = 0.0_f64;
    let mut tensor_err_sq_sum = 0.0_f64;
    let mut count = 0usize;

    for &i in bulk {
        let m = op.mass[i];
        if m <= 0.0 {
            continue;
        }
        let pi = patch.coords[i];
        let start = op.row_ptr[i];
        let end = op.row_ptr[i + 1];
        deg_sum += end - start;

        let mut drift = [0.0_f64; 4];
        let mut tensor = [[0.0_f64; 4]; 4];

        for idx in start..end {
            let pj = patch.coords[op.col_idx[idx]];
            let w = op.weights[idx];
            let mut dx = [0.0_f64; 4];
            for a in 0..dim {
                dx[a] = pj[a] - pi[a];
                drift[a] += w * dx[a];
            }
            for a in 0..dim {
                for b in 0..dim {
                    tensor[a][b] += 0.5 * w * dx[a] * dx[b];
                }
            }
        }

        // 1. 嚴格量綱統一的無因次局域一階漂移範數 ||(scale * a_eff / m_i) * sum_j w_ij dx_ij||
        let mut d2 = 0.0_f64;
        for a in 0..dim {
            let ba = (op.scale * patch.a_eff / m) * drift[a];
            d2 += ba * ba;
        }
        drift_sq_sum += d2;

        // 2. 局域擴散張量跡誤差與相對於單位張量 I_d 的 Frobenius 偏差
        let mut tr_val = 0.0_f64;
        let mut f2 = 0.0_f64;
        for a in 0..dim {
            tr_val += (op.scale / m) * tensor[a][a];
            for b in 0..dim {
                let target = if a == b { 1.0 } else { 0.0 };
                let val = (op.scale / m) * tensor[a][b] - target;
                f2 += val * val;
            }
        }
        let tr_err = tr_val / (dim as f64) - 1.0;
        trace_err_sq_sum += tr_err * tr_err;
        tensor_err_sq_sum += f2 / (dim as f64);
        count += 1;
    }

    let c = count.max(1) as f64;
    OperatorDiagnostics {
        avg_neighbors: (deg_sum as f64) / c,
        drift_rms: (drift_sq_sum / c).sqrt(),
        trace_err_rms: (trace_err_sq_sum / c).sqrt(),
        tensor_aniso_rms: (tensor_err_sq_sum / c).sqrt(),
    }
}

/// Phase 1.5 去樞紐譜維度流計算：
/// 1. 使用隨機均勻 Bulk 熱源採樣（徹底排除原點超級樞紐節點的暫態假象）。
/// 2. 在統一無因次物理擴散尺度 sigma_tilde = sigma_phys / a_eff^2 下演化 du/d(sigma_tilde) = -(a_eff^2 L) u。
fn compute_spectral_dimension_weighted(
    patch: &LatticePatch,
    op: &WeightedLaplacian,
    sample_sigmas_tilde: &[f64],
    bulk_frac: f64,
    num_sources: usize,
    seed: u64,
) -> Vec<(f64, f64)> {
    let n = op.n;
    let mut candidates = patch.bulk_indices(bulk_frac);
    // 確定性 Fisher-Yates 部分洗牌，均勻抽選互異 Bulk 熱源
    let mut rng = SplitMix64(seed);
    let m = num_sources.min(candidates.len());
    for i in 0..m {
        let j = i + ((rng.next_u64() as usize) % (candidates.len() - i));
        candidates.swap(i, j);
    }
    let sources = &candidates[..m];

    let a2 = patch.a_eff * patch.a_eff;
    let max_sigma = sample_sigmas_tilde.iter().copied().fold(0.0_f64, f64::max) + 0.15;
    // 依據 Gershgorin 嚴格特徵值上界自動鎖定穩定擴散步長
    let d_sigma = (0.35 / (a2 * op.max_eig_bound)).min(0.025);
    let total_steps = (max_sigma / d_sigma).ceil() as usize;

    let mut avg_return = vec![0.0_f64; total_steps + 1];
    let mut u = vec![0.0_f64; n];
    let mut lu = vec![0.0_f64; n];

    for &src in sources {
        u.fill(0.0);
        u[src] = 1.0;
        avg_return[0] += 1.0;

        for step in 1..=total_steps {
            op.apply(&u, &mut lu);
            let coef = d_sigma * a2;
            for i in 0..n {
                u[i] -= coef * lu[i];
            }
            avg_return[step] += u[src];
        }
    }

    let inv_m = 1.0 / (m as f64);
    for p in &mut avg_return {
        *p *= inv_m;
    }

    let mut ds_curve = Vec::with_capacity(sample_sigmas_tilde.len());
    for &sig in sample_sigmas_tilde {
        let idx = (sig / d_sigma).round() as usize;
        let idx_prev = idx.saturating_sub(1).max(1);
        let idx_next = (idx + 1).min(total_steps);

        let s1 = (idx_prev as f64) * d_sigma;
        let s2 = (idx_next as f64) * d_sigma;
        let p1 = avg_return[idx_prev].max(1e-30);
        let p2 = avg_return[idx_next].max(1e-30);

        let ds = -2.0 * (p2.ln() - p1.ln()) / (s2.ln() - s1.ln());
        ds_curve.push((sig, ds));
    }

    ds_curve
}

/// 連續 3D 波動方程球面高斯脈衝精確解析解 (d'Alembert / Kirchhoff 公式，波速 c = 1)
fn exact_3d_spherical_gaussian(r: f64, t: f64, w0: f64) -> f64 {
    let inv_2w2 = 0.5 / (w0 * w0);
    if r < 1e-8 {
        (1.0 - (t * t) / (w0 * w0)) * (-t * t * inv_2w2).exp()
    } else {
        let rm = r - t;
        let rp = r + t;
        0.5 * (rm * (-rm * rm * inv_2w2).exp() + rp * (-rp * rp * inv_2w2).exp()) / r
    }
}

/// 單位球面正規化立方 l=4 球諧函數 K_4(x_hat)（球面 RMS 精準等於 1.0）
#[inline]
fn cubic_harmonic_k4(x: f64, y: f64, z: f64) -> f64 {
    const NORM: f64 = 5.7282196186948; // sqrt(525) / 4
    NORM * (x * x * x * x + y * y * y * y + z * z * z * z - 0.6)
}

struct SphericalWaveReport {
    /// 非球對稱 L2 總殘差%（同時捕捉角度畸變與局域散射雜訊）
    non_sph_rms_pct: f64,
    /// 立方 l=4 諧波波前徑向變形量 |delta r_cubic| / R_front (%)
    cubic_y4_shift_pct: f64,
    /// 與連續 3D d'Alembert 解析解之總 L2 誤差%
    cont_err_pct: f64,
    /// Velocity-Verlet 能量守恆相對漂移 |ΔE / E_0|
    energy_drift: f64,
}

/// 真實時域 3D 球面波前圓度驗證（Velocity-Verlet 辛積分 + 局部線性徑向回歸去取樣偏差）
fn run_spherical_wave_test(
    patch: &LatticePatch,
    op: &WeightedLaplacian,
    w0_ratio: f64,
    t_end: f64,
) -> SphericalWaveReport {
    assert_eq!(patch.dim, 3);
    let n = op.n;
    let w0 = w0_ratio * patch.a_eff;
    let inv_2w2 = 0.5 / (w0 * w0);

    let mut u = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n];
    let mut lu = vec![0.0_f64; n];

    for (i, p) in patch.coords.iter().enumerate() {
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        u[i] = (-r2 * inv_2w2).exp();
    }

    op.apply(&u, &mut lu);
    let e_init = op.total_wave_energy(&u, &v, &lu);

    // 依嚴格 CFL 門檻 dt < 2 / sqrt(lambda_max) 設定高精度辛積分步長
    let dt_target = 0.30 / op.max_eig_bound.sqrt();
    let steps = (t_end / dt_target).ceil() as usize;
    let dt = t_end / (steps as f64);

    for _ in 0..steps {
        for i in 0..n {
            v[i] -= 0.5 * dt * lu[i];
            u[i] += dt * v[i];
        }
        op.apply(&u, &mut lu);
        for i in 0..n {
            v[i] -= 0.5 * dt * lu[i];
        }
    }

    let e_final = op.total_wave_energy(&u, &v, &lu);
    let energy_drift = (e_final - e_init).abs() / e_init.max(1e-30);

    // 選取波前活動殼層（遠離球邊界以避免反射干擾），並依半徑排序供雙指標局部線性回歸
    let r_min = (t_end - 2.3 * w0).max(0.5);
    let r_max = (t_end + 2.3 * w0).min(patch.radius * 0.90);
    let mut shell: Vec<(f64, usize)> = Vec::new();
    for (i, p) in patch.coords.iter().enumerate() {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r >= r_min && r <= r_max && op.mass[i] > 0.0 {
            shell.push((r, i));
        }
    }
    shell.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    // 以局部加權線性回歸計算理想純徑向輪廓 u_bar(r) 與徑向斜率 du_bar/dr，
    // 消除不規則準晶點雲取樣造成的幾何偽殘差。
    let h_r = 0.28 * w0;
    let inv_2hr2 = 0.5 / (h_r * h_r);
    let win_half = 3.0 * h_r;
    let ns = shell.len();

    let mut left = 0usize;
    let mut right = 0usize;

    let mut num_non_sph = 0.0_f64;
    let mut den_u2 = 0.0_f64;
    let mut num_cont = 0.0_f64;
    let mut den_exact2 = 0.0_f64;
    let mut c4_num = 0.0_f64;
    let mut c4_den = 0.0_f64;

    for k in 0..ns {
        let (rk, ik) = shell[k];
        while left < ns && shell[left].0 < rk - win_half {
            left += 1;
        }
        while right < ns && shell[right].0 <= rk + win_half {
            right += 1;
        }

        // 2x2 加權最小平方法擬合 u(r) ≈ a + b * (r - rk)
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut t0 = 0.0_f64;
        let mut t1 = 0.0_f64;
        for j in left..right {
            let (rj, ij) = shell[j];
            let dr = rj - rk;
            let w = op.mass[ij] * (-dr * dr * inv_2hr2).exp();
            let uj = u[ij];
            s0 += w;
            s1 += w * dr;
            s2 += w * dr * dr;
            t0 += w * uj;
            t1 += w * dr * uj;
        }

        let det = s0 * s2 - s1 * s1;
        let (u_bar, du_dr) = if det.abs() > 1e-24 {
            ((s2 * t0 - s1 * t1) / det, (-s1 * t0 + s0 * t1) / det)
        } else {
            (t0 / s0.max(1e-30), 0.0)
        };

        let mk = op.mass[ik];
        let uk = u[ik];
        let res = uk - u_bar;
        num_non_sph += mk * res * res;
        den_u2 += mk * uk * uk;

        let u_ex = exact_3d_spherical_gaussian(rk, t_end, w0);
        let diff_ex = uk - u_ex;
        num_cont += mk * diff_ex * diff_ex;
        den_exact2 += mk * u_ex * u_ex;

        let p = patch.coords[ik];
        let k4 = cubic_harmonic_k4(p[0] / rk, p[1] / rk, p[2] / rk);
        c4_num += -mk * du_dr * res * k4;
        c4_den += mk * du_dr * du_dr * k4 * k4;
    }

    let c4 = if c4_den > 1e-24 { c4_num / c4_den } else { 0.0 };

    SphericalWaveReport {
        non_sph_rms_pct: 100.0 * (num_non_sph / den_u2.max(1e-30)).sqrt(),
        cubic_y4_shift_pct: 100.0 * c4.abs() / t_end,
        cont_err_pct: 100.0 * (num_cont / den_exact2.max(1e-30)).sqrt(),
        energy_drift,
    }
}

struct DirectedWaveReport {
    vg_mean: f64,
    vg_aniso_pct: f64,
    max_walkoff_deg: f64,
}

/// 真實時域 3D 定向高斯波包群速度與光束偏折檢驗
fn run_directed_wavepacket_test(
    patch: &LatticePatch,
    op: &WeightedLaplacian,
    k0_tilde: f64,
    w_env_ratio: f64,
    t_end: f64,
) -> DirectedWaveReport {
    assert_eq!(patch.dim, 3);
    let n = op.n;
    let k0 = k0_tilde / patch.a_eff;
    let w_env = w_env_ratio * patch.a_eff;
    let inv_2w2 = 0.5 / (w_env * w_env);
    let phi = golden_ratio();

    // 選取 5 組具代表性的空間方向：立方軸、面對角、體對角、二十面體 5 重軸、一般斜向
    let raw_dirs = [
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, phi],
        [1.0, 2.0, 0.5],
    ];

    let dt_target = 0.30 / op.max_eig_bound.sqrt();
    let steps = (t_end / dt_target).ceil() as usize;
    let dt = t_end / (steps as f64);

    let mut u = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n];
    let mut lu = vec![0.0_f64; n];

    let mut vgs = Vec::with_capacity(raw_dirs.len());
    let mut max_walkoff = 0.0_f64;

    for rd in &raw_dirs {
        let norm = (rd[0] * rd[0] + rd[1] * rd[1] + rd[2] * rd[2]).sqrt();
        let d = [rd[0] / norm, rd[1] / norm, rd[2] / norm];

        // 初始化單向行進高斯波包（加入包絡導數項以消去反向鬼波）
        for (i, p) in patch.coords.iter().enumerate() {
            let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            let env = (-r2 * inv_2w2).exp();
            let proj = d[0] * p[0] + d[1] * p[1] + d[2] * p[2];
            let phase = k0 * proj;
            u[i] = env * phase.cos();
            v[i] = env * (k0 * phase.sin() + (proj / (w_env * w_env)) * phase.cos());
        }

        // 量測初始能量質心（扣除離散點雲原點偏移）
        let mut cm0 = [0.0_f64; 3];
        let mut e_tot0 = 0.0_f64;
        for i in 0..n {
            let ei = op.node_energy(i, &u, &v);
            e_tot0 += ei;
            cm0[0] += ei * patch.coords[i][0];
            cm0[1] += ei * patch.coords[i][1];
            cm0[2] += ei * patch.coords[i][2];
        }
        for a in 0..3 {
            cm0[a] /= e_tot0.max(1e-30);
        }

        op.apply(&u, &mut lu);
        for _ in 0..steps {
            for i in 0..n {
                v[i] -= 0.5 * dt * lu[i];
                u[i] += dt * v[i];
            }
            op.apply(&u, &mut lu);
            for i in 0..n {
                v[i] -= 0.5 * dt * lu[i];
            }
        }

        // 量測終態能量質心與實際群速度向量
        let mut cm1 = [0.0_f64; 3];
        let mut e_tot1 = 0.0_f64;
        for i in 0..n {
            let ei = op.node_energy(i, &u, &v);
            e_tot1 += ei;
            cm1[0] += ei * patch.coords[i][0];
            cm1[1] += ei * patch.coords[i][1];
            cm1[2] += ei * patch.coords[i][2];
        }
        for a in 0..3 {
            cm1[a] /= e_tot1.max(1e-30);
        }

        let disp = [cm1[0] - cm0[0], cm1[1] - cm0[1], cm1[2] - cm0[2]];
        let parallel = disp[0] * d[0] + disp[1] * d[1] + disp[2] * d[2];
        let perp_vec = [
            disp[0] - parallel * d[0],
            disp[1] - parallel * d[1],
            disp[2] - parallel * d[2],
        ];
        let perp =
            (perp_vec[0] * perp_vec[0] + perp_vec[1] * perp_vec[1] + perp_vec[2] * perp_vec[2])
                .sqrt();

        vgs.push(parallel / t_end);
        let walkoff_deg = perp.atan2(parallel.max(1e-12)).to_degrees();
        if walkoff_deg > max_walkoff {
            max_walkoff = walkoff_deg;
        }
    }

    let vg_mean: f64 = vgs.iter().sum::<f64>() / (vgs.len() as f64);
    let vg_min = vgs.iter().copied().fold(f64::INFINITY, f64::min);
    let vg_max = vgs.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    DirectedWaveReport {
        vg_mean,
        vg_aniso_pct: 100.0 * (vg_max - vg_min) / vg_mean.max(1e-30),
        max_walkoff_deg: max_walkoff,
    }
}

// ============================================================================
// 第五之二部分（Phase 2）：DEC 量子標量場基態、Block-Chebyshev 關聯與黑洞面積律
// ============================================================================

/// 對稱正定正規化 DEC 算子 K = M^{-1/2} S_DEC M^{-1/2} + m^2 I（內域 Dirichlet 邊界）
/// 對應正則座標 q_i = sqrt(V_i) * phi_i, p_i = pi_i / sqrt(V_i) 下之哈密頓量 H = 1/2 (p^2 + q^T K q)
struct SymK {
    n_int: usize,
    /// 內域節點對應回原始 LatticePatch 的索引
    new_to_old: Vec<usize>,
    /// 原始節點對應至內域的索引（位於 Dirichlet 外殼者為 None）
    old_to_new: Vec<Option<usize>>,
    diag: Vec<f64>,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    off_vals: Vec<f64>,
}

impl SymK {
    fn from_dec(
        patch: &LatticePatch,
        op: &WeightedLaplacian,
        dirichlet_frac: f64,
        mass_field: f64,
    ) -> Self {
        let n = op.n;
        let r_dir2 = (patch.radius * dirichlet_frac).powi(2);
        let mut old_to_new = vec![None; n];
        let mut new_to_old = Vec::new();

        for i in 0..n {
            let p = patch.coords[i];
            let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            if r2 <= r_dir2 && op.mass[i] > 0.0 {
                let id = new_to_old.len();
                old_to_new[i] = Some(id);
                new_to_old.push(i);
            }
        }

        let n_int = new_to_old.len();
        let m2 = mass_field * mass_field;
        let mut diag = Vec::with_capacity(n_int);
        let mut row_ptr = Vec::with_capacity(n_int + 1);
        let mut col_idx = Vec::new();
        let mut off_vals = Vec::new();

        row_ptr.push(0);
        for &old_i in &new_to_old {
            let mi = op.mass[old_i];
            // 注意：Dirichlet 外殼點設為 phi_j = 0，其權重仍留在對角項 off_diag_sum[old_i] 中，
            // 故 K 嚴格正定且徹底消除常數零模。
            diag.push(op.scale * op.off_diag_sum[old_i] / mi + m2);
            for idx in op.row_ptr[old_i]..op.row_ptr[old_i + 1] {
                let old_j = op.col_idx[idx];
                if let Some(new_j) = old_to_new[old_j] {
                    let mj = op.mass[old_j];
                    let val = -op.scale * op.weights[idx] / (mi * mj).sqrt();
                    col_idx.push(new_j);
                    off_vals.push(val);
                }
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            n_int,
            new_to_old,
            old_to_new,
            diag,
            row_ptr,
            col_idx,
            off_vals,
        }
    }

    #[inline]
    fn apply_vec(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..self.n_int {
            let mut sum = self.diag[i] * x[i];
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += self.off_vals[idx] * x[self.col_idx[idx]];
            }
            out[i] = sum;
        }
    }

    /// 批次計算 out = ((K - c0 * I) * inv_c1) * x（8 通道 SIMD 友善內迴圈）
    #[inline]
    fn apply_scaled_batch<const B: usize>(
        &self,
        x: &[[f64; B]],
        out: &mut [[f64; B]],
        c0: f64,
        inv_c1: f64,
    ) {
        for i in 0..self.n_int {
            let di = self.diag[i] - c0;
            let xi = x[i];
            let mut acc = [0.0_f64; B];
            for l in 0..B {
                acc[l] = di * xi[l];
            }
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                let v = self.off_vals[idx];
                let xj = x[self.col_idx[idx]];
                for l in 0..B {
                    acc[l] += v * xj[l];
                }
            }
            for l in 0..B {
                out[i][l] = acc[l] * inv_c1;
            }
        }
    }

    /// 批次執行三項 Chebyshev 遞推：t_next = 2 * K_tilde * t_curr - t_prev
    #[inline]
    fn apply_cheb_step_batch<const B: usize>(
        &self,
        t_curr: &[[f64; B]],
        t_prev: &[[f64; B]],
        t_next: &mut [[f64; B]],
        c0: f64,
        inv_c1: f64,
    ) {
        let two_inv_c1 = 2.0 * inv_c1;
        for i in 0..self.n_int {
            let di = self.diag[i] - c0;
            let xi = t_curr[i];
            let mut acc = [0.0_f64; B];
            for l in 0..B {
                acc[l] = di * xi[l];
            }
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                let v = self.off_vals[idx];
                let xj = t_curr[self.col_idx[idx]];
                for l in 0..B {
                    acc[l] += v * xj[l];
                }
            }
            let pi = t_prev[i];
            for l in 0..B {
                t_next[i][l] = acc[l] * two_inv_c1 - pi[l];
            }
        }
    }
}

/// EISPACK tred1：對稱矩陣 Householder 三對角化（僅求特徵值，原地覆寫下三角）
fn symmetric_tridiagonalize(a: &mut [f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0_f64; m];
    let mut e = vec![0.0_f64; m];
    for i in (1..m).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += a[i * m + k].abs();
            }
            if scale == 0.0 {
                e[i] = a[i * m + l];
            } else {
                for k in 0..=l {
                    a[i * m + k] /= scale;
                    h += a[i * m + k] * a[i * m + k];
                }
                let mut f = a[i * m + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                a[i * m + l] = f - g;
                f = 0.0;
                for j in 0..=l {
                    let mut g_val = 0.0_f64;
                    for k in 0..=j {
                        g_val += a[j * m + k] * a[i * m + k];
                    }
                    for k in (j + 1)..=l {
                        g_val += a[k * m + j] * a[i * m + k];
                    }
                    e[j] = g_val / h;
                    f += e[j] * a[i * m + j];
                }
                let hh = f / (h + h);
                for j in 0..=l {
                    let f_j = a[i * m + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        a[j * m + k] -= f_j * e[k] + g_j * a[i * m + k];
                    }
                }
            }
        } else {
            e[i] = a[i * m + l];
        }
        d[i] = h;
    }
    for i in 0..m {
        d[i] = a[i * m + i];
    }
    for i in 1..m {
        e[i - 1] = e[i];
    }
    if m > 0 {
        e[m - 1] = 0.0;
    }
    (d, e)
}

/// EISPACK tql1：對稱三對角矩陣隱式 QL 特徵值求解器（含 Wilkinson 位移）
fn tridiag_eigenvalues(d: &mut [f64], e: &mut [f64]) {
    let m = d.len();
    if m <= 1 {
        return;
    }
    e[m - 1] = 0.0;
    for l in 0..m {
        let mut iter = 0usize;
        loop {
            let mut k = l;
            while k + 1 < m {
                let dd = d[k].abs() + d[k + 1].abs();
                if e[k].abs() <= 1e-15 * dd {
                    break;
                }
                k += 1;
            }
            if k == l {
                break;
            }
            iter += 1;
            assert!(iter <= 80, "tql1 eigenvalue solver did not converge (l = {})", l);

            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[k] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });

            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut broke = false;

            for i in (l..k).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[k] = 0.0;
                    broke = true;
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
            if broke {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[k] = 0.0;
        }
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
}

/// 全正交化 Lanczos 演算法：精準估計稀疏對稱正定矩陣 K 的最小與最大特徵值
fn lanczos_spectral_bounds(sym_k: &SymK, steps: usize) -> (f64, f64) {
    let n = sym_k.n_int;
    let m_steps = steps.min(n);
    let mut rng = SplitMix64(0x2026_02_E8);
    let mut v0 = vec![0.0_f64; n];
    let mut norm2 = 0.0_f64;
    for x in &mut v0 {
        let val = rng.next_normal();
        *x = val;
        norm2 += val * val;
    }
    let inv_n = 1.0 / norm2.sqrt();
    for x in &mut v0 {
        *x *= inv_n;
    }

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m_steps);
    basis.push(v0);
    let mut alpha = Vec::with_capacity(m_steps);
    let mut beta = Vec::with_capacity(m_steps);
    let mut w = vec![0.0_f64; n];

    for j in 0..m_steps {
        sym_k.apply_vec(&basis[j], &mut w);
        if j > 0 {
            let b_prev = beta[j - 1];
            let v_prev = &basis[j - 1];
            for i in 0..n {
                w[i] -= b_prev * v_prev[i];
            }
        }
        let mut aj = 0.0_f64;
        for i in 0..n {
            aj += basis[j][i] * w[i];
        }
        alpha.push(aj);
        for i in 0..n {
            w[i] -= aj * basis[j][i];
        }
        // 全重正交化確保零幽靈特徵值
        for q in &basis {
            let mut proj = 0.0_f64;
            for i in 0..n {
                proj += q[i] * w[i];
            }
            for i in 0..n {
                w[i] -= proj * q[i];
            }
        }
        let mut bn2 = 0.0_f64;
        for &wi in &w {
            bn2 += wi * wi;
        }
        let bj = bn2.sqrt();
        if j + 1 < m_steps && bj > 1e-12 {
            beta.push(bj);
            let inv_b = 1.0 / bj;
            let mut v_next = vec![0.0_f64; n];
            for i in 0..n {
                v_next[i] = w[i] * inv_b;
            }
            basis.push(v_next);
        } else {
            beta.push(0.0);
            break;
        }
    }

    tridiag_eigenvalues(&mut alpha, &mut beta);
    (alpha[0], *alpha.last().unwrap())
}

/// 計算區間 [a, b] 上 f(x) = 0.5 * x^{-1/2} 與 g(x) = 0.5 * x^{1/2} 之精確 Chebyshev 係數
fn chebyshev_half_sqrt_coeffs(a: f64, b: f64, m_deg: usize) -> (Vec<f64>, Vec<f64>) {
    let c0 = 0.5 * (b + a);
    let c1 = 0.5 * (b - a);
    let nq = (2 * m_deg + 64).max(256);
    let mut fx = Vec::with_capacity(nq);
    let mut fp = Vec::with_capacity(nq);
    let mut thetas = Vec::with_capacity(nq);

    for j in 0..nq {
        let th = ((j as f64) + 0.5) * PI / (nq as f64);
        let x = c0 + c1 * th.cos();
        thetas.push(th);
        fx.push(0.5 / x.sqrt());
        fp.push(0.5 * x.sqrt());
    }

    let scale = 2.0 / (nq as f64);
    let mut cx = vec![0.0_f64; m_deg + 1];
    let mut cp = vec![0.0_f64; m_deg + 1];
    for k in 0..=m_deg {
        let kf = k as f64;
        let mut sx = 0.0_f64;
        let mut sp = 0.0_f64;
        for j in 0..nq {
            let cos_k = (kf * thetas[j]).cos();
            sx += fx[j] * cos_k;
            sp += fp[j] * cos_k;
        }
        cx[k] = scale * sx;
        cp[k] = scale * sp;
    }
    cx[0] *= 0.5;
    cp[0] *= 0.5;
    (cx, cp)
}

struct CorrelatorBlock {
    /// 子區域 A_max 內每個節點對應到原始 LatticePatch 的索引
    old_nodes: Vec<usize>,
    /// 對稱正定兩點關聯矩陣 X = 0.5 * K^{-1/2}（展平 m*m）
    x_mat: Vec<f64>,
    /// 對稱正定兩點關聯矩陣 P = 0.5 * K^{1/2}（展平 m*m）
    p_mat: Vec<f64>,
    #[allow(dead_code)]
    lam_min: f64,
    #[allow(dead_code)]
    lam_max: f64,
    cheb_deg: usize,
    max_kx_p_residual: f64,
    max_sym_err: f64,
    elapsed_s: f64,
}

/// 多執行緒 Block-Chebyshev 求解器：精準計算半徑 r_max 球內之完整基態關聯子矩陣 (X, P)
fn compute_ground_state_correlators(
    patch: &LatticePatch,
    op: &WeightedLaplacian,
    dirichlet_frac: f64,
    mass_field: f64,
    r_max_sub: f64,
) -> CorrelatorBlock {
    let t0 = Instant::now();
    let sym_k = SymK::from_dec(patch, op, dirichlet_frac, mass_field);
    let (lam_min, lam_max) = lanczos_spectral_bounds(&sym_k, 96);

    // 嚴格包絡譜區間 [a, b]，依 Bernstein 橢圓半徑自動決定達到 1e-12 精度所需 Chebyshev 階數
    let a = (0.82 * lam_min).max(1e-7);
    let b = 1.02 * lam_max;
    let c0 = 0.5 * (b + a);
    let inv_c1 = 2.0 / (b - a);
    let sq_cond = (b / a).sqrt();
    let rho = (sq_cond + 1.0) / (sq_cond - 1.0);
    let cheb_deg = (((12.0 * 10.0_f64.ln()) / rho.ln()).ceil() as usize + 18).clamp(64, 680);
    let (cx, cp) = chebyshev_half_sqrt_coeffs(a, b, cheb_deg);

    // 收集 r <= r_max_sub 內所有內域節點，並依半徑遞增排序以利同心球切片
    let r_max2 = r_max_sub * r_max_sub;
    let mut sub_list: Vec<(f64, usize, usize)> = Vec::new();
    for (new_i, &old_i) in sym_k.new_to_old.iter().enumerate() {
        let p = patch.coords[old_i];
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if r2 <= r_max2 {
            sub_list.push((r2, new_i, old_i));
        }
    }
    sub_list.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap_or(Ordering::Equal));

    let m = sub_list.len();
    let sub_new: Vec<usize> = sub_list.iter().map(|t| t.1).collect();
    let old_nodes: Vec<usize> = sub_list.iter().map(|t| t.2).collect();

    const B: usize = 8;
    let num_batches = (m + B - 1) / B;
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(num_batches.max(1));

    let mut x_mat = vec![0.0_f64; m * m];
    let mut p_mat = vec![0.0_f64; m * m];
    let mut max_kx_p_residual = 0.0_f64;

    // 使用 std::thread::scope 零拷貝共享唯讀 SymK，各執行緒獨立處理區塊列
    let sym_k_ref = &sym_k;
    let sub_new_ref = &sub_new;
    let cx_ref = &cx;
    let cp_ref = &cp;

    let chunk_batches = (num_batches + num_threads - 1) / num_threads;
    let thread_results: Vec<(Vec<(usize, Vec<f64>, Vec<f64>)>, f64)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let b_start = tid * chunk_batches;
            let b_end = ((tid + 1) * chunk_batches).min(num_batches);
            if b_start >= b_end {
                continue;
            }
            handles.push(s.spawn(move || {
                let n_int = sym_k_ref.n_int;
                let mut t_prev = vec![[0.0_f64; B]; n_int];
                let mut t_curr = vec![[0.0_f64; B]; n_int];
                let mut t_next = vec![[0.0_f64; B]; n_int];
                let mut acc_x = vec![[0.0_f64; B]; n_int];
                let mut acc_p = vec![[0.0_f64; B]; n_int];
                let mut local_cols = Vec::with_capacity((b_end - b_start) * B);
                let mut local_max_res = 0.0_f64;

                for batch_id in b_start..b_end {
                    let col_start = batch_id * B;
                    let active = (m - col_start).min(B);

                    t_prev.fill([0.0_f64; B]);
                    acc_x.fill([0.0_f64; B]);
                    acc_p.fill([0.0_f64; B]);

                    for lane in 0..active {
                        let node_int = sub_new_ref[col_start + lane];
                        t_prev[node_int][lane] = 1.0;
                        acc_x[node_int][lane] = cx_ref[0];
                        acc_p[node_int][lane] = cp_ref[0];
                    }

                    sym_k_ref.apply_scaled_batch(&t_prev, &mut t_curr, c0, inv_c1);
                    let cx1 = cx_ref[1];
                    let cp1 = cp_ref[1];
                    for i in 0..n_int {
                        for lane in 0..B {
                            acc_x[i][lane] += cx1 * t_curr[i][lane];
                            acc_p[i][lane] += cp1 * t_curr[i][lane];
                        }
                    }

                    for k in 2..=cheb_deg {
                        sym_k_ref.apply_cheb_step_batch(&t_curr, &t_prev, &mut t_next, c0, inv_c1);
                        let cxk = cx_ref[k];
                        let cpk = cp_ref[k];
                        for i in 0..n_int {
                            for lane in 0..B {
                                acc_x[i][lane] += cxk * t_next[i][lane];
                                acc_p[i][lane] += cpk * t_next[i][lane];
                            }
                        }
                        std::mem::swap(&mut t_prev, &mut t_curr);
                        std::mem::swap(&mut t_curr, &mut t_next);
                    }

                    // 精確後驗自檢：驗證 K * X[:, 0] == P[:, 0]（同時認證 K^{-1/2} 與 K^{1/2} 精度）
                    let mut err2 = 0.0_f64;
                    let mut ref2 = 0.0_f64;
                    for i in 0..n_int {
                        let mut kx_i = sym_k_ref.diag[i] * acc_x[i][0];
                        for idx in sym_k_ref.row_ptr[i]..sym_k_ref.row_ptr[i + 1] {
                            kx_i += sym_k_ref.off_vals[idx] * acc_x[sym_k_ref.col_idx[idx]][0];
                        }
                        let diff = kx_i - acc_p[i][0];
                        err2 += diff * diff;
                        ref2 += acc_p[i][0] * acc_p[i][0];
                    }
                    let rel_res = (err2 / ref2.max(1e-30)).sqrt();
                    if rel_res > local_max_res {
                        local_max_res = rel_res;
                    }

                    // 擷取子區域 A_max 對應之 m 個列分量
                    for lane in 0..active {
                        let col_idx = col_start + lane;
                        let mut x_col = Vec::with_capacity(m);
                        let mut p_col = Vec::with_capacity(m);
                        for &row_int in sub_new_ref {
                            x_col.push(acc_x[row_int][lane]);
                            p_col.push(acc_p[row_int][lane]);
                        }
                        local_cols.push((col_idx, x_col, p_col));
                    }
                }
                (local_cols, local_max_res)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (cols, res) in thread_results {
        if res > max_kx_p_residual {
            max_kx_p_residual = res;
        }
        for (c, x_col, p_col) in cols {
            for r in 0..m {
                x_mat[r * m + c] = x_col[r];
                p_mat[r * m + c] = p_col[r];
            }
        }
    }

    // 驗證矩陣對稱性並精確對稱化
    let mut max_sym_err = 0.0_f64;
    for r in 0..m {
        for c in (r + 1)..m {
            let ex = (x_mat[r * m + c] - x_mat[c * m + r]).abs();
            let ep = (p_mat[r * m + c] - p_mat[c * m + r]).abs();
            if ex > max_sym_err {
                max_sym_err = ex;
            }
            if ep > max_sym_err {
                max_sym_err = ep;
            }
            let xm = 0.5 * (x_mat[r * m + c] + x_mat[c * m + r]);
            let pm = 0.5 * (p_mat[r * m + c] + p_mat[c * m + r]);
            x_mat[r * m + c] = xm;
            x_mat[c * m + r] = xm;
            p_mat[r * m + c] = pm;
            p_mat[c * m + r] = pm;
        }
    }

    let _ = &sym_k.old_to_new;
    CorrelatorBlock {
        old_nodes,
        x_mat,
        p_mat,
        lam_min,
        lam_max,
        cheb_deg,
        max_kx_p_residual,
        max_sym_err,
        elapsed_s: t0.elapsed().as_secs_f64(),
    }
}

struct EntanglementSample {
    #[allow(dead_code)]
    r_over_a: f64,
    r_vol_over_a: f64,
    n_sites: usize,
    area_geom_a2: f64,
    area_vor_a2: f64,
    s_vn: f64,
    s_renyi2: f64,
    min_nu: f64,
    min_mod_energy: f64,
}

/// 透過 Cholesky (X_A = L L^T) 與對稱化 M_A = L^T P_A L 精確計算子區域之辛本徵值與糾纏熵
fn evaluate_subsystem_entanglement(
    patch: &LatticePatch,
    op: &WeightedLaplacian,
    block: &CorrelatorBlock,
    local_indices: &[usize],
    r_nominal_over_a: f64,
) -> EntanglementSample {
    let m_tot = block.old_nodes.len();
    let k = local_indices.len();
    assert!(k >= 2, "too few nodes in the subregion");

    // 1. 擷取 k × k 子矩陣 X_A 與 P_A
    let mut xa = vec![0.0_f64; k * k];
    let mut pa = vec![0.0_f64; k * k];
    for i in 0..k {
        let li = local_indices[i];
        for j in 0..k {
            let lj = local_indices[j];
            xa[i * k + j] = block.x_mat[li * m_tot + lj];
            pa[i * k + j] = block.p_mat[li * m_tot + lj];
        }
    }

    // 2. Cholesky 分解 X_A = L * L^T
    let mut l_mat = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = xa[i * k + j];
            for p in 0..j {
                sum -= l_mat[i * k + p] * l_mat[j * k + p];
            }
            if i == j {
                assert!(sum > 0.0, "X_A is not strictly positive definite (pivot {} = {:.3e})", i, sum);
                l_mat[i * k + j] = sum.sqrt();
            } else {
                l_mat[i * k + j] = sum / l_mat[j * k + j];
            }
        }
    }

    // 3. 構造對稱正定相似矩陣 M_A = L^T * P_A * L（與 X_A * P_A 擁有完全相同特徵值 nu_k^2）
    let mut w_mat = vec![0.0_f64; k * k]; // W = P_A * L
    for i in 0..k {
        for j in 0..k {
            let mut sum = 0.0_f64;
            for p in j..k {
                sum += pa[i * k + p] * l_mat[p * k + j];
            }
            w_mat[i * k + j] = sum;
        }
    }
    let mut m_mat = vec![0.0_f64; k * k];
    let mut trace_m = 0.0_f64;
    for i in 0..k {
        for j in i..k {
            let mut sum = 0.0_f64;
            for p in i..k {
                sum += l_mat[p * k + i] * w_mat[p * k + j];
            }
            m_mat[i * k + j] = sum;
            m_mat[j * k + i] = sum;
        }
        trace_m += m_mat[i * k + i];
    }

    // 4. Householder + 隱式 QL 求解 M_A 全部特徵值，並以跡不變量自檢
    let (mut d, mut e) = symmetric_tridiagonalize(&mut m_mat, k);
    tridiag_eigenvalues(&mut d, &mut e);
    let sum_eigs: f64 = d.iter().sum();
    let trace_rel_err = (sum_eigs - trace_m).abs() / trace_m.max(1e-12);
    assert!(
        trace_rel_err < 1e-9,
        "symplectic-eigenvalue trace-invariant self-check failed: rel_err = {:.3e}",
        trace_rel_err
    );

    // 5. 計算馮諾依曼糾纏熵 S_vN、Rényi-2 熵 S_2 與最低模哈密頓能隙 ε_min
    let mut s_vn = 0.0_f64;
    let mut s_renyi2 = 0.0_f64;
    let mut min_nu = f64::INFINITY;
    let mut max_nu = 0.5_f64;

    for &lam in &d {
        let nu_raw = lam.max(0.0).sqrt();
        if nu_raw < min_nu {
            min_nu = nu_raw;
        }
        if nu_raw > max_nu {
            max_nu = nu_raw;
        }
        let nu = nu_raw.max(0.5);
        if nu > 0.5 + 1e-13 {
            let vp = nu + 0.5;
            let vm = nu - 0.5;
            s_vn += vp * vp.ln() - vm * vm.ln();
            s_renyi2 += (2.0 * nu).ln();
        }
    }
    let min_mod_energy = if max_nu > 0.5 + 1e-13 {
        ((max_nu + 0.5) / (max_nu - 0.5)).ln()
    } else {
        f64::INFINITY
    };

    // 6. 計算子區域精確 Voronoi 總體積 V_A 與精確對偶切割邊界面積 A_Vor = sum_{i in A, j not in A} w_ij * d_ij
    let mut in_a = vec![false; patch.coords.len()];
    let mut vol_a = 0.0_f64;
    for &li in local_indices {
        let old_i = block.old_nodes[li];
        in_a[old_i] = true;
        vol_a += op.mass[old_i];
    }
    let mut area_vor = 0.0_f64;
    for &li in local_indices {
        let old_i = block.old_nodes[li];
        let pi = patch.coords[old_i];
        for idx in op.row_ptr[old_i]..op.row_ptr[old_i + 1] {
            let old_j = op.col_idx[idx];
            if !in_a[old_j] {
                let pj = patch.coords[old_j];
                let dij =
                    ((pj[0] - pi[0]).powi(2) + (pj[1] - pi[1]).powi(2) + (pj[2] - pi[2]).powi(2))
                        .sqrt();
                area_vor += op.weights[idx] * dij;
            }
        }
    }

    let a_eff = patch.a_eff;
    let r_vol = (3.0 * vol_a / (4.0 * PI)).cbrt();
    let area_geom_a2 = 4.0 * PI * (r_vol / a_eff).powi(2);

    EntanglementSample {
        r_over_a: r_nominal_over_a,
        r_vol_over_a: r_vol / a_eff,
        n_sites: k,
        area_geom_a2,
        area_vor_a2: area_vor / (a_eff * a_eff),
        s_vn,
        s_renyi2,
        min_nu,
        min_mod_energy,
    }
}

/// 簡單線性迴歸 y = slope * x + intercept，回傳 (slope, intercept, R^2)
fn linear_fit(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let n = xs.len() as f64;
    let mx: f64 = xs.iter().sum::<f64>() / n;
    let my: f64 = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut syy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let slope = sxy / sxx.max(1e-30);
    let intercept = my - slope * mx;
    let r2 = (sxy * sxy) / (sxx * syy).max(1e-30);
    (slope, intercept, r2)
}

/// 三參數最小平方法擬合 S(R) = alpha * A + gamma * ln(R/a) + c0
fn area_log_fit(areas: &[f64], log_rs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let mut ata = [[0.0_f64; 3]; 3];
    let mut aty = [0.0_f64; 3];
    for i in 0..areas.len() {
        let row = [areas[i], log_rs[i], 1.0];
        for r in 0..3 {
            aty[r] += row[r] * ys[i];
            for c in 0..3 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    // 3x3 高斯消去（含部分主元選擇）
    let mut aug = [[0.0_f64; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            aug[r][c] = ata[r][c];
        }
        aug[r][3] = aty[r];
    }
    for col in 0..3 {
        let mut piv = col;
        for r in (col + 1)..3 {
            if aug[r][col].abs() > aug[piv][col].abs() {
                piv = r;
            }
        }
        aug.swap(col, piv);
        let div = aug[col][col];
        for c in col..4 {
            aug[col][c] /= div;
        }
        for r in 0..3 {
            if r != col {
                let factor = aug[r][col];
                for c in col..4 {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
    }
    (aug[0][3], aug[1][3], aug[2][3])
}

/// 生成位於安全 Bulk 殼層 [r_min, r_max] 內之通用非原點觀察者球心（Fibonacci 球面均勻分佈）
fn generate_generic_observer_centers(
    count: usize,
    r_min_over_a: f64,
    r_max_over_a: f64,
    a_eff: f64,
) -> Vec<[f64; 3]> {
    let ga = PI * (3.0 - 5.0_f64.sqrt());
    let mut centers = Vec::with_capacity(count);
    for i in 0..count {
        let frac = ((i as f64) + 0.5) / (count as f64);
        let z = 1.0 - 2.0 * frac;
        let rho = (1.0 - z * z).max(0.0).sqrt();
        let theta = ga * (i as f64);
        // 交錯掃描殼層半徑，讓不同方向同時涵蓋較內與較外位置，避免徑向—角度耦合
        let r_frac = (((i * 7 + 3) % count) as f64 + 0.5) / (count as f64);
        let r = (r_min_over_a + (r_max_over_a - r_min_over_a) * r_frac) * a_eff;
        centers.push([r * rho * theta.cos(), r * rho * theta.sin(), r * z]);
    }
    centers
}

/// 計算樣本均值與無偏標準差 (n - 1)
fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let m = vals.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        return (m, 0.0);
    }
    let var = vals.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / ((n - 1) as f64);
    (m, var.sqrt())
}

/// 計算皮爾森相關係數，用於檢驗不同球心位置是否存在 Dirichlet 外牆洩漏偏誤
fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    sxy / (sxx * syy).sqrt().max(1e-30)
}

struct RadiusEnsembleStats {
    r_over_a: f64,
    r_vol_mean: f64,
    n_sites_mean: f64,
    area_geom_mean: f64,
    area_vor_mean: f64,
    s_vn_mean: f64,
    s_vn_std: f64,
    s_renyi2_mean: f64,
    s_over_geom_mean: f64,
    s_over_geom_cv_pct: f64,
    s_over_vor_mean: f64,
    eps_min_mean: f64,
}

struct Phase2FitSummary {
    label: String,
    power_exp: f64,
    power_std: f64,
    alpha_geom: f64,
    alpha_geom_std: f64,
    r2_geom: f64,
    alpha_vor: f64,
    alpha_vor_std: f64,
    r2_vor: f64,
    alpha_with_log: f64,
    gamma_log: f64,
    gamma_log_std: f64,
    /// 大半徑 (R = 3.8 a_eff) 下跨 16 個非原點觀察者之 S/A_geom 空間均勻度 CV%
    generic_cv_pct: f64,
    /// S/A_geom 與球心距原點距離之相關係數（|corr| 小表示無 Dirichlet 外牆洩漏）
    wall_leak_corr: f64,
    /// 奇異原點 (0,0,0) 在 R = 2.4 a_eff 處與一般觀察者均值之偏差對照
    origin_vs_generic_r24: (f64, f64),
    ensemble: Vec<RadiusEnsembleStats>,
}

/// 執行單一晶格與指定質量場的 Phase 2.1 哥白尼一般觀察者系綜糾纏熵檢驗
fn run_single_phase2_case(
    label: &str,
    patch: &LatticePatch,
    op: &WeightedLaplacian,
    mass_tilde: f64,
    radii_over_a: &[f64],
    print_detail_table: bool,
) -> Phase2FitSummary {
    let mass_field = mass_tilde / patch.a_eff;
    let num_observers = 16usize;
    let c_r_min = 1.15_f64;
    let c_r_max = 2.05_f64;
    let r_max_over_a = radii_over_a.iter().copied().fold(0.0_f64, f64::max);
    // 確保全部 16 個偏移球面在最大半徑時皆 100% 落在 CorrelatorBlock 內部
    let block_r_over_a = c_r_max + r_max_over_a + 0.10;
    assert!(
        block_r_over_a < 0.72 * (patch.radius / patch.a_eff),
        "observer ensemble block is too close to the Dirichlet outer wall"
    );

    let block =
        compute_ground_state_correlators(patch, op, 0.90, mass_field, block_r_over_a * patch.a_eff);

    let centers = generate_generic_observer_centers(num_observers, c_r_min, c_r_max, patch.a_eff);
    let t_ens = Instant::now();

    // 多執行緒並行求解 16 位一般觀察者 × 所有半徑之辛本徵值與糾纏熵
    let block_ref = &block;
    let centers_ref = &centers;
    let radii_ref = radii_over_a;
    let per_observer: Vec<Vec<EntanglementSample>> = std::thread::scope(|s| {
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(num_observers);
        let chunk = (num_observers + num_threads - 1) / num_threads;
        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(num_observers);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut local_out = Vec::with_capacity(end - start);
                for cid in start..end {
                    let c = centers_ref[cid];
                    let mut obs_samples = Vec::with_capacity(radii_ref.len());
                    for &ra in radii_ref {
                        let r_lim2 = (ra * patch.a_eff).powi(2);
                        let local_indices: Vec<usize> = block_ref
                            .old_nodes
                            .iter()
                            .enumerate()
                            .filter_map(|(li, &old_i)| {
                                let p = patch.coords[old_i];
                                let d2 = (p[0] - c[0]).powi(2)
                                    + (p[1] - c[1]).powi(2)
                                    + (p[2] - c[2]).powi(2);
                                if d2 <= r_lim2 { Some(li) } else { None }
                            })
                            .collect();
                        obs_samples.push(evaluate_subsystem_entanglement(
                            patch,
                            op,
                            block_ref,
                            &local_indices,
                            ra,
                        ));
                    }
                    local_out.push(obs_samples);
                }
                local_out
            }));
        }
        let mut all = Vec::with_capacity(num_observers);
        for h in handles {
            all.extend(h.join().unwrap());
        }
        all
    });
    let ens_elapsed = t_ens.elapsed().as_secs_f64();

    // 原點奇異團簇對照診斷（R = 2.4 a_eff）：直接量化原點魔數殼層造成的偏差
    let r24 = 2.4 * patch.a_eff;
    let r24_sq = r24 * r24;
    let origin_idx: Vec<usize> = block
        .old_nodes
        .iter()
        .enumerate()
        .filter_map(|(li, &old_i)| {
            let p = patch.coords[old_i];
            if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= r24_sq {
                Some(li)
            } else {
                None
            }
        })
        .collect();
    let origin_s24 = evaluate_subsystem_entanglement(patch, op, &block, &origin_idx, 2.4);
    let origin_ratio_24 = origin_s24.s_vn / origin_s24.area_geom_a2;

    let mut generic_ratios_24 = Vec::with_capacity(num_observers);
    for c in &centers {
        let local_idx: Vec<usize> = block
            .old_nodes
            .iter()
            .enumerate()
            .filter_map(|(li, &old_i)| {
                let p = patch.coords[old_i];
                let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                if d2 <= r24_sq { Some(li) } else { None }
            })
            .collect();
        let s = evaluate_subsystem_entanglement(patch, op, &block, &local_idx, 2.4);
        generic_ratios_24.push(s.s_vn / s.area_geom_a2);
    }
    let (generic_ratio_24_mean, _) = mean_std(&generic_ratios_24);

    // 彙整各半徑之系綜平均統計量與空間均勻度 CV%
    let mut ensemble = Vec::with_capacity(radii_over_a.len());
    let mut min_nu_global = origin_s24.min_nu;
    for (ri, &ra) in radii_over_a.iter().enumerate() {
        let mut r_vols = Vec::with_capacity(num_observers);
        let mut n_sites = Vec::with_capacity(num_observers);
        let mut a_geoms = Vec::with_capacity(num_observers);
        let mut a_vors = Vec::with_capacity(num_observers);
        let mut svns = Vec::with_capacity(num_observers);
        let mut sr2s = Vec::with_capacity(num_observers);
        let mut r_geoms = Vec::with_capacity(num_observers);
        let mut r_vors = Vec::with_capacity(num_observers);
        let mut epss = Vec::with_capacity(num_observers);

        for obs in &per_observer {
            let s = &obs[ri];
            if s.min_nu < min_nu_global {
                min_nu_global = s.min_nu;
            }
            r_vols.push(s.r_vol_over_a);
            n_sites.push(s.n_sites as f64);
            a_geoms.push(s.area_geom_a2);
            a_vors.push(s.area_vor_a2);
            svns.push(s.s_vn);
            sr2s.push(s.s_renyi2);
            r_geoms.push(s.s_vn / s.area_geom_a2);
            r_vors.push(s.s_vn / s.area_vor_a2);
            epss.push(s.min_mod_energy);
        }

        let (r_vol_mean, _) = mean_std(&r_vols);
        let (n_sites_mean, _) = mean_std(&n_sites);
        let (area_geom_mean, _) = mean_std(&a_geoms);
        let (area_vor_mean, _) = mean_std(&a_vors);
        let (s_vn_mean, s_vn_std) = mean_std(&svns);
        let (s_renyi2_mean, _) = mean_std(&sr2s);
        let (s_over_geom_mean, s_over_geom_std) = mean_std(&r_geoms);
        let (s_over_vor_mean, _) = mean_std(&r_vors);
        let (eps_min_mean, _) = mean_std(&epss);

        ensemble.push(RadiusEnsembleStats {
            r_over_a: ra,
            r_vol_mean,
            n_sites_mean,
            area_geom_mean,
            area_vor_mean,
            s_vn_mean,
            s_vn_std,
            s_renyi2_mean,
            s_over_geom_mean,
            s_over_geom_cv_pct: 100.0 * s_over_geom_std / s_over_geom_mean.max(1e-30),
            s_over_vor_mean,
            eps_min_mean,
        });
    }

    // 1. 對系綜平均曲線做平滑主迴歸（涵蓋全部 7 組無重複半徑 R/a = 1.8 .. 4.2）
    let ens_ag: Vec<f64> = ensemble.iter().map(|e| e.area_geom_mean).collect();
    let ens_av: Vec<f64> = ensemble.iter().map(|e| e.area_vor_mean).collect();
    let ens_lr: Vec<f64> = ensemble.iter().map(|e| e.r_vol_mean.ln()).collect();
    let ens_ls: Vec<f64> = ensemble.iter().map(|e| e.s_vn_mean.ln()).collect();
    let ens_s: Vec<f64> = ensemble.iter().map(|e| e.s_vn_mean).collect();

    let (power_exp, _, _) = linear_fit(&ens_lr, &ens_ls);
    let (alpha_geom, _, r2_geom) = linear_fit(&ens_ag, &ens_s);
    let (alpha_vor, _, r2_vor) = linear_fit(&ens_av, &ens_s);
    let (alpha_with_log, gamma_log, _) = area_log_fit(&ens_ag, &ens_lr, &ens_s);

    // 2. 對 16 位觀察者各自獨立迴歸，估計真實樣本標準差與均值標準誤
    let mut obs_p = Vec::with_capacity(num_observers);
    let mut obs_ag = Vec::with_capacity(num_observers);
    let mut obs_av = Vec::with_capacity(num_observers);
    let mut obs_glog = Vec::with_capacity(num_observers);
    for obs in &per_observer {
        let ag: Vec<f64> = obs.iter().map(|s| s.area_geom_a2).collect();
        let av: Vec<f64> = obs.iter().map(|s| s.area_vor_a2).collect();
        let lr: Vec<f64> = obs.iter().map(|s| s.r_vol_over_a.ln()).collect();
        let ls: Vec<f64> = obs.iter().map(|s| s.s_vn.ln()).collect();
        let sv: Vec<f64> = obs.iter().map(|s| s.s_vn).collect();
        obs_p.push(linear_fit(&lr, &ls).0);
        obs_ag.push(linear_fit(&ag, &sv).0);
        obs_av.push(linear_fit(&av, &sv).0);
        obs_glog.push(area_log_fit(&ag, &lr, &sv).1);
    }
    let (_, power_std) = mean_std(&obs_p);
    let (_, alpha_geom_std) = mean_std(&obs_ag);
    let (_, alpha_vor_std) = mean_std(&obs_av);
    let (_, gamma_log_std) = mean_std(&obs_glog);

    // 3. 檢驗最大完整半徑 (R = 3.8 或最後第二點) 下的跨觀察者均勻度與外牆洩漏相關性
    let check_ri = radii_over_a.len().saturating_sub(2);
    let generic_cv_pct = ensemble[check_ri].s_over_geom_cv_pct;
    let center_dists: Vec<f64> = centers
        .iter()
        .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
        .collect();
    let check_ratios: Vec<f64> = per_observer
        .iter()
        .map(|obs| obs[check_ri].s_vn / obs[check_ri].area_geom_a2)
        .collect();
    let wall_leak_corr = pearson_corr(&center_dists, &check_ratios);

    println!(
        "  [Chebyshev self-check] {:<24} | m*a={:.2} | m_sub={:>4} | degree M={:>3} | ||KX-P||/||P||={:.2e} | min(ν)={:.6} | solve/ensemble {:.2}s/{:.2}s",
        label,
        mass_tilde,
        block.old_nodes.len(),
        block.cheb_deg,
        block.max_kx_p_residual,
        min_nu_global,
        block.elapsed_s,
        ens_elapsed
    );
    let _ = block.max_sym_err;

    if print_detail_table {
        println!(
            "  -- {} (m * a_eff = {:.2}) mean entanglement entropy detail over the 16 generic-observer ensemble (singular origin removed) --",
            label, mass_tilde
        );
        println!(
            "  ----------------------------------------------------------------------------------------------------"
        );
        println!(
            "  {:>5} | {:>6} | {:>8} | {:>8} | {:>14} | {:>8} | {:>9} | {:>7} | {:>9} | {:>6}",
            "R/a",
            "<|A|>",
            "<A_geom>",
            "<A_Vor>",
            "<S_vN> ± σ",
            "<S_R2>",
            "<S/A_g>",
            "CV(R)%",
            "<S/A_V>",
            "<ε_m>"
        );
        println!(
            "  ----------------------------------------------------------------------------------------------------"
        );
        for e in &ensemble {
            println!(
                "  {:>5.2} | {:>6.1} | {:>8.2} | {:>8.2} | {:>6.3} ± {:<5.3} | {:>8.4} | {:>9.5} | {:>6.2}% | {:>9.5} | {:>6.3}",
                e.r_over_a,
                e.n_sites_mean,
                e.area_geom_mean,
                e.area_vor_mean,
                e.s_vn_mean,
                e.s_vn_std,
                e.s_renyi2_mean,
                e.s_over_geom_mean,
                e.s_over_geom_cv_pct,
                e.s_over_vor_mean,
                e.eps_min_mean
            );
        }
        println!(
            "  [Origin diagnostic @ R=2.4a] singular origin S/A_geom = {:.5} vs. 16 non-origin mean = {:.5} (origin deviation {:+.1}%) | wall leakage corr = {:+.3}",
            origin_ratio_24,
            generic_ratio_24_mean,
            100.0 * (origin_ratio_24 - generic_ratio_24_mean) / generic_ratio_24_mean.max(1e-30),
            wall_leak_corr
        );
    }

    Phase2FitSummary {
        label: format!("{} (m*a={:.1})", label, mass_tilde),
        power_exp,
        power_std,
        alpha_geom,
        alpha_geom_std,
        r2_geom,
        alpha_vor,
        alpha_vor_std,
        r2_vor,
        alpha_with_log,
        gamma_log,
        gamma_log_std,
        generic_cv_pct,
        wall_leak_corr,
        origin_vs_generic_r24: (origin_ratio_24, generic_ratio_24_mean),
        ensemble,
    }
}

/// Phase 2.1 總管線：比較 E8->H3 [DEC Voronoi] 與 Z^3 [DEC Voronoi] 的一般觀察者系綜面積律與 κ ± σ 定標
fn run_phase2_entanglement_benchmark(
    qc: &LatticePatch,
    qc_dec: &WeightedLaplacian,
    cubic: &LatticePatch,
    cb_dec: &WeightedLaplacian,
) {
    println!("=========================================================================");
    println!("[Phase 2.1 Copernican generic-observer ensemble] 3D DEC scalar-field black-hole area law (16 non-origin sphere centers)");
    println!("=========================================================================");

    let radii_over_a = [1.8, 2.2, 2.6, 3.0, 3.4, 3.8, 4.2];

    let e8_m0 =
        run_single_phase2_case("E8->H3 [DEC Voronoi]", qc, qc_dec, 0.0, &radii_over_a, true);
    let cb_m0 = run_single_phase2_case(
        "Z^3    [DEC Voronoi]",
        cubic,
        cb_dec,
        0.0,
        &radii_over_a,
        true,
    );
    let e8_m5 = run_single_phase2_case(
        "E8->H3 [DEC Voronoi]",
        qc,
        qc_dec,
        0.5,
        &radii_over_a,
        false,
    );
    let cb_m5 = run_single_phase2_case(
        "Z^3    [DEC Voronoi]",
        cubic,
        cb_dec,
        0.5,
        &radii_over_a,
        false,
    );

    let all_fits = [&e8_m0, &cb_m0, &e8_m5, &cb_m5];
    println!("\n  [6] Phase 2.1 origin-removed ensemble area-law regression summary (error bars are the sample standard deviation over the 16 observers, ± σ)");
    println!(
        "  -------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "  {:<28} | {:>12} | {:>15} | {:>8} | {:>15} | {:>8} | {:>7} | {:>7}",
        "model and field mass",
        "power p ± σ",
        "α_geom ± σ",
        "R²_geom",
        "α_Vor ± σ",
        "R²_Vor",
        "γ_log",
        "CV@3.8a"
    );
    println!(
        "  -------------------------------------------------------------------------------------------------------------"
    );
    for f in &all_fits {
        let _ = (
            f.alpha_with_log,
            f.gamma_log_std,
            f.wall_leak_corr,
            f.origin_vs_generic_r24,
            f.ensemble.len(),
        );
        println!(
            "  {:<28} | {:>5.3} ± {:<4.3} | {:>7.5} ± {:<5.5} | {:>8.5} | {:>7.5} ± {:<5.5} | {:>8.5} | {:>+7.3} | {:>6.2}%",
            f.label,
            f.power_exp,
            f.power_std,
            f.alpha_geom,
            f.alpha_geom_std,
            f.r2_geom,
            f.alpha_vor,
            f.alpha_vor_std,
            f.r2_vor,
            f.gamma_log,
            f.generic_cv_pct
        );
    }

    // 現實物理定標：由貝肯斯坦-霍金熵公式 S_BH = Area / (4 * l_P^2) = N_dof * alpha * Area / a_eff^2
    // 反解普朗克格距定標係數 κ = a_eff / l_P = 2 * sqrt(N_dof * alpha)，並透過誤差傳播給出 ± σ_κ
    let ratio_e8_cb = e8_m0.alpha_geom / cb_m0.alpha_geom;
    println!(
        "\n  [7] unbiased scaling of realistic black-hole entropy (κ = 2*sqrt(N_dof * α), uncertainty propagated from the standard deviation of the 16 generic observers)"
    );
    println!(
        "  -------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "  [Unbiased area-law ratio] α_E8 / α_cubic (m=0) = {:.4}  (literature 3D cubic massless-scalar benchmark α ≈ 0.024 ~ 0.030)",
        ratio_e8_cb
    );
    println!(
        "  -------------------------------------------------------------------------------------------------------------"
    );
    println!(
        "  {:<30} | {:>8} | {:>24} | {:>24}",
        "physical degree-of-freedom assumption (N_dof)", "N_dof", "E8->H3 lattice spacing κ ± σ", "Z^3 cubic lattice spacing κ ± σ"
    );
    println!(
        "  -------------------------------------------------------------------------------------------------------------"
    );
    for &(desc, n_dof) in &[
        ("single real scalar field (baseline check)", 1.0_f64),
        ("Standard Model effective degrees of freedom (SM)", 118.0_f64),
        ("E8 adjoint-representation degrees of freedom (dim E8)", 248.0_f64),
    ] {
        let k_e8 = 2.0 * (n_dof * e8_m0.alpha_geom).sqrt();
        let dk_e8 = 0.5 * k_e8 * (e8_m0.alpha_geom_std / e8_m0.alpha_geom);
        let k_cb = 2.0 * (n_dof * cb_m0.alpha_geom).sqrt();
        let dk_cb = 0.5 * k_cb * (cb_m0.alpha_geom_std / cb_m0.alpha_geom);
        println!(
            "  {:<30} | {:>8.0} | {:>8.4} ± {:<6.4} l_P    | {:>8.4} ± {:<6.4} l_P",
            desc, n_dof, k_e8, dk_e8, k_cb, dk_cb
        );
    }
    println!();
}

/// 執行完整的 Phase 1 + Phase 1.5 基準報告（含微觀算子診斷、去樞紐譜維度流與 3D 真實波包）
fn run_benchmark_pair(
    qc: &LatticePatch,
    cubic: &LatticePatch,
    k_tilde_list: &[f64],
    sigmas_tilde: &[f64],
    geo_sigma_ratio: f64,
    geo_cut_mult: f64,
    ds_bulk_frac: f64,
) {
    println!("=========================================================================");
    println!("[{}D benchmark comparison] {}  vs.  {}", qc.dim, qc.name, cubic.name);
    println!("=========================================================================");

    for patch in [qc, cubic] {
        let deg_min = patch.adj.iter().map(|v| v.len()).min().unwrap_or(0);
        let deg_max = patch.adj.iter().map(|v| v.len()).max().unwrap_or(0);
        let deg_avg =
            patch.adj.iter().map(|v| v.len()).sum::<usize>() as f64 / (patch.coords.len() as f64);
        println!(
            "  {:<26} | vertex count N = {:>6} | R = {:.3} | a_eff = {:.4} | coordination number (min/avg/max) = {}/{:.1}/{}",
            patch.name,
            patch.coords.len(),
            patch.radius,
            patch.a_eff,
            deg_min,
            deg_avg,
            deg_max
        );
    }

    let dirs = sample_unit_directions(qc.dim, 240);
    let bulk_qc = qc.bulk_indices(0.65);
    let bulk_cb = cubic.bulk_indices(0.65);

    // [1] Phase 1：平面波鍵向量色散期望值 PK
    let (disp_qc, eta2_qc) = evaluate_dispersion(qc, &bulk_qc, &dirs, k_tilde_list);
    let (disp_cb, eta2_cb) = evaluate_dispersion(cubic, &bulk_cb, &dirs, k_tilde_list);

    println!(
        "\n  [1] bond-direction dispersion expectation comparison (bulk point counts: quasicrystal {} / cubic {}; sampled {} directions)",
        bulk_qc.len(),
        bulk_cb.len(),
        dirs.len()
    );
    println!("  -----------------------------------------------------------------------");
    println!(
        "  {:>8} | {:>14} | {:>14} | {:>11} | {:>13}",
        "k * a_eff", "quasicrystal RMS error%", "cubic RMS error%", "isotropy improvement", "quasicrystal parity residual"
    );
    println!("  -----------------------------------------------------------------------");
    for (q, c) in disp_qc.iter().zip(disp_cb.iter()) {
        let ratio = if q.aniso_rms_pct > 1e-12 {
            c.aniso_rms_pct / q.aniso_rms_pct
        } else {
            f64::INFINITY
        };
        let _ = (q.aniso_max_min_pct, c.aniso_max_min_pct);
        println!(
            "  {:>8.2} | {:>13.5}% | {:>13.5}% | {:>9.1}x | {:>13.2e}",
            q.k_tilde, q.aniso_rms_pct, c.aniso_rms_pct, ratio, q.parity_imag_max
        );
    }
    println!(
        "  [LIV second-order coefficient] quasicrystal eta_2 = {:+.4} | cubic eta_2 = {:+.4} (parity-odd term eta_1 ≈ 0)",
        eta2_qc, eta2_cb
    );

    // [2] Phase 1.5 / 1.6：建構物理正規化算子（3D 額外納入精確 Voronoi DEC 算子）並執行微觀局域診斷
    let t_op = Instant::now();
    let qc_raw = build_raw_laplacian(qc, &bulk_qc);
    let qc_geo = build_geometric_laplacian(qc, &bulk_qc, geo_sigma_ratio, geo_cut_mult);
    let cb_raw = build_raw_laplacian(cubic, &bulk_cb);
    let cb_geo = build_geometric_laplacian(cubic, &bulk_cb, geo_sigma_ratio, geo_cut_mult);

    let (qc_dec_opt, cb_dec_opt) = if qc.dim == 3 {
        println!();
        (
            Some(build_voronoi_dec_laplacian(qc, &bulk_qc)),
            Some(build_voronoi_dec_laplacian(cubic, &bulk_cb)),
        )
    } else {
        (None, None)
    };

    let mut op_list: Vec<(&LatticePatch, &WeightedLaplacian, &[usize], &str)> = vec![
        (qc, &qc_raw, &bulk_qc, "quasicrystal raw bond graph"),
        (qc, &qc_geo, &bulk_qc, "quasicrystal geo kernel"),
    ];
    if let Some(ref op) = qc_dec_opt {
        op_list.push((qc, op, &bulk_qc, "quasicrystal DEC Voronoi"));
    }
    op_list.push((cubic, &cb_raw, &bulk_cb, "cubic raw bond graph"));
    op_list.push((cubic, &cb_geo, &bulk_cb, "cubic geo kernel"));
    if let Some(ref op) = cb_dec_opt {
        op_list.push((cubic, op, &bulk_cb, "cubic DEC Voronoi"));
    }

    println!(
        "\n  [2] Phase 1.6 operator local-geometry diagnostics (geo kernel width sigma_k = {:.2} a_eff, total construction time {:.2} s)",
        geo_sigma_ratio,
        t_op.elapsed().as_secs_f64()
    );
    println!(
        "  -----------------------------------------------------------------------------------"
    );
    println!(
        "  {:<38} | {:>6} | {:>10} | {:>9} | {:>10}",
        "operator type", "avg neighbors", "local drift RMS", "tensor trace error", "tensor anisotropy"
    );
    println!(
        "  -----------------------------------------------------------------------------------"
    );
    for &(patch, op, bulk, _) in &op_list {
        let diag = diagnose_operator(patch, op, bulk);
        println!(
            "  {:<38} | {:>6.1} | {:>10.5} | {:>9.5} | {:>10.5}",
            op.name, diag.avg_neighbors, diag.drift_rms, diag.trace_err_rms, diag.tensor_aniso_rms
        );
    }

    // [3] Phase 1.5 / 1.6：去樞紐隨機 Bulk 熱源譜維度流 d_s(sigma_tilde)
    let num_sources = 16;
    let mut ds_curves: Vec<(&str, Vec<(f64, f64)>)> = Vec::with_capacity(op_list.len());
    for &(patch, op, _, short_label) in &op_list {
        let seed = if std::ptr::eq(patch, qc) {
            0x15_0001 + (qc.dim as u64)
        } else {
            0x15_0101 + (qc.dim as u64)
        };
        let curve = compute_spectral_dimension_weighted(
            patch,
            op,
            sigmas_tilde,
            ds_bulk_frac,
            num_sources,
            seed,
        );
        ds_curves.push((short_label, curve));
    }

    println!(
        "\n  [3] Phase 1.6 unbiased spectral dimension flow d_s(sigma / a_eff^2) (random {} bulk heat sources; target = {}.00)",
        num_sources, qc.dim
    );
    println!("  -----------------------------------------------------------------------");
    print!("  {:>18} |", "sigma / a_eff^2");
    for &(s, _) in &ds_curves[0].1 {
        print!(" {:>6.2} |", s);
    }
    println!();
    for (label, curve) in &ds_curves {
        print!("  {:>18} |", label);
        for &(_, d) in curve {
            print!(" {:>6.3} |", d);
        }
        println!();
    }

    // [4] Phase 1.6：3D 真實時域高斯波包傳播實測（球面波前圓度 ＋ 定向群速度）
    if qc.dim == 3 {
        println!("\n  [4] Phase 1.6 full time-domain 3D spherical pulse wavefront roundness benchmark (Velocity-Verlet, t = 4.0)");
        for &w0_ratio in &[1.20_f64, 0.85_f64] {
            println!(
                "  -- initial Gaussian pulse width w0 = {:.2} a_eff (peak wavenumber k_peak * a_eff ≈ {:.2}) --",
                w0_ratio,
                2.0_f64.sqrt() / w0_ratio
            );
            println!("  -----------------------------------------------------------------------");
            println!(
                "  {:<36} | {:>9} | {:>9} | {:>9} | {:>9}",
                "operator type", "asphericity%", "cubic Y4 deformation%", "analytic error%", "energy drift"
            );
            println!("  -----------------------------------------------------------------------");
            for &(patch, op, _, _) in &op_list {
                let rep = run_spherical_wave_test(patch, op, w0_ratio, 4.0);
                println!(
                    "  {:<36} | {:>8.4}% | {:>8.4}% | {:>8.4}% | {:>9.2e}",
                    op.name,
                    rep.non_sph_rms_pct,
                    rep.cubic_y4_shift_pct,
                    rep.cont_err_pct,
                    rep.energy_drift
                );
            }
        }

        println!(
            "\n  [5] Phase 1.6 full time-domain 3D directed Gaussian wavepacket group velocity benchmark (k0 * a_eff = 1.25, 5 directions actually run)"
        );
        println!("  -----------------------------------------------------------------------");
        println!(
            "  {:<36} | {:>10} | {:>12} | {:>11}",
            "operator type", "mean group velocity", "group-velocity difference%", "max deflection angle"
        );
        println!("  -----------------------------------------------------------------------");
        for &(patch, op, _, _) in &op_list {
            let rep = run_directed_wavepacket_test(patch, op, 1.25, 1.55, 3.2);
            println!(
                "  {:<36} | {:>10.4} | {:>11.4}% | {:>9.4}°",
                op.name, rep.vg_mean, rep.vg_aniso_pct, rep.max_walkoff_deg
            );
        }
    }
    println!();

    // [Phase 2] 3D 精確 DEC Voronoi 量子標量場基態糾纏熵面積律與普朗克定標
    if let (Some(ref qc_dec), Some(ref cb_dec)) = (qc_dec_opt, cb_dec_opt) {
        run_phase2_entanglement_benchmark(qc, qc_dec, cubic, cb_dec);
    }
}

// ============================================================================
// 第六部分：主程式執行管線
// ============================================================================

fn main() {
    let t_total = Instant::now();
    println!("E8 Planck lattice: observer black-hole emergent universe — Phase 1.6 + Phase 2.1 full benchmark starting\n");

    // 1. 生成 E8 240 根並通過 Cartan 矩陣與模形式 E4(tau) 嚴格自檢
    let (short_par_roots, all_roots) = generate_e8_roots();
    verify_e8_cartan_and_modular_shells(&all_roots);

    // 2. 3D 空間切片實驗：E8 ∩ {q0=0} -> H3 二十面體準晶 vs. 匹配密度立方晶格 Z^3
    let t1 = Instant::now();
    let qc_3d = build_e8_quasicrystal(
        "E8->H3 (3D icosahedral quasicrystal)",
        3,
        &all_roots,
        &short_par_roots,
        ZPhi::new(380, 0),
        ZPhi::new(5, 0),
    );
    let cubic_3d = build_cubic_control("Z^3 (matched-density cubic lattice)", 3, qc_3d.radius, qc_3d.a_eff);
    println!(
        "[mesh built] 3D quasicrystal and cubic control construction time: {:.2} s",
        t1.elapsed().as_secs_f64()
    );

    run_benchmark_pair(
        &qc_3d,
        &cubic_3d,
        &[0.25, 0.50, 1.00, 1.50],
        &[0.25, 0.50, 1.00, 2.00, 3.50, 5.00],
        0.72,
        3.0,
        0.35,
    );

    // 3. 4D 完整投影實驗：E8 -> H4 準晶 vs. 匹配密度超立方晶格 Z^4
    let t2 = Instant::now();
    let qc_4d = build_e8_quasicrystal(
        "E8->H4 (4D full quasicrystal projection)",
        4,
        &all_roots,
        &short_par_roots,
        ZPhi::new(85, 0),
        ZPhi::new(5, 0),
    );
    let cubic_4d = build_cubic_control("Z^4 (matched-density hypercubic lattice)", 4, qc_4d.radius, qc_4d.a_eff);
    println!(
        "[mesh built] 4D quasicrystal and hypercubic control construction time: {:.2} s",
        t2.elapsed().as_secs_f64()
    );

    run_benchmark_pair(
        &qc_4d,
        &cubic_4d,
        &[0.25, 0.50, 1.00, 1.50],
        &[0.15, 0.30, 0.60, 1.00, 1.50, 2.00],
        0.72,
        2.8,
        0.30,
    );

    println!(
        "=========================================================================\n\
         Phase 1.6 + Phase 2.1 all checks completed, total time: {:.2} s\n\
         =========================================================================",
        t_total.elapsed().as_secs_f64()
    );
}
