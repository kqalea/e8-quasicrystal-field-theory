module

public import Mathlib.Tactic
public import Mathlib.NumberTheory.Zsqrtd.GaussianInt
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.Basic.Real.Basic

set_option maxHeartbeats 2000000

open Matrix

/-!
# Link 4 — Axiom III: 4D Clifford algebra, B3 asymmetry, Kaplan–Shamir mode, D1 isolation

Source engine: `e8_phase9a_m1_domain_wall_chiral_fermions.rs` (v8).
Matrices follow the engine conventions:
`beta = diag(1,1,-1,-1)`, `gamma5 = [[0,I],[I,0]]`, `alpha_j = [[0,sigma_j],[sigma_j,0]]`,
`alpha5 = I * beta * gamma5`.
-/

public section

namespace E8Core.Link4

abbrev M4 := Matrix (Fin 4) (Fin 4) GaussianInt

/-- The imaginary unit of `Z[i]`. -/
def ii : GaussianInt := ⟨0, 1⟩

def beta : M4 := !![1,0,0,0; 0,1,0,0; 0,0,-1,0; 0,0,0,-1]

def gamma5 : M4 := !![0,0,1,0; 0,0,0,1; 1,0,0,0; 0,1,0,0]

def alpha0 : M4 := !![0,0,0,1; 0,0,1,0; 0,1,0,0; 1,0,0,0]

def alpha1 : M4 := !![0,0,0,-ii; 0,0,ii,0; 0,-ii,0,0; ii,0,0,0]

def alpha2 : M4 := !![0,0,1,0; 0,0,0,-1; 1,0,0,0; 0,-1,0,0]

def alpha5 : M4 := ii • (beta * gamma5)

theorem beta_sq : beta * beta = 1 := by decide

theorem gamma5_sq : gamma5 * gamma5 = 1 := by decide

theorem beta_gamma5_anticomm : beta * gamma5 + gamma5 * beta = 0 := by decide

theorem alpha0_beta : alpha0 * beta + beta * alpha0 = 0 := by decide
theorem alpha1_beta : alpha1 * beta + beta * alpha1 = 0 := by decide
theorem alpha2_beta : alpha2 * beta + beta * alpha2 = 0 := by decide

theorem alpha0_sq : alpha0 * alpha0 = 1 := by decide
theorem alpha1_sq : alpha1 * alpha1 = 1 := by decide
theorem alpha2_sq : alpha2 * alpha2 = 1 := by decide

theorem alpha01_anticomm : alpha0 * alpha1 + alpha1 * alpha0 = 0 := by decide
theorem alpha02_anticomm : alpha0 * alpha2 + alpha2 * alpha0 = 0 := by decide
theorem alpha12_anticomm : alpha1 * alpha2 + alpha2 * alpha1 = 0 := by decide

theorem gamma5_alpha0 : gamma5 * alpha0 = alpha0 * gamma5 := by decide
theorem gamma5_alpha1 : gamma5 * alpha1 = alpha1 * gamma5 := by decide
theorem gamma5_alpha2 : gamma5 * alpha2 = alpha2 * gamma5 := by decide

theorem alpha5_beta : alpha5 * beta + beta * alpha5 = 0 := by decide

theorem alpha5_alpha0 : alpha5 * alpha0 + alpha0 * alpha5 = 0 := by decide
theorem alpha5_alpha1 : alpha5 * alpha1 + alpha1 * alpha5 = 0 := by decide
theorem alpha5_alpha2 : alpha5 * alpha2 + alpha2 * alpha5 = 0 := by decide

theorem alpha5_sq : alpha5 * alpha5 = 1 := by decide

theorem ii_mul_neg : (-ii) * ii = (1 : GaussianInt) := by decide

theorem alpha5_eq : (-ii) • alpha5 = beta * gamma5 := by
  unfold alpha5
  rw [smul_smul, ii_mul_neg, one_smul]

/-! ### B3: the anti-wall transformation is not a symmetry -/

section General

variable {R : Type*} [CommRing R]

def betaR : Matrix (Fin 4) (Fin 4) R := !![1,0,0,0; 0,1,0,0; 0,0,-1,0; 0,0,0,-1]

def gamma5R : Matrix (Fin 4) (Fin 4) R := !![0,0,1,0; 0,0,0,1; 1,0,0,0; 0,1,0,0]

/-- The domain-wall Hamiltonian `H = beta M0 + beta gamma5 Ds + beta W`. -/
def hdw (M0 Ds W : R) : Matrix (Fin 4) (Fin 4) R :=
  betaR * (M0 • (1 : Matrix (Fin 4) (Fin 4) R))
    + betaR * gamma5R * (Ds • 1) + betaR * (W • 1)

/-- **Link 4, Theorem 4.2 (B3).** Conjugating by `gamma5` flips the sign of
*all three* terms, in particular it flips `Ds` as well; hence `(M0 -> -M0, psi -> gamma5 psi)`
is not a symmetry at fixed `Ds, W`. -/
theorem B3_conj (M0 Ds W : R) :
    gamma5R * hdw M0 Ds W * gamma5R
      = -(betaR * (M0 • (1 : Matrix (Fin 4) (Fin 4) R)))
        - betaR * gamma5R * (Ds • 1) - betaR * (W • 1) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [hdw, betaR, gamma5R, Matrix.mul_apply, Fin.sum_univ_four] <;> ring

/-- The naive `gamma5` symmetry would flip only `M0`; the two differ exactly by the
`Ds` term. The correct hypothesis is `2 * Ds ≠ 0` (in characteristic 2 the naive
statement would be indistinguishable, so this is genuinely necessary). -/
theorem B3_not_naive (M0 Ds W : R) (h2Ds : (2 : R) * Ds ≠ 0) :
    gamma5R * hdw M0 Ds W * gamma5R
      ≠ -(betaR * (M0 • (1 : Matrix (Fin 4) (Fin 4) R)))
        + betaR * gamma5R * (Ds • 1) + betaR * (W • 1) := by
  intro h
  have h02 := congrFun (congrFun h 0) 2
  simp [hdw, betaR, gamma5R, Matrix.mul_apply, Fin.sum_univ_four] at h02
  apply h2Ds
  linear_combination -h02

/-- Real specialization: a nonzero `Ds` really breaks the naive `gamma5` symmetry. -/
theorem B3_not_naive_real (M0 Ds W : ℝ) (hDs : Ds ≠ 0) :
    gamma5R * hdw M0 Ds W * gamma5R
      ≠ -(betaR * (M0 • (1 : Matrix (Fin 4) (Fin 4) ℝ)))
        + betaR * gamma5R * (Ds • 1) + betaR * (W • 1) := by
  apply B3_not_naive
  exact mul_ne_zero (by norm_num : (2:ℝ) ≠ 0) hDs
end General


/-! ### 4.3(a): Kaplan–Shamir domain-wall zero mode

The sharp wall is `M(s) = -M0` for `s < 0` and `+M0` for `s >= 0`. The zero mode is
`psi_s = (1+M0) (1-M0)^{-(s+1)}` on the left and `(1+M0)^{-s}` on the right; it satisfies
the recurrence `(1 + M(s)) psi_s = psi_{s-1}` exactly and decays geometrically both ways.
-/

noncomputable def psi (M0 : ℝ) (s : ℤ) : ℝ :=
  if s < 0 then (1 + M0) * (1 - M0) ^ (-(s + 1)) else (1 + M0) ^ (-s)

noncomputable def wallMass (M0 : ℝ) (s : ℤ) : ℝ := if s < 0 then -M0 else M0

/-- **Link 4, Theorem 4.3(a) (recurrence).** The geometric zero mode satisfies the
exact Kaplan–Shamir recursion at every integer layer. -/
theorem kaplan_recurrence {M0 : ℝ} (h0 : 0 < M0) (h1 : M0 < 1) (s : ℤ) :
    (1 + wallMass M0 s) * psi M0 s = psi M0 (s - 1) := by
  have hM : (1 : ℝ) + M0 ≠ 0 := by linarith
  have hN : (1 : ℝ) - M0 ≠ 0 := by linarith
  unfold psi wallMass
  by_cases hs : s < 0
  · have hs1 : s - 1 < 0 := by omega
    simp only [hs, hs1, ite_true]
    have key : (1 - M0) ^ (-(s + 1)) * (1 - M0) = (1 - M0) ^ (-s) := by
      rw [show -s = -(s + 1) + 1 by ring, zpow_add_one₀ hN]
    have hM0 : (1 + -M0 : ℝ) = 1 - M0 := by ring
    rw [hM0, mul_comm (1 - M0) ((1 + M0) * (1 - M0) ^ (-(s + 1))),
        mul_assoc (1 + M0) ((1 - M0) ^ (-(s + 1))) (1 - M0), key]
    rw [show -(s - 1 + 1) = -s by ring]
  · have hs0 : 0 ≤ s := by omega
    rcases (by omega : s = 0 ∨ 0 < s) with hzero | hspos
    · subst hzero
      norm_num [psi, wallMass]
    · have hs1 : ¬ (s - 1 < 0) := by omega
      simp only [hs, hs1, ite_false]
      have hexp : -(s - 1) = -s + 1 := by ring
      rw [hexp, mul_comm (1 + M0) ((1 + M0) ^ (-s)), ← zpow_add_one₀ hM]

/-- Right-hand closed form: `psi n = (1+M0)^{-n}`. -/
theorem psi_right (M0 : ℝ) (n : ℕ) : psi M0 (n : ℤ) = ((1 + M0)⁻¹) ^ n := by
  unfold psi
  have hn : ¬ ((n : ℤ) < 0) := by omega
  simp only [hn, ite_false]
  rw [zpow_neg, zpow_natCast, inv_pow]

/-- Left-hand closed form: `psi (-(n+1)) = (1+M0) (1-M0)^n`. -/
theorem psi_left (M0 : ℝ) (n : ℕ) :
    psi M0 (-(n : ℤ) - 1) = (1 + M0) * (1 - M0) ^ n := by
  unfold psi
  have hn : (-(n : ℤ) - 1) < 0 := by omega
  simp only [hn, ite_true]
  have hexp : -(-(n : ℤ) - 1 + 1) = (n : ℤ) := by ring
  rw [hexp, zpow_natCast]

/-- **Strict exponential decay to the right.** -/
theorem psi_decay_right {M0 : ℝ} (h0 : 0 < M0) (n : ℕ) :
    psi M0 ((n : ℤ) + 1) < psi M0 (n : ℤ) := by
  have e1 : (n : ℤ) + 1 = ((n + 1 : ℕ) : ℤ) := by push_cast; ring
  rw [e1, psi_right M0 (n + 1), psi_right M0 n]
  have hr0 : 0 < (1 + M0)⁻¹ := by positivity
  have hr1 : (1 + M0)⁻¹ < 1 := by
    exact inv_lt_one_of_one_lt₀ (by linarith : (1 : ℝ) < 1 + M0)
  rw [pow_succ]
  have hpos : 0 < ((1 + M0)⁻¹) ^ n := pow_pos hr0 n
  simpa using mul_lt_mul_of_pos_left hr1 hpos

/-- **Strict exponential decay to the left.** -/
theorem psi_decay_left {M0 : ℝ} (h0 : 0 < M0) (h1 : M0 < 1) (n : ℕ) :
    psi M0 (-((n : ℤ) + 1) - 1) < psi M0 (-(n : ℤ) - 1) := by
  have e1 : -((n : ℤ) + 1) - 1 = -((n + 1 : ℕ) : ℤ) - 1 := by push_cast; ring
  rw [e1, psi_left, psi_left]
  have hN0 : 0 < 1 - M0 := by linarith
  have hN1 : 1 - M0 < 1 := by linarith
  rw [pow_succ]
  have hpos : 0 < (1 - M0) ^ n := pow_pos hN0 n
  have this : (1 - M0) ^ n * (1 - M0) < (1 - M0) ^ n := by
    simpa using mul_lt_mul_of_pos_left hN1 hpos
  have hposM : 0 < 1 + M0 := by linarith
  exact mul_lt_mul_of_pos_left this hposM

/-! ### D1: the two-hop isolation bound `d >= 2 r_hop` -/

/-- **Link 4, Theorem 4.3(b): D1 two-hop isolation.**
For a one-hop range `r >= 1`, regions `A = [1, nA]` and `B = [nA+d+1, N]` allow a
two-hop bridge if and only if `d < 2 r`. -/
theorem d1_two_hop_iff (r nA d N : ℕ) (hr : 1 ≤ r) (hnA : 1 ≤ nA)
    (hN : nA + d + 1 ≤ N) :
    (¬ ∃ x y z : ℕ, 1 ≤ x ∧ x ≤ nA ∧ nA + d + 1 ≤ z ∧ z ≤ N ∧
        |(x : ℤ) - (y : ℤ)| ≤ (r : ℤ) ∧ |(z : ℤ) - (y : ℤ)| ≤ (r : ℤ))
      ↔ 2 * r ≤ d := by
  constructor
  · intro h
    by_contra hc
    push Not at hc
    by_cases hcase : d + 1 ≤ r
    · apply h
      refine ⟨nA, nA + d + 1, nA + d + 1, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · rw [abs_le]
        constructor <;> omega
      · rw [abs_le]
        constructor <;> omega
    · push Not at hcase
      apply h
      refine ⟨nA, nA + r, nA + d + 1, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · rw [abs_le]
        constructor <;> omega
      · rw [abs_le]
        constructor <;> omega
  · intro h
    rintro ⟨x, y, z, hx1, hxn, hz1, hzN, hxy, hzy⟩
    have hxy' : (x : ℤ) - (y : ℤ) ≤ (r : ℤ) := (abs_le.1 hxy).2
    have hyx' : -((r : ℤ)) ≤ (x : ℤ) - (y : ℤ) := (abs_le.1 hxy).1
    have hzy' : (z : ℤ) - (y : ℤ) ≤ (r : ℤ) := (abs_le.1 hzy).2
    have hyz' : -((r : ℤ)) ≤ (z : ℤ) - (y : ℤ) := (abs_le.1 hzy).1
    have h1 : (1 : ℤ) ≤ (x : ℤ) := by exact_mod_cast hx1
    have h2 : (x : ℤ) ≤ (nA : ℤ) := by exact_mod_cast hxn
    have h3 : (nA : ℤ) + (d : ℤ) + 1 ≤ (z : ℤ) := by exact_mod_cast hz1
    omega

end E8Core.Link4
end
