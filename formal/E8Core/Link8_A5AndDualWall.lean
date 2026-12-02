module

public import Mathlib.Tactic
public import Mathlib.Basic.Real.Basic
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.Basic.Complex.Basic

/-!
# Link 8 — Axiom V finale: electroweak, Z3 x Z3 colour singlet, non-abelian Gauss law

(8.2) neutral gauge-boson mass matrix: det = 0, photon massless and orthogonal to Z, rho = 1.
(8.3) the Z3 x Z3 colour-singlet selection rule.
(8.4) abstract symplectic-leapfrog Gauss-law conservation: drift invariance and the
      pairwise cancellation of the kick's anti-Hermitian contributions.
(8.1) the A5-perpendicular golden-ratio mixing is recorded as a separate open item.
-/

public section

namespace E8Core.Link8

open Matrix

/-! ### 8.2 Electroweak breaking -/

noncomputable def Mneutral (g1 g2 v : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![v ^ 2 / 4 * g2 ^ 2, -(v ^ 2 / 4 * g1 * g2);
     -(v ^ 2 / 4 * g1 * g2), v ^ 2 / 4 * g1 ^ 2]

/-- **8.2(a): the neutral mass matrix is singular.** -/
theorem ew_det_zero (g1 g2 v : ℝ) : (Mneutral g1 g2 v).det = 0 := by
  simp [Mneutral, Matrix.det_fin_two]
  ring

/-- **8.2(a): the photon `(g1, g2)` has exactly zero mass.** -/
theorem photon_massless (g1 g2 v : ℝ) :
    Mneutral g1 g2 v *ᵥ ![g1, g2] = 0 := by
  ext i
  fin_cases i <;>
    simp [Mneutral, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> ring_nf

/-- **8.2(b): the `Z^0` eigenvector `(g2, -g1)` is orthogonal to the photon.** -/
theorem photon_Z_orthogonal (g1 g2 : ℝ) : g1 * g2 + g2 * (-g1) = 0 := by ring

/-- **8.2(b): `M_Z^2 = (v^2/4)(g1^2 + g2^2)`.** -/
theorem Z_mass (g1 g2 v : ℝ) :
    Mneutral g1 g2 v *ᵥ ![g2, -g1] = (v ^ 2 / 4 * (g1 ^ 2 + g2 ^ 2)) • ![g2, -g1] := by
  ext i
  fin_cases i <;>
    simp [Mneutral, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> ring_nf

/-- **8.2(c): custodial ratio `rho = M_W^2/(M_Z^2 cos^2 theta_W) = 1`.** -/
theorem rho_eq_one (g1 g2 v : ℝ) (hv : v ≠ 0) (hg : g2 ≠ 0)
    (hden : g1 ^ 2 + g2 ^ 2 ≠ 0) :
    (v ^ 2 / 4 * g2 ^ 2)
        / ((v ^ 2 / 4 * (g1 ^ 2 + g2 ^ 2)) * (g2 ^ 2 / (g1 ^ 2 + g2 ^ 2))) = 1 := by
  field_simp

/-! ### 8.3 `Z3 x Z3` colour-singlet selection rule -/

theorem omega_four {ω : ℂ} (h3 : ω ^ 3 = 1) : ω ^ 4 = ω := by
  rw [show (4 : ℕ) = 3 + 1 by norm_num, pow_add, h3, one_mul, pow_one]

theorem omega_five {ω : ℂ} (h3 : ω ^ 3 = 1) : ω ^ 5 = ω ^ 2 := by
  rw [show (5 : ℕ) = 3 + 2 by norm_num, pow_add, h3, one_mul]

theorem omega_six {ω : ℂ} (h3 : ω ^ 3 = 1) : ω ^ 6 = 1 := by
  rw [show (6 : ℕ) = 3 * 2 by norm_num, pow_mul, h3, one_pow]

/-- A primitive cube root satisfies `1 + w + w^2 = 0`. -/
theorem cube_sum_zero {ω : ℂ} (h3 : ω ^ 3 = 1) (hne : ω ≠ 1) : 1 + ω + ω ^ 2 = 0 := by
  have h : (ω - 1) * (ω ^ 2 + ω + 1) = 0 := by
    have e : (ω - 1) * (ω ^ 2 + ω + 1) = ω ^ 3 - 1 := by ring
    rw [e, h3]; ring
  rcases mul_eq_zero.1 h with h1 | h2
  · exact absurd (sub_eq_zero.1 h1) hne
  · linear_combination h2

/-- **8.3 general form**: for any primitive cube root, the `a - b` phase sum vanishes. -/
theorem z3_general (ζ : ℂ) (hζ3 : ζ ^ 3 = 1) (hζne : ζ ≠ 1) :
    (∑ a : Fin 3, ∑ b : Fin 3, ζ ^ ((a : ℕ) + 3 - (b : ℕ))) = 0 := by
  have h := cube_sum_zero hζ3 hζne
  simp only [Fin.sum_univ_three]
  norm_num
  rw [hζ3, omega_four hζ3, omega_five hζ3]
  linear_combination 3 * h

/-- **8.3: `k = 1` gives `0`** (single quark / diquark cannot cross the wall). -/
theorem z3_sum_one (ω : ℂ) (h3 : ω ^ 3 = 1) (hne : ω ≠ 1) :
    (∑ a : Fin 3, ∑ b : Fin 3, ω ^ ((a : ℕ) + 3 - (b : ℕ))) = 0 :=
  z3_general ω h3 hne

/-- **8.3: `k = 2` gives `0`.** -/
theorem z3_sum_two (ω : ℂ) (h3 : ω ^ 3 = 1) (hne : ω ≠ 1) :
    (∑ a : Fin 3, ∑ b : Fin 3, ω ^ (2 * ((a : ℕ) + 3 - (b : ℕ)))) = 0 := by
  have h6 : ω ^ 6 = 1 := omega_six h3
  have hω2_3 : (ω ^ 2) ^ 3 = 1 := by
    have e : (ω ^ 2) ^ 3 = ω ^ 6 := by ring
    rw [e, h6]
  have hω2_ne : ω ^ 2 ≠ 1 := by
    intro h
    have hω : ω = 1 := by
      calc ω = ω * ω ^ 2 := by rw [h, mul_one]
        _ = ω ^ 3 := by ring
        _ = 1 := h3
    exact hne hω
  have hgen := z3_general (ω ^ 2) hω2_3 hω2_ne
  convert hgen using 1
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro b _
  rw [pow_mul]

/-- **8.3: `k = 3` gives `9`** (only the colour-singlet three-quark state crosses). -/
theorem z3_sum_three (ω : ℂ) (h3 : ω ^ 3 = 1) :
    (∑ a : Fin 3, ∑ b : Fin 3, ω ^ (3 * ((a : ℕ) + 3 - (b : ℕ)))) = 9 := by
  simp only [Fin.sum_univ_three]
  norm_num
  rw [show (9:ℕ) = 3 * 3 by norm_num, pow_mul, h3, one_pow]
  rw [show (12:ℕ) = 3 * 4 by norm_num, pow_mul, h3, one_pow]
  rw [show (15:ℕ) = 3 * 5 by norm_num, pow_mul, h3, one_pow]
  rw [show (6:ℕ) = 3 * 2 by norm_num, pow_mul, h3, one_pow]
  norm_num

/-! ### 8.4 Abstract non-abelian Gauss-law conservation -/

abbrev M3 := Matrix (Fin 3) (Fin 3) ℂ

/-- The anti-Hermitian force contribution of one plaquette's holonomy `P`. -/
noncomputable def kickTerm (P : M3) : M3 := (Complex.I / 2) • (P - Pᴴ)

/-- **8.4(a): the two adjacent holonomies `P` and `P^H` cancel exactly.** -/
theorem kick_cancel (P : M3) : kickTerm P + kickTerm Pᴴ = 0 := by
  unfold kickTerm
  rw [Matrix.conjTranspose_conjTranspose]
  simp [sub_eq_add_neg, add_comm, add_left_comm, add_assoc]

/-- **8.4(b): the drift step leaves the transported electric field invariant.**
With `U' = W U`, `W^H W = 1` and `W E = E W`, one has `U'^H E U' = U^H E U`. -/
theorem drift_invariant {U E W : M3} (hunit : Wᴴ * W = 1) (hcomm : W * E = E * W) :
    (W * U)ᴴ * E * (W * U) = Uᴴ * E * U := by
  have hWE : Wᴴ * E * W = E := by
    calc Wᴴ * E * W = Wᴴ * (E * W) := by rw [Matrix.mul_assoc]
      _ = Wᴴ * (W * E) := by rw [hcomm]
      _ = (Wᴴ * W) * E := by rw [Matrix.mul_assoc]
      _ = E := by rw [hunit, Matrix.one_mul]
  rw [Matrix.conjTranspose_mul]
  calc Uᴴ * Wᴴ * E * (W * U) = Uᴴ * (Wᴴ * E * W) * U := by noncomm_ring
    _ = Uᴴ * E * U := by rw [hWE]

/-! ### 8.1 A5-perpendicular GR1 golden-ratio mixing -/

/-- The unnormalised icosahedral generator `S0 = sqrt5 * S`, with `1/phi = phi - 1`. -/
noncomputable def S0 (r2 φ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![1, r2, r2; r2, -φ, φ - 1; r2, φ - 1, -φ]

/-- The normalised generator `S = (sqrt5/5) S0`. -/
noncomputable def Sg (r2 r5 φ : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  (r5 / 5) • S0 r2 φ

/-- The `mu-tau` permutation `U`, commuting with `Sg` (Klein four-group). -/
noncomputable def Ug : Matrix (Fin 3) (Fin 3) ℝ :=
  !![-1, 0, 0; 0, 0, -1; 0, -1, 0]

theorem gr1_U_sq : Ug * Ug = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Ug, Matrix.mul_apply, Fin.sum_univ_three]

theorem gr1_U_det : Ug.det = 1 := by
  simp [Ug, Matrix.det_fin_three]

theorem gr1_S0_sq {r2 φ : ℝ} (h2 : r2 ^ 2 = 2) (hφ : φ ^ 2 = φ + 1) :
    S0 r2 φ * S0 r2 φ = (5 : ℝ) • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [S0, Matrix.mul_apply, Fin.sum_univ_three, Matrix.smul_apply] <;>
    nlinarith [h2, hφ]

theorem gr1_S_sq {r2 r5 φ : ℝ} (h2 : r2 ^ 2 = 2) (h5 : r5 ^ 2 = 5) (hφ : φ ^ 2 = φ + 1)
    (_hr5 : r5 ≠ 0) : Sg r2 r5 φ * Sg r2 r5 φ = 1 := by
  unfold Sg
  rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  rw [gr1_S0_sq h2 hφ]
  rw [smul_smul]
  have hcoef : (r5 / 5) * (r5 / 5) * 5 = 1 := by field_simp; nlinarith [h5]
  rw [hcoef, one_smul]

theorem gr1_SU_comm {r2 r5 φ : ℝ} : Sg r2 r5 φ * Ug = Ug * Sg r2 r5 φ := by
  unfold Sg
  rw [Matrix.mul_smul, Matrix.smul_mul]
  congr 1
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [S0, Ug, Matrix.mul_apply, Fin.sum_univ_three]

/-! #### GR1 eigenvectors and the golden-ratio angle -/

/-- `beta = (sqrt5 - 1)/(2 sqrt2)`, so that `sqrt2 * beta = 1/phi`. -/
noncomputable def beta (r2 r5 : ℝ) : ℝ := (r5 - 1) / (2 * r2)

noncomputable def vGR1 (r2 r5 : ℝ) : Fin 3 → ℝ := ![1, beta r2 r5, beta r2 r5]

noncomputable def vGR1b (r2 r5 : ℝ) : Fin 3 → ℝ :=
  ![2 * beta r2 r5, -1, -1]

noncomputable def vGR1c : Fin 3 → ℝ := ![0, 1, -1]

theorem gr1_S0_eig1 {r2 r5 : ℝ} (h2 : r2 ^ 2 = 2) (h5 : r5 ^ 2 = 5) (hr2 : r2 ≠ 0) :
    S0 r2 ((1 + r5) / 2) *ᵥ vGR1 r2 r5 = r5 • vGR1 r2 r5 := by
  ext i
  fin_cases i <;>
    simp [S0, vGR1, beta, Matrix.mulVec, dotProduct, Fin.sum_univ_three] <;>
    field_simp <;> nlinarith [h2, h5]

theorem gr1_S_eig1 {r2 r5 φ : ℝ} (h2 : r2 ^ 2 = 2) (h5 : r5 ^ 2 = 5)
    (hr2 : r2 ≠ 0) (hφr : 2 * φ = 1 + r5) :
    Sg r2 r5 φ *ᵥ vGR1 r2 r5 = vGR1 r2 r5 := by
  unfold Sg
  rw [Matrix.smul_mulVec]
  have hφv : φ = (1 + r5) / 2 := by linarith [hφr]
  rw [hφv]
  have h0 := gr1_S0_eig1 (r2 := r2) (r5 := r5) h2 h5 hr2
  rw [h0, smul_smul]
  have hcoef : (r5 / 5) * r5 = 1 := by field_simp; nlinarith [h5]
  rw [hcoef, one_smul]
/-- **8.1: the zero-parameter golden-ratio mixing angle.**
`sin^2 theta12 = 2 beta^2/(1+2 beta^2) = (5 - sqrt5)/10`. -/
theorem gr1_sin_sq {r2 r5 : ℝ} (h2 : r2 ^ 2 = 2) (h5 : r5 ^ 2 = 5) (hr2 : r2 ≠ 0) :
    2 * (beta r2 r5) ^ 2 / (1 + 2 * (beta r2 r5) ^ 2) = (5 - r5) / 10 := by
  unfold beta
  field_simp
  nlinarith [h2, h5]

/-- **8.1: `tan theta12 = sqrt2 * beta = (sqrt5 - 1)/2 = 1/phi`.** -/
theorem gr1_tan {r2 r5 φ : ℝ} (_h5 : r5 ^ 2 = 5) (hφ : φ ^ 2 = φ + 1) (hφr : 2 * φ = 1 + r5)
    (hr2 : r2 ≠ 0) : r2 * beta r2 r5 = 1 / φ := by
  have hφ0 : φ ≠ 0 := by
    intro h; rw [h] at hφ; nlinarith
  unfold beta
  field_simp
  nlinarith [_h5, hφ, hφr]

end E8Core.Link8


end