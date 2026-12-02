module

public import Mathlib.Tactic
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.Tactic.NormDet

/-!
# Link 2 — Axiom I: the E8 even unimodular lattice

Part 1: the E8 Cartan matrix, evenness, unimodularity, and the Sylvester leading
principal minors `[2,3,4,5,6,4,2,1]`.
-/

public section

namespace E8Core.Link2

open Matrix

set_option maxHeartbeats 2000000 in
/-- The E8 Cartan matrix `G_ij = (alpha_i, alpha_j)`. -/
def G : Matrix (Fin 8) (Fin 8) ℤ := !![2,-1,0,0,0,0,-1,0; -1,2,-1,0,0,-1,0,0; 0,-1,2,-1,0,0,0,0; 0,0,-1,2,-1,0,0,0; 0,0,0,-1,2,0,0,-1; 0,-1,0,0,0,2,0,0; -1,0,0,0,0,0,2,0; 0,0,0,0,-1,0,0,2]

theorem G_symm : Gᵀ = G := by decide

theorem G_diag (i : Fin 8) : G i i = 2 := by fin_cases i <;> decide

theorem G_form (x : Fin 8 → ℤ) :
    (∑ i, ∑ j, x i * G i j * x j)
      = 2 * (x 0 ^ 2 + x 1 ^ 2 + x 2 ^ 2 + x 3 ^ 2 + x 4 ^ 2 + x 5 ^ 2 + x 6 ^ 2 + x 7 ^ 2
          - (x 0 * x 1 + x 1 * x 2 + x 2 * x 3 + x 3 * x 4 + x 4 * x 7 + x 1 * x 5 + x 0 * x 6)) := by
  simp [G, Fin.sum_univ_eight]
  ring

theorem G_even (x : Fin 8 → ℤ) : 2 ∣ ∑ i, ∑ j, x i * G i j * x j := by
  rw [G_form]
  exact dvd_mul_right 2 _

theorem G_det : G.det = 1 := by unfold G; eval_det

/-- Leading principal submatrix of order 1. -/
def lead1 : Matrix (Fin 1) (Fin 1) ℤ := G.submatrix (Fin.castLE (by omega : 1 ≤ 8)) (Fin.castLE (by omega : 1 ≤ 8))

def leadLit1 : Matrix (Fin 1) (Fin 1) ℤ := !![2]

theorem lead1_eq : lead1 = leadLit1 := by
  unfold lead1 leadLit1 G
  decide

theorem G_minor1 : (lead1).det = 2 := by
  rw [lead1_eq]
  unfold leadLit1
  eval_det

/-- Leading principal submatrix of order 2. -/
def lead2 : Matrix (Fin 2) (Fin 2) ℤ := G.submatrix (Fin.castLE (by omega : 2 ≤ 8)) (Fin.castLE (by omega : 2 ≤ 8))

def leadLit2 : Matrix (Fin 2) (Fin 2) ℤ := !![2,-1; -1,2]

theorem lead2_eq : lead2 = leadLit2 := by
  unfold lead2 leadLit2 G
  decide

theorem G_minor2 : (lead2).det = 3 := by
  rw [lead2_eq]
  unfold leadLit2
  eval_det

/-- Leading principal submatrix of order 3. -/
def lead3 : Matrix (Fin 3) (Fin 3) ℤ := G.submatrix (Fin.castLE (by omega : 3 ≤ 8)) (Fin.castLE (by omega : 3 ≤ 8))

def leadLit3 : Matrix (Fin 3) (Fin 3) ℤ := !![2,-1,0; -1,2,-1; 0,-1,2]

theorem lead3_eq : lead3 = leadLit3 := by
  unfold lead3 leadLit3 G
  decide

theorem G_minor3 : (lead3).det = 4 := by
  rw [lead3_eq]
  unfold leadLit3
  eval_det

/-- Leading principal submatrix of order 4. -/
def lead4 : Matrix (Fin 4) (Fin 4) ℤ := G.submatrix (Fin.castLE (by omega : 4 ≤ 8)) (Fin.castLE (by omega : 4 ≤ 8))

def leadLit4 : Matrix (Fin 4) (Fin 4) ℤ := !![2,-1,0,0; -1,2,-1,0; 0,-1,2,-1; 0,0,-1,2]

theorem lead4_eq : lead4 = leadLit4 := by
  unfold lead4 leadLit4 G
  decide

theorem G_minor4 : (lead4).det = 5 := by
  rw [lead4_eq]
  unfold leadLit4
  eval_det

/-- Leading principal submatrix of order 5. -/
def lead5 : Matrix (Fin 5) (Fin 5) ℤ := G.submatrix (Fin.castLE (by omega : 5 ≤ 8)) (Fin.castLE (by omega : 5 ≤ 8))

def leadLit5 : Matrix (Fin 5) (Fin 5) ℤ := !![2,-1,0,0,0; -1,2,-1,0,0; 0,-1,2,-1,0; 0,0,-1,2,-1; 0,0,0,-1,2]

theorem lead5_eq : lead5 = leadLit5 := by
  unfold lead5 leadLit5 G
  decide

theorem G_minor5 : (lead5).det = 6 := by
  rw [lead5_eq]
  unfold leadLit5
  eval_det

/-- Leading principal submatrix of order 6. -/
def lead6 : Matrix (Fin 6) (Fin 6) ℤ := G.submatrix (Fin.castLE (by omega : 6 ≤ 8)) (Fin.castLE (by omega : 6 ≤ 8))

def leadLit6 : Matrix (Fin 6) (Fin 6) ℤ := !![2,-1,0,0,0,0; -1,2,-1,0,0,-1; 0,-1,2,-1,0,0; 0,0,-1,2,-1,0; 0,0,0,-1,2,0; 0,-1,0,0,0,2]

theorem lead6_eq : lead6 = leadLit6 := by
  unfold lead6 leadLit6 G
  decide

theorem G_minor6 : (lead6).det = 4 := by
  rw [lead6_eq]
  unfold leadLit6
  eval_det

/-- Leading principal submatrix of order 7. -/
def lead7 : Matrix (Fin 7) (Fin 7) ℤ := G.submatrix (Fin.castLE (by omega : 7 ≤ 8)) (Fin.castLE (by omega : 7 ≤ 8))

def leadLit7 : Matrix (Fin 7) (Fin 7) ℤ := !![2,-1,0,0,0,0,-1; -1,2,-1,0,0,-1,0; 0,-1,2,-1,0,0,0; 0,0,-1,2,-1,0,0; 0,0,0,-1,2,0,0; 0,-1,0,0,0,2,0; -1,0,0,0,0,0,2]

theorem lead7_eq : lead7 = leadLit7 := by
  unfold lead7 leadLit7 G
  decide

theorem G_minor7 : (lead7).det = 2 := by
  rw [lead7_eq]
  unfold leadLit7
  eval_det

/-- Leading principal submatrix of order 8. -/
def lead8 : Matrix (Fin 8) (Fin 8) ℤ := G.submatrix (Fin.castLE (by omega : 8 ≤ 8)) (Fin.castLE (by omega : 8 ≤ 8))

def leadLit8 : Matrix (Fin 8) (Fin 8) ℤ := !![2,-1,0,0,0,0,-1,0; -1,2,-1,0,0,-1,0,0; 0,-1,2,-1,0,0,0,0; 0,0,-1,2,-1,0,0,0; 0,0,0,-1,2,0,0,-1; 0,-1,0,0,0,2,0,0; -1,0,0,0,0,0,2,0; 0,0,0,0,-1,0,0,2]

theorem lead8_eq : lead8 = leadLit8 := by
  unfold lead8 leadLit8 G
  decide

theorem G_minor8 : (lead8).det = 1 := by
  rw [lead8_eq]
  unfold leadLit8
  eval_det

/-! ### Doubled E8 lattice and the D6 orthogonal complement -/

/-- Integer vectors in doubled E8 coordinates. -/
abbrev V := Fin 8 → ℤ

/-- The integer inner product. -/
def dot (u v : V) : ℤ := ∑ i, u i * v i

/-- The doubled E8 lattice predicate: all coordinates of the same parity and total
sum divisible by `4` (i.e. `v = 2x` with `x` in the E8 lattice). -/
def IsDoubledE8 (v : V) : Prop :=
  ((∀ i, 2 ∣ v i) ∨ (∀ i, ¬ 2 ∣ v i)) ∧ 4 ∣ ∑ i, v i

/-- The D6 root directions, tested through the spanning set `2e_i ± 2e_j` (`i < j < 6`). -/
def D6Spanning (v : V) : Prop :=
  ∀ i j : Fin 8, i < j → j.val < 6 →
    (2 * v i + 2 * v j = 0 ∧ 2 * v i - 2 * v j = 0)

/-- **Killer #3 (core):** inside the E8 lattice, orthogonality to D6 forces the first
six coordinates to vanish. -/
theorem D6_perp_iff (v : V) :
    D6Spanning v ↔ (v 0 = 0 ∧ v 1 = 0 ∧ v 2 = 0 ∧ v 3 = 0 ∧ v 4 = 0 ∧ v 5 = 0) := by
  constructor
  · intro h
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · have h1 := (h 0 1 (by decide) (by decide)).1
      have h2 := (h 0 1 (by decide) (by decide)).2
      omega
    · have h1 := (h 1 2 (by decide) (by decide)).1
      have h2 := (h 1 2 (by decide) (by decide)).2
      omega
    · have h1 := (h 2 3 (by decide) (by decide)).1
      have h2 := (h 2 3 (by decide) (by decide)).2
      omega
    · have h1 := (h 3 4 (by decide) (by decide)).1
      have h2 := (h 3 4 (by decide) (by decide)).2
      omega
    · have h1 := (h 4 5 (by decide) (by decide)).1
      have h2 := (h 4 5 (by decide) (by decide)).2
      omega
    · have h1 := (h 0 5 (by decide) (by decide)).1
      have h2 := (h 0 5 (by decide) (by decide)).2
      omega
  · intro h i j hij hj
    have hi : i.val < 6 := by omega
    fin_cases i <;> fin_cases j <;> simp_all

/-- The four minimal vectors of the orthogonal complement. -/
def d2vec (a b : ℤ) : V := fun k => if k = (6 : Fin 8) then a else if k = (7 : Fin 8) then b else 0

/-- Two integer squares summing to `8` with both entries in `[-2,2]` are `+-2` each. -/
theorem int_sq_pair {a b : ℤ} (h : a ^ 2 + b ^ 2 = 8) (h1 : -2 ≤ a) (h2 : a ≤ 2)
    (h3 : -2 ≤ b) (h4 : b ≤ 2) : (a = 2 ∨ a = -2) ∧ (b = 2 ∨ b = -2) := by
  interval_cases a <;> interval_cases b <;> simp_all

/-- **Killer #3 (minimal roots):** the orthogonal complement has only the four minimal
roots `±(0^6, 2, 2)` and `±(0^6, 2, -2)` — i.e. `D2 = A1 + A1`, not `A2`. -/
theorem D6_perp_minimal (v : V) (_hv : IsDoubledE8 v) (hperp : D6Spanning v)
    (hn : dot v v = 8) :
    v = d2vec 2 2 ∨ v = d2vec 2 (-2) ∨ v = d2vec (-2) 2 ∨ v = d2vec (-2) (-2) := by
  obtain ⟨h0, h1, h2, h3, h4, h5⟩ := (D6_perp_iff v).1 hperp
  have hdot : v 6 ^ 2 + v 7 ^ 2 = 8 := by
    unfold dot at hn
    rw [Fin.sum_univ_eight] at hn
    simpa [h0, h1, h2, h3, h4, h5, pow_two] using hn
  have hb6l : -2 ≤ v 6 := by nlinarith [sq_nonneg (v 6), sq_nonneg (v 7)]
  have hb6u : v 6 ≤ 2 := by nlinarith [sq_nonneg (v 6), sq_nonneg (v 7)]
  have hb7l : -2 ≤ v 7 := by nlinarith [sq_nonneg (v 6), sq_nonneg (v 7)]
  have hb7u : v 7 ≤ 2 := by nlinarith [sq_nonneg (v 6), sq_nonneg (v 7)]
  obtain ⟨ha, hb⟩ := int_sq_pair hdot hb6l hb6u hb7l hb7u
  rcases ha with h6 | h6 <;> rcases hb with h7 | h7
  · left
    funext k
    fin_cases k <;> simp [d2vec, h0, h1, h2, h3, h4, h5, h6, h7]
  · right; left
    funext k
    fin_cases k <;> simp [d2vec, h0, h1, h2, h3, h4, h5, h6, h7]
  · right; right; left
    funext k
    fin_cases k <;> simp [d2vec, h0, h1, h2, h3, h4, h5, h6, h7]
  · right; right; right
    funext k
    fin_cases k <;> simp [d2vec, h0, h1, h2, h3, h4, h5, h6, h7]
/-! ### The 240 roots: explicit construction and completeness -/

/-- Sign vector attached to a Boolean pattern. -/
def signVec (b : Fin 8 → Bool) : V := fun i => if b i then 1 else -1

/-- Number of negative signs. -/
def negCount (b : Fin 8 → Bool) : ℕ := (Finset.univ.filter (fun i => b i = false)).card

/-- The 128 half-integer roots: all sign vectors with an even number of minus signs. -/
def halfIntRoots : Finset V :=
  (Finset.univ.filter (fun b : Fin 8 → Bool => negCount b % 2 = 0)).image signVec

/-- A doubled integer root `2 s e_i + 2 t e_j`. -/
noncomputable def pairRoot (i j : Fin 8) (s t : ℤ) : V :=
  fun k => if k = i then 2 * s else if k = j then 2 * t else 0

/-- The 112 integer roots. -/
noncomputable def intRoots : Finset V :=
  (((Finset.univ.filter (fun p : Fin 8 × Fin 8 => p.1 < p.2)).image
      (fun p => pairRoot p.1 p.2 1 1))
   ∪ ((Finset.univ.filter (fun p : Fin 8 × Fin 8 => p.1 < p.2)).image
      (fun p => pairRoot p.1 p.2 1 (-1))))
   ∪ (((Finset.univ.filter (fun p : Fin 8 × Fin 8 => p.1 < p.2)).image
      (fun p => pairRoot p.1 p.2 (-1) 1))
   ∪ ((Finset.univ.filter (fun p : Fin 8 × Fin 8 => p.1 < p.2)).image
      (fun p => pairRoot p.1 p.2 (-1) (-1))))

/-- The full doubled root set. -/
noncomputable def E8RootsDoubled : Finset V := intRoots ∪ halfIntRoots

/-- Membership characterisation for the half-integer roots. -/
theorem mem_halfIntRoots {v : V} :
    v ∈ halfIntRoots ↔ ∃ b : Fin 8 → Bool, negCount b % 2 = 0 ∧ signVec b = v := by
  simp [halfIntRoots, Finset.mem_image, Finset.mem_filter]

/-- Membership characterisation for the integer roots. -/
theorem mem_intRoots {v : V} :
    v ∈ intRoots ↔ ∃ i j : Fin 8, i < j ∧
      (v = pairRoot i j 1 1 ∨ v = pairRoot i j 1 (-1) ∨
       v = pairRoot i j (-1) 1 ∨ v = pairRoot i j (-1) (-1)) := by
  unfold intRoots
  simp only [Finset.mem_union, Finset.mem_image, Finset.mem_filter, Finset.mem_univ,
    true_and]
  constructor
  · rintro ((⟨⟨i, j⟩, hij, h1⟩ | ⟨⟨i, j⟩, hij, h1⟩) |
      (⟨⟨i, j⟩, hij, h1⟩ | ⟨⟨i, j⟩, hij, h1⟩))
    · exact ⟨i, j, hij, Or.inl h1.symm⟩
    · exact ⟨i, j, hij, Or.inr (Or.inl h1.symm)⟩
    · exact ⟨i, j, hij, Or.inr (Or.inr (Or.inl h1.symm))⟩
    · exact ⟨i, j, hij, Or.inr (Or.inr (Or.inr h1.symm))⟩
  · rintro ⟨i, j, hij, h⟩
    rcases h with h | h | h | h
    · exact Or.inl (Or.inl ⟨⟨i, j⟩, hij, h.symm⟩)
    · exact Or.inl (Or.inr ⟨⟨i, j⟩, hij, h.symm⟩)
    · exact Or.inr (Or.inl ⟨⟨i, j⟩, hij, h.symm⟩)
    · exact Or.inr (Or.inr ⟨⟨i, j⟩, hij, h.symm⟩)
/-! ### Completeness of the 240-root list -/

theorem dot_self (v : V) : dot v v = ∑ i, v i ^ 2 := by
  simp [dot, pow_two]

theorem odd_sq_ge_one {a : ℤ} (h : ¬ 2 ∣ a) : 1 ≤ a ^ 2 := by
  have hmod : a % 2 ≠ 0 := by
    rw [Int.dvd_iff_emod_eq_zero] at h
    exact h
  have hne : ¬ Even a := by
    rw [Int.even_iff]
    exact hmod
  obtain ⟨k, hk⟩ := Int.not_even_iff_odd.1 hne
  have hne2 : 2 * k + 1 ≠ 0 := by omega
  have hpos : 0 < (2 * k + 1) ^ 2 := sq_pos_of_ne_zero hne2
  rw [hk]
  omega

theorem sq_one_eq {a : ℤ} (h : a ^ 2 = 1) : a = 1 ∨ a = -1 := by
  have h1 : -1 ≤ a := by nlinarith
  have h2 : a ≤ 1 := by nlinarith
  interval_cases a <;> simp_all

theorem odd_case {v : V} (hodd : ∀ i, ¬ 2 ∣ v i) (h4 : 4 ∣ ∑ i, v i)
    (hn : dot v v = 8) : v ∈ halfIntRoots := by
  have hsum : v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2 + v 4 ^ 2 + v 5 ^ 2 + v 6 ^ 2 + v 7 ^ 2 = 8 := by
    have h := dot_self v
    rw [hn, Fin.sum_univ_eight] at h
    exact h.symm
  have hge : ∀ j : Fin 8, 1 ≤ v j ^ 2 := fun j => odd_sq_ge_one (hodd j)
  have h0 : v 0 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have h1 : v 1 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have h2 : v 2 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have h3 : v 3 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have h4q : v 4 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have h5 : v 5 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have h6 : v 6 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have h7 : v 7 ^ 2 = 1 := by nlinarith [hge 0, hge 1, hge 2, hge 3, hge 4, hge 5, hge 6, hge 7, hsum]
  have hsq : ∀ i : Fin 8, v i ^ 2 = 1 := by
    intro i
    fin_cases i
    · simpa using h0
    · simpa using h1
    · simpa using h2
    · simpa using h3
    · simpa using h4q
    · simpa using h5
    · simpa using h6
    · simpa using h7
  have hpm : ∀ i : Fin 8, v i = 1 ∨ v i = -1 := fun i => sq_one_eq (hsq i)
  let b : Fin 8 → Bool := fun i => decide (v i = 1)
  let S : Finset (Fin 8) := Finset.univ.filter (fun i => v i = -1)
  have hterm : ∀ i : Fin 8, v i = 1 - 2 * (if v i = -1 then (1:ℤ) else 0) := by
    intro i
    rcases hpm i with h | h <;> simp [h]
  have hsumv : (∑ i : Fin 8, v i) = 8 - 2 * (S.card : ℤ) := by
    have h1 : (∑ i : Fin 8, (if v i = -1 then (1:ℤ) else 0)) = (S.card : ℤ) := by
      rw [Finset.card_filter]
      push_cast
      rfl
    calc (∑ i : Fin 8, v i)
        = ∑ i : Fin 8, (1 - 2 * (if v i = -1 then (1:ℤ) else 0)) :=
          Finset.sum_congr rfl (fun i _ => hterm i)
      _ = 8 - 2 * (S.card : ℤ) := by
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, h1]
          norm_num [Fin.sum_univ_eight]
  rw [hsumv] at h4
  obtain ⟨t, ht⟩ := h4
  have hmod : S.card % 2 = 0 := by omega
  have hneg : negCount b = S.card := by
    unfold negCount
    congr 1
    ext i
    simp only [b, S, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · intro hb
      rcases hpm i with h | h
      · rw [h] at hb; simp at hb
      · exact h
    · intro h
      rw [h]
      simp
  apply mem_halfIntRoots.2
  refine ⟨b, ?_, ?_⟩
  · rw [hneg]
    exact hmod
  · funext i
    rcases hpm i with h | h <;> simp [signVec, b, h]
theorem pairRoot_swap (i j : Fin 8) (s t : ℤ) (h : i ≠ j) :
    pairRoot i j s t = pairRoot j i t s := by
  funext k
  unfold pairRoot
  by_cases hki : k = i
  · subst hki
    simp [h]
  · by_cases hkj : k = j
    · subst hkj
      simp [hki]
    · simp [hki, hkj]

theorem even_case {v : V} (heven : ∀ i, 2 ∣ v i) (hn : dot v v = 8) :
    v ∈ intRoots := by
  choose u hu using heven
  have hsumv : ∑ i, (v i) ^ 2 = 8 := by
    have h := dot_self v
    rw [hn] at h
    exact h.symm
  have hsum : ∑ i, u i ^ 2 = 2 := by
    have h2 : ∑ i, (2 * u i) ^ 2 = 4 * ∑ i, u i ^ 2 := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    have h3 : ∑ i, (2 * u i) ^ 2 = 8 := by
      rw [← hsumv]
      apply Finset.sum_congr rfl
      intro i _
      rw [hu i]
    linarith
  have hle : ∀ i, u i ^ 2 ≤ 2 := by
    intro i
    have h1 : u i ^ 2 ≤ ∑ j, u j ^ 2 := by
      refine Finset.single_le_sum (f := fun j => u j ^ 2) ?_ (Finset.mem_univ i)
      intro j _
      exact sq_nonneg (u j)
    linarith [hsum]
  have hbound : ∀ i, -1 ≤ u i ∧ u i ≤ 1 := by
    intro i
    have h := hle i
    constructor <;> nlinarith [sq_nonneg (u i)]
  have hsqval : ∀ i, u i ^ 2 = if u i ≠ 0 then (1:ℤ) else 0 := by
    intro i
    obtain ⟨h1, h2⟩ := hbound i
    interval_cases u i <;> simp
  set S : Finset (Fin 8) := Finset.univ.filter (fun i => u i ≠ 0) with hSdef
  have hcard : (∑ i : Fin 8, u i ^ 2) = ((S).card : ℤ) := by
    have h1 : (∑ i : Fin 8, u i ^ 2)
        = ∑ i : Fin 8, (if u i ≠ 0 then (1:ℤ) else 0) := by
      apply Finset.sum_congr rfl
      intro i _
      exact hsqval i
    rw [h1, hSdef, Finset.card_filter]
    push_cast
    rfl
  have hS : S.card = 2 := by
    have := hcard
    rw [hsum] at this
    omega
  obtain ⟨i, j, hij, hSij⟩ := Finset.card_eq_two.1 hS
  have hi_mem : i ∈ S := by rw [hSij]; simp
  have hj_mem : j ∈ S := by rw [hSij]; simp
  have hi : u i ≠ 0 := by simpa [hSdef] using hi_mem
  have hj : u j ≠ 0 := by simpa [hSdef] using hj_mem
  have hzero : ∀ k, k ≠ i → k ≠ j → u k = 0 := by
    intro k hki hkj
    have hk : k ∉ S := by rw [hSij]; simp [hki, hkj]
    simpa [hSdef] using hk
  have hi_pm : u i = 1 ∨ u i = -1 := by
    have h := hsqval i
    rw [show (if u i ≠ 0 then (1:ℤ) else 0) = 1 from by simp [hi]] at h
    exact sq_one_eq h
  have hj_pm : u j = 1 ∨ u j = -1 := by
    have h := hsqval j
    rw [show (if u j ≠ 0 then (1:ℤ) else 0) = 1 from by simp [hj]] at h
    exact sq_one_eq h
  have hv : v = pairRoot i j (u i) (u j) := by
    funext k
    rw [hu k]
    by_cases hki : k = i
    · rw [hki]
      simp [pairRoot]
    · by_cases hkj : k = j
      · rw [hkj]
        have hji : j ≠ i := fun h => hij h.symm
        simp [pairRoot, hji]
      · rw [hzero k hki hkj]
        simp [pairRoot, hki, hkj]
  rw [mem_intRoots]
  rcases lt_or_gt_of_ne hij with hlt | hgt
  · refine ⟨i, j, hlt, ?_⟩
    rw [hv]
    rcases hi_pm with a | a <;> rcases hj_pm with b | b
    · exact Or.inl (by rw [a, b])
    · exact Or.inr (Or.inl (by rw [a, b]))
    · exact Or.inr (Or.inr (Or.inl (by rw [a, b])))
    · exact Or.inr (Or.inr (Or.inr (by rw [a, b])))
  · refine ⟨j, i, hgt, ?_⟩
    have hv' : v = pairRoot j i (u j) (u i) := by
      rw [hv, pairRoot_swap i j (u i) (u j) hij]
    rw [hv']
    rcases hj_pm with b | b <;> rcases hi_pm with a | a
    · exact Or.inl (by rw [b, a])
    · exact Or.inr (Or.inl (by rw [b, a]))
    · exact Or.inr (Or.inr (Or.inl (by rw [b, a])))
    · exact Or.inr (Or.inr (Or.inr (by rw [b, a])))

/-- The integer roots satisfy the doubled lattice conditions and have norm 8. -/
theorem int_case {v : V} (hv : v ∈ intRoots) :
    (((∀ i, 2 ∣ v i) ∨ (∀ i, ¬ 2 ∣ v i)) ∧ 4 ∣ ∑ i, v i) ∧ dot v v = 8 := by
  rw [mem_intRoots] at hv
  obtain ⟨i, j, hij, h⟩ := hv
  rcases h with h | h | h | h <;> subst h <;>
    fin_cases i <;> fin_cases j <;> simp_all <;> decide

/-- The half-integer roots satisfy the doubled lattice conditions and have norm 8. -/
theorem half_case {v : V} (hv : v ∈ halfIntRoots) :
    (((∀ i, 2 ∣ v i) ∨ (∀ i, ¬ 2 ∣ v i)) ∧ 4 ∣ ∑ i, v i) ∧ dot v v = 8 := by
  rw [mem_halfIntRoots] at hv
  obtain ⟨b, hb, hbv⟩ := hv
  subst hbv
  constructor
  · refine ⟨Or.inr ?_, ?_⟩
    · intro i
      unfold signVec
      split <;> decide
    · have hterm : ∀ i : Fin 8, signVec b i = 1 - 2 * (if b i = false then (1:ℤ) else 0) := by
        intro i
        unfold signVec
        by_cases hc : b i <;> simp [hc]
      have hcard : (∑ i : Fin 8, (if b i = false then (1:ℤ) else 0)) = (negCount b : ℤ) := by
        unfold negCount
        rw [Finset.card_filter]
        push_cast
        rfl
      have hsum : (∑ i : Fin 8, signVec b i) = 8 - 2 * (negCount b : ℤ) := by
        calc (∑ i : Fin 8, signVec b i)
            = ∑ i : Fin 8, (1 - 2 * (if b i = false then (1:ℤ) else 0)) :=
              Finset.sum_congr rfl (fun i _ => hterm i)
          _ = 8 - 2 * (negCount b : ℤ) := by
              rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, hcard]
              norm_num [Fin.sum_univ_eight]
      obtain ⟨t, ht⟩ := Nat.dvd_of_mod_eq_zero hb
      exact ⟨2 - t, by rw [hsum, ht]; push_cast; ring⟩
  · have hsq : ∀ i : Fin 8, (signVec b i) ^ 2 = 1 := by
      intro i
      unfold signVec
      split <;> norm_num
    have hsum : (∑ i : Fin 8, (signVec b i) ^ 2) = 8 := by
      rw [Finset.sum_congr rfl (fun i _ => hsq i)]
      simp
    rw [dot_self]
    exact hsum

/-- **Killer #2: completeness of the 240 doubled roots.** -/
theorem root_completeness (v : V) :
    (IsDoubledE8 v ∧ dot v v = 8) ↔ v ∈ E8RootsDoubled := by
  constructor
  · rintro ⟨⟨heven | hodd, h4⟩, hn⟩
    · exact Finset.mem_union_left _ (even_case heven hn)
    · exact Finset.mem_union_right _ (odd_case hodd h4 hn)
  · intro hv
    rcases Finset.mem_union.1 hv with h | h
    · exact int_case h
    · exact half_case h
end E8Core.Link2



end