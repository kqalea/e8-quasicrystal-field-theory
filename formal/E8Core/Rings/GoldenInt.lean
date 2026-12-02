module

public import Mathlib.Algebra.QuadraticAlgebra.Defs
public import Mathlib.Tactic

/-!
# GoldenInt — the exact quadratic integer ring `Z[phi]`, `phi^2 = phi + 1`

`GoldenInt` is Mathlib's `QuadraticAlgebra ℤ 1 1`: pairs `(a, b)` representing
`a + b * phi` with `phi^2 = 1 + phi`. It carries a full `CommRing` structure and
a computable `DecidableEq`, so all icosahedron identities can be checked by the
kernel (`decide`) without any floating point.
-/

public section

namespace E8Core.Rings

abbrev GoldenInt := QuadraticAlgebra ℤ 1 1

/-- The golden ratio `phi = (1 + sqrt 5)/2`, satisfying `phi^2 = phi + 1`. -/
@[expose] def phi : GoldenInt := ⟨0, 1⟩

theorem phi_sq : phi * phi = phi + 1 := by decide

theorem phi_sq_pow : phi ^ 2 = phi + 1 := by decide

theorem phi_ne_zero : phi ≠ 0 := by decide

theorem phi_ne_one : phi ≠ 1 := by decide

theorem phi_neg_sq : (-phi) * (-phi) = phi + 1 := by decide

/-- `phi^4 = 3 phi + 2`, the identity behind `1 + phi^4 = 3 phi^2`. -/
theorem phi_four : phi ^ 4 = 3 * phi + 2 := by decide

end E8Core.Rings

end