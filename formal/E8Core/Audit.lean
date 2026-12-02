module

public import E8Core.Rings.GoldenInt
public import E8Core.Link2_E8LatticeD6
public import E8Core.Link3_IcosahedronK4
public import E8Core.Link4_CliffordDW
public import E8Core.Link8_A5AndDualWall

/-! # Audit -- #print axioms for every public theorem of the five modules cited by Paper 2.

This is the Paper-2 subset of the full project audit. Every dependency set must lie
inside {propext, Classical.choice, Quot.sound}; tools/verify_lean.sh enforces it.

The eight leadN_eq theorems of Link2_E8LatticeD6 are included here (they were not in
the original project-wide audit list), so the audited count equals the declared count:
6 + 35 + 14 + 31 + 24 = 110. -/

public section

#print axioms E8Core.Rings.phi_sq
#print axioms E8Core.Rings.phi_sq_pow
#print axioms E8Core.Rings.phi_ne_zero
#print axioms E8Core.Rings.phi_ne_one
#print axioms E8Core.Rings.phi_neg_sq
#print axioms E8Core.Rings.phi_four
#print axioms E8Core.Link3.icosa_k4
#print axioms E8Core.Link3.cube_axis
#print axioms E8Core.Link3.cube_diag
#print axioms E8Core.Link3.cube_gap
#print axioms E8Core.Link3.cube_gap_pos
#print axioms E8Core.Link3.perms_nodup
#print axioms E8Core.Link3.Ih_card
#print axioms E8Core.Link3.g3p_mem
#print axioms E8Core.Link3.g5p_mem
#print axioms E8Core.Link3.gNp_mem
#print axioms E8Core.Link3.Ih_closed_g3
#print axioms E8Core.Link3.Ih_closed_g5
#print axioms E8Core.Link3.Ih_closed_gN
#print axioms E8Core.Link3.Ih_iso
#print axioms E8Core.Link2.G_symm
#print axioms E8Core.Link2.G_diag
#print axioms E8Core.Link2.G_form
#print axioms E8Core.Link2.G_even
#print axioms E8Core.Link2.G_det
#print axioms E8Core.Link2.G_minor1
#print axioms E8Core.Link2.G_minor2
#print axioms E8Core.Link2.G_minor3
#print axioms E8Core.Link2.G_minor4
#print axioms E8Core.Link2.G_minor5
#print axioms E8Core.Link2.G_minor6
#print axioms E8Core.Link2.G_minor7
#print axioms E8Core.Link2.G_minor8
#print axioms E8Core.Link2.D6_perp_iff
#print axioms E8Core.Link2.D6_perp_minimal
#print axioms E8Core.Link2.int_sq_pair
#print axioms E8Core.Link2.mem_halfIntRoots
#print axioms E8Core.Link2.mem_intRoots
#print axioms E8Core.Link2.dot_self
#print axioms E8Core.Link2.odd_sq_ge_one
#print axioms E8Core.Link2.sq_one_eq
#print axioms E8Core.Link2.odd_case
#print axioms E8Core.Link2.pairRoot_swap
#print axioms E8Core.Link2.even_case
#print axioms E8Core.Link2.int_case
#print axioms E8Core.Link2.half_case
#print axioms E8Core.Link2.root_completeness
#print axioms E8Core.Link4.beta_sq
#print axioms E8Core.Link4.gamma5_sq
#print axioms E8Core.Link4.beta_gamma5_anticomm
#print axioms E8Core.Link4.alpha0_beta
#print axioms E8Core.Link4.alpha1_beta
#print axioms E8Core.Link4.alpha2_beta
#print axioms E8Core.Link4.alpha0_sq
#print axioms E8Core.Link4.alpha1_sq
#print axioms E8Core.Link4.alpha2_sq
#print axioms E8Core.Link4.alpha01_anticomm
#print axioms E8Core.Link4.alpha02_anticomm
#print axioms E8Core.Link4.alpha12_anticomm
#print axioms E8Core.Link4.gamma5_alpha0
#print axioms E8Core.Link4.gamma5_alpha1
#print axioms E8Core.Link4.gamma5_alpha2
#print axioms E8Core.Link4.alpha5_beta
#print axioms E8Core.Link4.alpha5_alpha0
#print axioms E8Core.Link4.alpha5_alpha1
#print axioms E8Core.Link4.alpha5_alpha2
#print axioms E8Core.Link4.alpha5_sq
#print axioms E8Core.Link4.ii_mul_neg
#print axioms E8Core.Link4.alpha5_eq
#print axioms E8Core.Link4.B3_conj
#print axioms E8Core.Link4.B3_not_naive
#print axioms E8Core.Link4.B3_not_naive_real
#print axioms E8Core.Link4.kaplan_recurrence
#print axioms E8Core.Link4.psi_right
#print axioms E8Core.Link4.psi_left
#print axioms E8Core.Link4.psi_decay_right
#print axioms E8Core.Link4.psi_decay_left
#print axioms E8Core.Link4.d1_two_hop_iff
#print axioms E8Core.Link8.ew_det_zero
#print axioms E8Core.Link8.photon_massless
#print axioms E8Core.Link8.photon_Z_orthogonal
#print axioms E8Core.Link8.Z_mass
#print axioms E8Core.Link8.rho_eq_one
#print axioms E8Core.Link8.omega_four
#print axioms E8Core.Link8.omega_five
#print axioms E8Core.Link8.omega_six
#print axioms E8Core.Link8.cube_sum_zero
#print axioms E8Core.Link8.z3_general
#print axioms E8Core.Link8.z3_sum_one
#print axioms E8Core.Link8.z3_sum_two
#print axioms E8Core.Link8.z3_sum_three
#print axioms E8Core.Link8.kick_cancel
#print axioms E8Core.Link8.drift_invariant
#print axioms E8Core.Link8.gr1_U_sq
#print axioms E8Core.Link8.gr1_U_det
#print axioms E8Core.Link8.gr1_S0_sq
#print axioms E8Core.Link8.gr1_S_sq
#print axioms E8Core.Link8.gr1_SU_comm
#print axioms E8Core.Link8.gr1_S0_eig1
#print axioms E8Core.Link8.gr1_S_eig1
#print axioms E8Core.Link8.gr1_sin_sq
#print axioms E8Core.Link8.gr1_tan
#print axioms E8Core.Link2.lead1_eq
#print axioms E8Core.Link2.lead2_eq
#print axioms E8Core.Link2.lead3_eq
#print axioms E8Core.Link2.lead4_eq
#print axioms E8Core.Link2.lead5_eq
#print axioms E8Core.Link2.lead6_eq
#print axioms E8Core.Link2.lead7_eq
#print axioms E8Core.Link2.lead8_eq

end