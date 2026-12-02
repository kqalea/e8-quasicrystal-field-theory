# Reproducing the results

Everything here is plain `rustc`, plain `python3`, and plain `lake`. There are **no external
crates**, no build system beyond the compiler, and no downloaded data. The nine engines
read nothing from disk: the E8 -> H3 point set is generated on the fly from the E6/D6
BFS, and the Monte Carlo uses a fixed integer seed.

## 1. Quick start (about 20 seconds)

Three engines are fast enough to run in CI on every push:

    rustc -O src/e8_phase9b_m3_lattice_aps_index.rs       -o /tmp/m3v2
    rustc -O src/e8_phase10a_m1_nonabelian_ym_dynamics.rs -o /tmp/m1
    rustc -O src/e8_phase10b_m2_electroweak_higgs_e8.rs   -o /tmp/m2

    /tmp/m3v2 > out_m3v2.log
    /tmp/m1   > out_m1.log
    /tmp/m2   > out_m2.log

    python3 tools/compare_log_numbers.py logs/e8_phase9b_m3_lattice_aps_index.log out_m3v2.log
    python3 tools/compare_log_numbers.py logs/e8_phase10a_m1_nonabelian_ym_dynamics.log out_m1.log
    python3 tools/compare_log_numbers.py logs/e8_phase10b_m2_electroweak_higgs_e8.log out_m2.log

Each comparison should end with `numeric sequence identical (N tokens)`.

## 2. All nine engines

| engine | source | wall clock | log |
| --- | --- | --- | --- |
| 1.6 | src/e8_planck_mvp.rs | ~9 s | logs/phase1_e8_planck_mvp.log |
| 7.2 | src/e8_phase7_2_common_lightcone.rs | ~2 s | logs/e8_phase7_2_common_lightcone.log |
| 9A-m1 | src/e8_phase9a_m1_domain_wall_chiral_fermions.rs | ~56 s | logs/e8_phase9a_m1_domain_wall_chiral_fermions.log |
| 9A-m2 | src/e8_phase9a_m2_four_messenger_lightcone.rs | ~33 s | logs/e8_phase9a_m2_paper2_t1.log |
| 9B-m3 v1 | src/e8_phase9b_m3_quasicrystal_aps_index.rs | ~5 s | logs/e8_phase9b_m3_quasicrystal_aps_index.log |
| 9B-m3 v2 | src/e8_phase9b_m3_lattice_aps_index.rs | ~4 s | logs/e8_phase9b_m3_lattice_aps_index.log |
| 10A-m1 | src/e8_phase10a_m1_nonabelian_ym_dynamics.rs | ~7 s | logs/e8_phase10a_m1_nonabelian_ym_dynamics.log |
| 10A-m2 | src/e8_phase10a_m2_quark_confinement_e8_vs_z3.rs | ~20 s | logs/e8_phase10a_m2_paper2_t3.log |
| 10B-m2 | src/e8_phase10b_m2_electroweak_higgs_e8.rs | ~4 s | logs/e8_phase10b_m2_electroweak_higgs_e8.log |

Wall clocks are single-workstation numbers and vary with load; the *numbers* in the logs do not.

## 3. Engines with command-line options

Only `10A-m2` and `9A-m2` take flags. With no flags they reproduce the default log bit for bit.

`10A-m2`:

    --r-cut R        interior radius (default 4.8); r_box scales with it
    --ntau N         Euclidean time extent (default 4)
    --beta-z3 a,b,c  scan several Z^3 SU(2) betas
    --only-su2       three E8 SU(2) points only (~7 s, used for finite-size checks)
    --shift X,Y,Z    move the E8 -> H3 sphere centre off the origin
    --seed-cal20     20-seed calibration of sigma_lin, sigma_4p and c~4 on both lattices
    --e8-seed-scatter  four-seed scatter
    --hodge-audit    DEC Hodge-star positivity and geometry inventory
    --r7-windows     per-window consistent R95
    --offorigin10    ten matched-volume off-origin centres plus a cubic window

The bigger diagnostics are what produced

    logs/e8_phase10a_m2_paper2_t3.log
    logs/e8_phase10a_m2_paper2_t3_scale.log
    logs/e8_phase10a_m2_paper2_t3_seedscatter.log
    logs/e8_phase10a_m2_paper2_t3_finitesize.log
    logs/e8_phase10a_m2_paper2_r1.log
    logs/paper2_r2_offorigin_pulling.log
    logs/paper2_r5_20seeds_windows.log
    logs/paper2_r7_window_offorigin.log

The finite-size log is the concatenation of two runs:

    { echo '[T3-1/2]'; ./t10a2 --r-cut 6.20
      echo '[T3-2/2]'; ./t10a2 --ntau 6 ; } > finitesize.log

`9A-m2`:

    --ylm-probe     1024-direction spherical-harmonic spectrum (~2.4 s extra)
    --global-perm N 0 = original vertex order, 1 = reversed, 2/3 = deterministic shuffles
    --pull-prio N   (superseded; see the note below)

WARNING -- `--pull-prio`: this flag changes only the 3-cell pulling apex while the
shared 2-face fanning rule still uses the lowest index, so the two index orders disagree
and the Euler characteristic breaks. That is an artefact of the flag, **not** a property of
pulling triangulations. `--global-perm` is the correct experiment: it permutes the INPUT
POINT SET before `build_dec_patch`, so both rules see one global order, and all four
orders then give chi = 1 on both lattices.

## 4. Verifying the numbers

`tools/compare_log_numbers.py OLD NEW` extracts every numeric token from two logs
and compares them position by position, ignoring wall-clock values (which carry a timing
keyword on the same line). It is the tool that guards against silent drift when output
strings are edited.

`tools/scan_cjk.py` checks that no engine output line still contains CJK ideographs
or full-width punctuation (comments are exempt).

Both are used by CI.

### Comparing floating point across machines

Same-machine comparison is exact. Cross-machine comparison is not: a double-precision
cancellation can land on a different last digit when the compiler, the FMA contraction or
the libm differ. Two narrow, semantic rules handle that; there is deliberately **no
magnitude floor**.

**Rule 1 — zero invariants.** `--fp-zero-lines` plus `--fp-zero-tol 1e-12` treats a pair
as equal when **both** values are below `1e-12` *and* the column header names a quantity
that is supposed to be zero: Gauss residuals, dual closure, `d_1 d_0`, photon mass,
orthogonal crosstalk, Chebyshev residuals, unitarity, Bessel continued-fraction error, ...
The rule is on the two values, never on their difference. That distinction matters: a 0.9%
change to `A_2(E8) = 7.431e-12` is only `6.9e-14` absolute and would slip through any
difference test.

**Rule 2 — ratios with a machine-zero denominator.** The `1.6` isotropy table divides by a
denominator that *is* a machine zero; the table itself prints it as `0.00000%`. A `3e-17`
ULP difference in that denominator becomes `0.047%` in the resulting `6.8e9` ratio, which
no magnitude threshold can catch. `--fp-zero-ratio` admits such a pair only when the row
literally contains `0.00000%`, the token is a multiplier (trailing `x`), **both** values
exceed `1e6`, and they agree to within `1%`. Genuine physics multipliers are far below
that band and stay strict.

Everything else is compared bit for bit, including the `Y_lm` `A_2`/`A_4` amplitudes that
carry the `l = 4` result. Both directions are checked by mutation on the shipped logs:
`2.44e-15 -> 2.90e-15`, `9.90e-17 -> 9.47e-17`, `6.64e-14 -> 6.51e-14` and
`6.84e9x -> ...` pass, while `7.431e-12 -> 7.500e-12`, `8.380e-13 -> 8.60e-13` and
`5171x -> 5200x` still fail. Strict comparison remains the default.

5. The Lean 4 formalisation

    cd formal
    lake build          # needs leanprover/lean4:v4.36.0 and Mathlib v4.36.0

Expect `Build completed successfully (6386 jobs)`. To audit the axioms:

    cd formal
    lake env lean E8Core/Audit.lean

This prints 110 lines, one per theorem. Every dependency set must be a subset of
{propext, Classical.choice, Quot.sound}; in the shipped state 98 theorems use all three,
4 use {propext, Quot.sound}, 7 use {propext} and 1 uses no axioms at all. No theorem
depends on anything outside the whitelist.

SCOPE: this is the Paper-2 subset of a larger formalisation. Only the five modules cited
in Appendix A are included. The theorems are machine-checked formalisations of known
lattice/group-theoretic facts and elementary single-step algebraic lemmas -- they are not
new mathematical results, and they are not a formal refinement proof of the Rust binaries.

## 6. What is NOT reproduced here

The Monte Carlo engines are pure gauge. There are no dynamical fermions, no continuum
extrapolation in the lattice spacing, and no reflection-positivity proof for the
aperiodic regulator; see the Discussion section of the paper.