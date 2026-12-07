# Reproducing the results

Everything here is plain `rustc`, plain `python3`, and plain `lake`. There are **no external
crates**, no build system beyond the compiler, and no downloaded data. The nine engines
read nothing from disk: the E8 -> H3 point set is generated on the fly from the D6 subset E8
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

**The shipped logs are bit-exact on the reference machine (macOS).** Re-running an engine
there reproduces its log digit for digit. They are **not** bit-identical on Linux, and three
distinct mechanisms show up in CI:

| # | mechanism | example | rule |
| --- | --- | --- | --- |
| 1 | machine-precision residuals | `2.44e-15` vs `2.90e-15`; `6.64e-14` vs `6.51e-14` | both below `1e-12` **and** the column header names a quantity that should be zero |
| 2 | ratio with a machine-zero denominator | `1.6` prints that denominator as `0.00000%`; a `3e-17` ULP difference becomes `0.047%` in the `6.8e9` ratio | row contains `0.00000%`, token is a multiplier, both values `> 1e6`, agreement to `1%` |
| 3 | logarithm / square root **of** a machine zero | `9A-m1` leakage at `N_s = 24` is `1.975e-13`, but `ln(leakage) = -29.253` | relative tolerance `0.5%` |
| 4 | a value printed to few decimals, flipped at a rounding boundary | `9A-m1` prints `error 0.06%` from `-1.6085`; Linux gets `-1.6087` and prints `error 0.05%` | rounding intervals must overlap **and** the values must agree to 20% |
| 5 | **not reproducible in principle** -- a column over a degenerate subspace | `9A-m1`'s `(3a)` table lists three states with identical `|E|`; any 3D orthogonal rotation of that subspace is an equally valid basis, so each vector's participation ratio is arbitrary | `--fp-skip-col '^PR$'` drops that one column; `|E|`, `<k^2>`, `ratio` and `<r>/R` on the same row stay strict |

On top of the five rules there is a floor: a pair also counts as equal when **both** values
are below `5e-13`. That number is measured, not guessed. The archive's magnitudes are cleanly
bimodal -- the largest machine zero is `2.240e-13` (the `gamma<->Z` crosstalk in `10B-m2`)
and the smallest genuine amplitude is `A_2(E8) = 8.380e-13` (`r6_massive_higgs_ylm`, at
`k_0 = 0.25`) -- so the floor sits 2.2x above the noise and 1.7x below the physics. It is
there because a keyword whitelist alone kept missing rows: the column name lives in the
header, and some tables have no header at all.

### The Monte Carlo engine is not cross-platform reproducible at all

`10A-m2` is the only engine with a Monte Carlo. It evaluates `sin`, `cos`, `exp` and `ln`
75 times per sweep, and glibc's and Apple's libm disagree in the last ULP. In Metropolis
that is fatal: one flipped accept/reject decision sends the chain down an unrelated
trajectory, and the two runs never resynchronise. On this archive the difference is not
subtle -- `|<P>|` at `beta = 2.05` comes out `0.0003` on macOS and `0.0018` on Linux, and
even the token count differs (1107 vs 1112) because one convergence branch is taken instead
of another.

This is a property of stochastic sampling, not a defect. At the same `beta` the two runs are
independent samples of the same ensemble, so the physics agrees even though no individual
number does. The manuscript's `K_4` results rest on 20-seed ensembles with jackknife
uncertainties precisely for this reason, and the shipped log records the one sample that was
quoted.

CI therefore **runs** `10A-m2` -- the job fails if it crashes or changes shape -- but does
not compare its values. The other eight engines are deterministic and are compared as
described above.

Mechanism 5 is the one worth looking at closely: it is not a precision issue at all. The
three states are exactly degenerate, so their individual eigenvectors are undefined; only
subspace-level quantities are. The paper does not use the participation ratio anywhere, and
nothing else on that row is affected.

Mechanism 3 is why CI also passes `--fp-rel 0.005`. That is a **relative** tolerance, and the
distinction matters: an absolute tolerance changes meaning with magnitude and can swallow a
small physics value, whereas a relative one is scale invariant and only ever admits "the same
number to about five significant digits".

What is still strict, and mutation-checked on the shipped logs:

| mutation | verdict |
| --- | --- |
| `2.44e-15 -> 2.90e-15`, `9.90e-17 -> 9.47e-17` | passes (mechanism 1) |
| `6.84e9x` ratio moves by 0.05% | passes (mechanism 2) |
| `-29.253 -> -29.255` | passes (mechanism 3) |
| `7.431e-12 -> 7.500e-12` (`A_2`, 0.9%) | **fails** |
| `8.380e-13 -> 8.60e-13` (`A_2`, 2.6%) | **fails** |
| `5171x -> 5200x` | **fails** |
| `0.06 -> 0.05` (rounding boundary) | passes (mechanism 4) |
| `PR` column rewritten to another valid basis | passes (mechanism 5) |
| `|E|` or `<r>/R` on that same row moves | **fails** |
| `0.1 -> 0.2` | **fails** |

So the CI is a cross-platform smoke test at the 0.5% level plus exact checks on everything
below the noise floor. The bit-exact claim belongs to `logs/verification.txt` on the
reference machine, not to arbitrary hardware.


## 5. Auxiliary Lean 4 verification

The `formal/` directory contains the auxiliary Lean 4 formalisation of the textbook
lattice, group and single-step algebraic identities used in Appendix A (110 theorems):

    cd formal && lake build

Lean 4 v4.36.0 with Mathlib is required. The build must report zero `sorry` and zero
`native_decide`; this is an auxiliary formalisation of the identities, not a formal
verification of the compiled Rust binaries.

## 6. What is NOT reproduced here

The Monte Carlo engines are pure gauge. There are no dynamical fermions, no continuum
extrapolation in the lattice spacing, and no reflection-positivity proof for the
aperiodic regulator; see the Discussion section of the paper.