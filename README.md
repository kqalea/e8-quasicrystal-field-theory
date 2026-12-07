# e8-quasicrystal-field-theory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24734895.svg)](https://doi.org/10.5281/zenodo.24734895)
[![CI](https://github.com/kqalea/e8-quasicrystal-field-theory/actions/workflows/ci.yml/badge.svg)](https://github.com/kqalea/e8-quasicrystal-field-theory/actions/workflows/ci.yml)

Nine dependency-free Rust engines that build an exact 3D **E8 -> H3 icosahedral
quasicrystal** DEC complex and run lattice field theory on it, together with the complete
unmodified run logs, the number-preservation tooling, and a Lean 4 formalisation of the
supporting lattice and group theory.

This repository is the reproducibility artifact for *Lattice Field Theory on
Three-Dimensional E8 -> H3 Icosahedral Quasicrystals* (manuscript in `paper/paper_2.pdf`).

## Why an icosahedral quasicrystal

Crystallographic restriction says no periodic 3D lattice can have a point group larger
than the cubic `O_h`. `O_h` contains 4-fold axes, so a cubic lattice **must** break
rotational isotropy at spherical-harmonic order `l = 4`. There is no periodic 3D
five-design.

An `E8`-derived quasicrystal is different. Its icosahedral local order is a spherical
five-design, so the `l = 4` channel is **forbidden by the symmetry group**, not merely small.
That is the physical claim this code base tests, and the 1024-direction audit in
`logs/paper2_r3_ylm_spectrum.log` quantifies it: cubic `Z^3` is dominated by
`l = 4` with `A_4 proportional to k^2`, while `E8 -> H3` is dominated by `l = 6` with
`A_6 proportional to k^4` and `l = 4` below the quadrature noise floor.

## What is here

```
src/        nine engines, zero external crates
tools/      two geometry probes, the number comparator, the CJK scanner,
            the Lean gate, and the paper number tracer
logs/       twenty complete run logs plus verification.txt
formal/     Lean 4 subset cited by Appendix A (110 theorems)
paper/      manuscript source, PDF, and the five figure PDFs
```

### The nine engines

| engine | what it does | wall clock |
| --- | --- | --- |
| `1.6` | primal-dual DEC geometry, cohomology, Laplacian spectrum | ~9 s |
| `7.2` | scalar vs Maxwell light cone, relativity tests | ~2 s |
| `9A-m1` | domain-wall chiral fermions, fermion doubling | ~56 s |
| `9A-m2` | four-messenger common light cone, 1024-direction spectrum | ~33 s |
| `9B-m3 v1` | 2D APS eta invariant on a quasicrystal patch | ~5 s |
| `9B-m3 v2` | 2D lattice APS eta invariant cross-check | ~4 s |
| `10A-m1` | non-Abelian SU(2)/SU(3) Yang-Mills, three-gluon scattering | ~7 s |
| `10A-m2` | 3+1D quark confinement, `K_4` isotropy audit, `c~4` null test | ~20 s |
| `10B-m2` | electroweak-Higgs breaking, mass spectrum | ~4 s |

Every engine is a single `.rs` file with `use` statements only from `std`. Compile with

    rustc -O src/<engine>.rs -o <engine>

There is no `Cargo.toml`, because there is nothing to resolve.

## Headline numbers

All of these are reproducible from the shipped logs; see `logs/verification.txt`
for the 21,044 physics numbers and the sha256 of every log.

| quantity | value | log |
| --- | --- | --- |
| `l = 4` suppression, `A_4(Z^3)/A_4(E8)` | `5.85 x 10^6` (a LOWER BOUND: `A_4(E8)` sits at the `1e-11`--`1e-9` quadrature-leakage floor, i.e. consistent with zero) | `paper2_r3_ylm_spectrum` |
| total dispersion-anisotropy suppression, `sigma_tot(Z^3)/sigma_tot(E8)` | `402x`--`5,171x`, geometric mean `1.22 x 10^3 x` (this is the headline in the paper) | `paper2_r3_ylm_spectrum` |
| dominant `l`, `Z^3` vs `E8` | `4` vs `6` at all four `k_0` | `paper2_r3_ylm_spectrum` |
| log-log slope of the anisotropy | `2.004` vs `3.999` | `paper2_r3_ylm_spectrum` |
| `c~4(E8)`, 20-seed mean | `+0.00167 +/- 0.00214` (SEM), `0.78 sigma` | `paper2_r5_20seeds_windows` |
| `c~4(Z^3)`, 20-seed mean | `-0.14314 +/- 0.00442` (SEM), `32.4 sigma` | `paper2_r5_20seeds_windows` |
| per-window consistent `R95`, worst window | `1.46x` (V=525/461), `1.34x` (V=1,065/1,021), `1.11x` (baseline-seed excursion) -> paper quotes `>1.1x`--`1.4x` | `paper2_r7_window_offorigin` |
| ten off-origin centres, ensemble mean | `+0.0045 +/- 0.0042` SEM (`1.08 sigma`; sample SD `0.0133`) | `paper2_r7_window_offorigin` |
| Hodge weights with `n_nonpos` | `0` for all of `star0, star1, star2` | `paper2_r4_geometry_audit` |
| Lean theorems audited | `110 / 110`, all inside the axiom whitelist | `formal/E8Core/Audit.lean` |

## Two honest limits worth knowing before you cite anything

1. **The shipped `10A-m2` single-seed `c_4` is a downward fluctuation.** The seed used
   for the main table gives `c_4 = -0.00919` on `E8` at `V = 525`, while the 20-seed
   mean is `+0.00090`; that seed sits about `1.95 sigma` below the mean. The null
   conclusion is unaffected, but quote the 20-seed mean when a single number is wanted.

2. **Not every window is equally tight.** The per-window consistent `R95` ranges from
   `6.55x` (all sub-bins, large volume) down to `1.34x` (dropping the innermost radial
   bin, large volume). The conservative envelope over both volumes and all three windows
   is `>1.1x`--`1.4x`; the larger figures are baseline-window values, not upper bounds.

## Reproducing

See `REPRODUCE.md`. Short version: `rustc -O` each engine, run it, and pass the
output and the shipped log to `tools/compare_log_numbers.py`. CI compiles all nine
engines, runs all nine, and diffs every one against its shipped log on each push.

The shipped logs are bit-exact on the reference (macOS) machine. They are not bit-identical
on Linux: three mechanisms differ, all of them artefacts rather than physics -- (1) machine
zeros that move in their last digit, (2) ratios whose denominator is itself a machine zero
(the `1.6` table prints it as `0.00000%`), and (3) logarithms of a machine zero, where
`ln(1.975e-13) = -29.253` looks like a physical number. CI therefore combines a
`1e-12` rule on rows whose column header names something that should be zero, a narrow
rule for the `0.00000%` ratios, a `0.5%` **relative** tolerance, and a rounding-interval
test for values printed to only a few decimals (`error 0.06%` vs `error 0.05%`). A floor at `5e-13` covers the residual cases: the archive's largest machine zero is
`2.240e-13` and its smallest genuine amplitude is `A_2(E8) = 8.380e-13`, so the floor sits
between the two modes. A fifth case is not a precision issue at all: one column of one `9A-m1` table spans a degenerate
subspace, so each eigenvector -- and hence its participation ratio -- is basis dependent by
construction; that single column is excluded and labelled as such, while every other entry
on the same row is still compared strictly. Relative, not
absolute: it is scale invariant and cannot absorb a small physics value. Changing `A_2`
from `7.431e-12` to `7.500e-12` still fails. See `REPRODUCE.md` for the full table.

## Citation and license

Code is MIT; the manuscript and figures are CC BY 4.0. See `CITATION.cff` and the two
`LICENSE` files.

**Archived version of record:** Concept DOI [10.5281/zenodo.24734895](https://doi.org/10.5281/zenodo.24734895) (latest archival version v1.0.1: [10.5281/zenodo.24735351](https://doi.org/10.5281/zenodo.24735351)).

## What this repository is not

The Monte Carlo engines are pure gauge: no dynamical fermions, no continuum extrapolation
in the lattice spacing, no reflection-positivity proof for the aperiodic regulator. The
Lean 4 modules formalise known lattice and group theory plus elementary single-step
algebra; they are not new mathematics and they are not a refinement proof of the Rust
binaries. The Discussion section of the paper states all of this in full.