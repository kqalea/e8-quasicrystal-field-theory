# Licensing

This repository is **dual-licensed**. The license depends on which part you use.

## Summary

| Path | What it is | License |
|---|---|---|
| `src/` | the nine Rust engines | **MIT** |
| `formal/` | Lean 4 formalisation | **MIT** |
| `paper/paper_2.tex`, `paper/paper_2.pdf` | the manuscript | **CC BY 4.0** |
| `paper/figs/` | figures (pgfplots sources) | **CC BY 4.0** |
| `logs/` | run logs and `verification.txt` | **CC BY 4.0** |
| `README.md`, `REPRODUCE.md`, `docs/` | documentation | **CC BY 4.0** |

- Full MIT text: [`LICENSE`](LICENSE)
- Full CC BY 4.0 legal code: [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt)

## Why this split

Software under MIT is the norm in this field and keeps the reproducibility artifact practical.
The manuscript and the logs are the scientific claim itself, so they carry the attribution
requirement of CC BY 4.0.

Tools such as `tools/compare_log_numbers.py` are covered by MIT because they are software
infrastructure rather than results.

In short: the code should be usable and forkable without friction, while the written argument
and the numbers it rests on should carry attribution.

## Scope note

The MIT license covers the **source code**: the nine Rust simulation engines in `src/`, the
probes and verification scripts in `tools/`, and the Lean 4 formalisation in `formal/`.

The **manuscript** (`paper/paper_2.tex`, `paper/paper_2.pdf`) and the **figures**
(`paper/figs/`) are licensed under Creative Commons Attribution 4.0 International; see
`LICENSE-CC-BY-4.0.txt`. Paper 2 has been submitted for publication, and the published version
may carry different terms.
