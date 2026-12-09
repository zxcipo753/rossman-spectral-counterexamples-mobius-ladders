# Spectral counterexamples to Rossman's conjectures for bipartite Möbius ladders and exact bounds for K₅,₅ ∖ C₁₀

**Qian Peng and Peiwei Wu** · December 10, 2026. Correspondence may be addressed to Qian Peng at qianpeng@student.unimelb.edu.au.

A regular binary host of order 31 violates Rossman's spectral partial-sum conjecture by 140. On a simple symplectic graph of order 255, the signed spectral sum is strictly negative at exponent 5/4. Positive perturbations give counterexamples at every interior interpolation parameter. On the same binary family the fifth-moment surplus is strictly positive. The paper proves an unconditional bound for the split five-rung ladder, establishes both closing-edge comparisons on six classes of hosts, and determines the sharp eight-edge threshold for biregular edge deletion. Sidorenko's inequality for K₅,₅ ∖ C₁₀ remains open.

[Read the preprint](rossman_spectral_counterexamples_mobius_ladders.pdf) · [LaTeX source](rossman_spectral_counterexamples_mobius_ladders.tex) · [Citation metadata](CITATION.cff)

## Reproduce the certificates

Run from the repository root with Python 3.8 or later. The program uses the Python standard library. For the numerical cross-check it uses a system LAPACK library when available, with a portable dense Krylov eigensolver as a fallback. All sign certificates and coefficient checks use integer or rational arithmetic.

```sh
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 python3 -W error scripts/verify_all.py
snapshot=$(mktemp)
cp verification_summary.json "$snapshot"
PYTHONHASHSEED=913 OMP_NUM_THREADS=1 python3 -W error scripts/verify_all.py
cmp "$snapshot" verification_summary.json
rm "$snapshot"
```

The output records the exact witnesses and certificate counts. In the pair-peeling check, 573 systems are enumerated exhaustively and 3,600 larger samples use fixed seeds. [Verification program](scripts/verify_all.py) · [Verification summary](verification_summary.json)

## Build the paper

```sh
SOURCE_DATE_EPOCH=1796860800 tectonic rossman_spectral_counterexamples_mobius_ladders.tex
```

The figures are drawn in TikZ and compile with the manuscript. The paper and accompanying files are licensed under [Creative Commons Attribution 4.0 International](LICENSE).
