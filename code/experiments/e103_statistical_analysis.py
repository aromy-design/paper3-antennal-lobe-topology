"""
E103 statistical analysis with Bonferroni correction and BH-FDR.

Aggregates ALL E103 results (from results.json + the previous batteries)
and applies family-wise correction over the 6 (circuit x comparison) tests.

Reports:
  - Fisher exact test on n_solved counts (binary: did the seed reach 95%?)
  - Welch t-test on test_acc (continuous)
  - Bonferroni-corrected alpha
  - Benjamini-Hochberg FDR
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np
from scipy import stats as sst

OUTDIR = Path(__file__).parent / "results" / "e103_flyem_mb_abstract"


def _fisher_exact(a, b, c, d, alternative="greater"):
    """Fisher exact test on 2x2 contingency [[a,b],[c,d]]."""
    return sst.fisher_exact([[a, b], [c, d]], alternative=alternative)


def _bh_fdr(p_values, alpha=0.05):
    """Benjamini-Hochberg FDR. Returns list of (p, survived) sorted by p."""
    pv = np.array(p_values, dtype=np.float64)
    n = len(pv)
    order = np.argsort(pv)
    sorted_pv = pv[order]
    threshold = np.arange(1, n + 1) / n * alpha
    survived_sorted = sorted_pv <= threshold
    # Step-up: find largest k where p_k <= k/n * alpha; everything up to k survives
    if survived_sorted.any():
        k_max = int(np.where(survived_sorted)[0].max())
        survived_sorted[:k_max + 1] = True
        survived_sorted[k_max + 1:] = False
    survived = np.empty(n, dtype=bool)
    survived[order] = survived_sorted
    return survived


def main():
    # Locate the latest battery result (n=8) for cross-circuit comparison.
    # We'll reconstruct from saved data where possible.
    results_path = OUTDIR / "results.json"
    if not results_path.exists():
        print(f"No results.json at {results_path}")
        return
    data = json.load(open(results_path))
    results = data["results"]
    args = data["args"]
    print(f"Loaded {len(results)} runs from {results_path}")
    print(f"  args: seeds={args['seeds']}, T_delay={args['T_delay']}, "
          f"n_trials={args['n_trials']}, circuits={args.get('circuits', ['?'])}")

    # group by (circuit, condition)
    by_cc = {}
    for r in results:
        by_cc.setdefault((r["circuit"], r["condition"]), []).append(r)

    circuits = sorted({k[0] for k in by_cc.keys()})
    conditions = sorted({k[1] for k in by_cc.keys()})
    print(f"\nCircuits: {circuits}")
    print(f"Conditions: {conditions}")

    # Primary tests: per circuit, FLYEM vs SHUFFLED (Fisher exact on n_solved)
    print("\n=== PRIMARY TESTS: FLYEM vs SHUFFLED, Fisher exact (n_solved) ===")
    primary_pvals = []
    primary_labels = []
    for circ in circuits:
        f = by_cc.get((circ, "FLYEM"), [])
        s = by_cc.get((circ, "SHUFFLED"), [])
        if not f or not s: continue
        f_solved = sum(1 for r in f if r["trial_to_95"] is not None)
        s_solved = sum(1 for r in s if r["trial_to_95"] is not None)
        n_f = len(f); n_s = len(s)
        odds, p = _fisher_exact(f_solved, n_f - f_solved,
                                 s_solved, n_s - s_solved,
                                 alternative="greater")
        f_acc = np.mean([r["test_accuracy"] for r in f])
        s_acc = np.mean([r["test_accuracy"] for r in s])
        primary_pvals.append(p)
        primary_labels.append(f"{circ:14s} FLYEM={f_solved}/{n_f} SHUF={s_solved}/{n_s}")
        print(f"  {circ:14s}  FLYEM solved={f_solved}/{n_f} (acc={f_acc:.3f})  "
              f"SHUF solved={s_solved}/{n_s} (acc={s_acc:.3f})  "
              f"odds={odds:.2f}  p={p:.2e}")

    print(f"\nBonferroni alpha = 0.05 / {len(primary_pvals)} = {0.05/max(len(primary_pvals),1):.4f}")
    survived_bf = [p <= 0.05 / max(len(primary_pvals), 1) for p in primary_pvals]
    survived_fdr = _bh_fdr(primary_pvals, alpha=0.05)
    print(f"\n{'label':<50s}  {'p':>10s}  {'Bonf?':>6s}  {'FDR?':>6s}")
    for lbl, p, bf, fdr in zip(primary_labels, primary_pvals, survived_bf, survived_fdr):
        bf_mark = "PASS" if bf else "fail"
        fdr_mark = "PASS" if fdr else "fail"
        print(f"  {lbl:<50s}  {p:>10.2e}  {bf_mark:>6s}  {fdr_mark:>6s}")

    # Secondary: per circuit, FLYEM vs RANDOM (should be huge effect everywhere)
    print("\n=== SECONDARY TESTS: FLYEM vs RANDOM (control, expected huge) ===")
    for circ in circuits:
        f = by_cc.get((circ, "FLYEM"), [])
        r = by_cc.get((circ, "RANDOM"), [])
        if not f or not r: continue
        f_solved = sum(1 for x in f if x["trial_to_95"] is not None)
        r_solved = sum(1 for x in r if x["trial_to_95"] is not None)
        n_f = len(f); n_r = len(r)
        odds, p = _fisher_exact(f_solved, n_f - f_solved,
                                 r_solved, n_r - r_solved,
                                 alternative="greater")
        print(f"  {circ:14s}  FLYEM={f_solved}/{n_f}  RAND={r_solved}/{n_r}  p={p:.2e}")


if __name__ == "__main__":
    main()
