"""
E103 follow-up analysis: in-degree distribution of FlyEM intra-circuit
matrices vs Erdos-Renyi random.

Static analysis (no simulation). For each circuit (mushroom, central_complex,
antennal, lateral_horn) compute:
  - in-degree distribution (synapses received per target neuron)
  - moments: mean, std, skewness, kurtosis
  - Gini coefficient (inequality of fan-in)
  - tail behavior: fraction of synapses received by top 10% of targets
  - Kolmogorov-Smirnov distance vs matched Poisson distribution

Output: experiments/results/e103_flyem_mb_abstract/indegree_stats.json
        and a printable summary.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np
from scipy import stats as sst

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTDIR = Path(__file__).parent / "results" / "e103_flyem_mb_abstract"


def _find_flyem_dir() -> str:
    rel = Path("data/flyem/exported-traced-adjacencies-v1.2")
    here = Path(__file__).resolve().parent
    for d in [here, *here.parents]:
        cand = d / rel
        if (cand / "traced-neurons.csv").exists():
            return str(cand)
    return str((Path(__file__).resolve().parent.parent / rel))


def _gini(x: np.ndarray) -> float:
    """Gini coefficient. 0 = perfectly uniform, 1 = all mass on one element."""
    if x.size == 0: return 0.0
    x = np.sort(x.astype(np.float64))
    n = x.size
    cumsum = np.cumsum(x)
    if cumsum[-1] == 0: return 0.0
    return (2 * np.sum((np.arange(1, n + 1)) * x) / (n * cumsum[-1])) - (n + 1) / n


def _analyze_distribution(name: str, W) -> dict:
    in_deg = np.asarray(np.diff(W.indptr), dtype=np.float64)
    n = in_deg.size
    nnz = W.nnz
    mean = float(in_deg.mean())
    std = float(in_deg.std(ddof=1)) if n > 1 else 0.0
    skew = float(sst.skew(in_deg)) if n > 1 else 0.0
    kurt = float(sst.kurtosis(in_deg)) if n > 1 else 0.0
    gini = _gini(in_deg)
    # Top fractions
    sorted_desc = np.sort(in_deg)[::-1]
    top10_frac = float(sorted_desc[:max(1, n // 10)].sum() / max(in_deg.sum(), 1))
    top1_frac = float(sorted_desc[:max(1, n // 100)].sum() / max(in_deg.sum(), 1))
    # KS vs Poisson(mean)
    poisson_cdf = lambda k: sst.poisson.cdf(k, mu=mean)
    ks_stat, ks_p = sst.kstest(in_deg, poisson_cdf)
    # Fraction of zero-in-degree targets (silent)
    n_silent = int((in_deg == 0).sum())
    return {
        "name": name,
        "n_neurons": int(n),
        "nnz": int(nnz),
        "mean_in_degree": mean,
        "std_in_degree": std,
        "skewness": skew,
        "excess_kurtosis": kurt,
        "gini_coefficient": float(gini),
        "top10_frac_of_synapses": top10_frac,
        "top1_frac_of_synapses": top1_frac,
        "n_silent_targets": n_silent,
        "frac_silent_targets": float(n_silent / max(n, 1)),
        "ks_vs_poisson_stat": float(ks_stat),
        "ks_vs_poisson_p": float(ks_p),
        "in_degree_percentiles": {
            "p25": float(np.percentile(in_deg, 25)),
            "p50": float(np.percentile(in_deg, 50)),
            "p75": float(np.percentile(in_deg, 75)),
            "p90": float(np.percentile(in_deg, 90)),
            "p99": float(np.percentile(in_deg, 99)),
            "max": float(in_deg.max()),
        },
    }


def main():
    os.environ.setdefault("FLYEM_DATA_DIR", _find_flyem_dir())
    from backend.flyem_connectome import load_flyem_projections
    print(f"Loading FlyEM connectome from {os.environ['FLYEM_DATA_DIR']} ...")
    fdata = load_flyem_projections(os.environ["FLYEM_DATA_DIR"],
                                    target_sizes=None, verbose=False)

    OUTDIR.mkdir(parents=True, exist_ok=True)

    results = {}
    print("\n=== In-degree distribution: FlyEM vs Erdos-Renyi-matched ===\n")
    for circ_name in ("mushroom", "central_complex", "antennal", "lateral_horn",
                       "vision", "motor", "subesophageal"):
        if circ_name not in fdata["intra_projections"]:
            continue
        W = fdata["intra_projections"][circ_name]
        n = W.shape[0]
        nnz = W.nnz
        if nnz == 0 or n < 2:
            continue
        # Build matched random Erdos-Renyi for comparison
        rng = np.random.default_rng(42)
        rows = rng.integers(0, n, size=nnz)
        cols = rng.integers(0, n, size=nnz)
        mask = rows != cols
        rows, cols = rows[mask], cols[mask]
        from scipy.sparse import csr_matrix
        W_er = csr_matrix((np.ones_like(rows, dtype=np.float32),
                           (rows, cols)), shape=(n, n))

        stats_flyem = _analyze_distribution(f"{circ_name}_FLYEM", W)
        stats_er = _analyze_distribution(f"{circ_name}_RANDOM", W_er)
        results[circ_name] = {"flyem": stats_flyem, "random": stats_er}

        print(f"--- {circ_name} (H={n}, nnz={nnz}) ---")
        print(f"  {'metric':>22s}  {'FLYEM':>14s}  {'RANDOM_ER':>14s}  ratio")
        for k in ("mean_in_degree", "std_in_degree", "skewness",
                  "excess_kurtosis", "gini_coefficient",
                  "top10_frac_of_synapses", "top1_frac_of_synapses",
                  "frac_silent_targets"):
            fv = stats_flyem[k]; rv = stats_er[k]
            r = fv / rv if abs(rv) > 1e-9 else float("inf")
            print(f"  {k:>22s}  {fv:>14.4f}  {rv:>14.4f}  {r:>5.2f}x")
        print(f"  {'percentiles FLYEM':>22s}  p50={stats_flyem['in_degree_percentiles']['p50']:.0f}  "
              f"p90={stats_flyem['in_degree_percentiles']['p90']:.0f}  "
              f"p99={stats_flyem['in_degree_percentiles']['p99']:.0f}  "
              f"max={stats_flyem['in_degree_percentiles']['max']:.0f}")
        print(f"  {'percentiles RANDOM':>22s}  p50={stats_er['in_degree_percentiles']['p50']:.0f}  "
              f"p90={stats_er['in_degree_percentiles']['p90']:.0f}  "
              f"p99={stats_er['in_degree_percentiles']['p99']:.0f}  "
              f"max={stats_er['in_degree_percentiles']['max']:.0f}")
        print()

    out_json = OUTDIR / "indegree_stats.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
