"""
E103 follow-up: motif analysis to explain WHY the antennal lobe shuffle
fails (7/8 seed) while mushroom/central_complex shuffle succeeds (8/8).

For each circuit (mushroom, central_complex, antennal, lateral_horn),
compute structural features that the configuration-model shuffle
destroys but the in-degree distribution preserves:

  - Clustering coefficient (transitivity of connections)
  - Reciprocity (fraction of edges that have a reverse edge)
  - Number of 3-node motifs (triangles, feed-forward, feedback loops)
  - Out-degree distribution (the shuffle preserves in but not out)
  - Modularity (community structure)

Hypothesis: AL has high CLUSTERING / strong MODULARITY (glomerular
organization) that the shuffle destroys, while MB/CX are more
"convergent" zones where edges are interchangeable.

Static analysis. ~5 min runtime.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _find_flyem_dir() -> str:
    rel = Path("data/flyem/exported-traced-adjacencies-v1.2")
    here = Path(__file__).resolve().parent
    for d in [here, *here.parents]:
        cand = d / rel
        if (cand / "traced-neurons.csv").exists():
            return str(cand)
    return str((Path(__file__).resolve().parent.parent / rel))


def _shuffle_degree_preserve(W: sparse.csr_matrix, seed: int) -> sparse.csr_matrix:
    rng = np.random.default_rng(seed)
    coo = W.tocoo()
    n = W.shape[0]
    cols_new = rng.integers(0, n, size=coo.col.shape[0]).astype(coo.col.dtype)
    self_loop = (cols_new == coo.row)
    while self_loop.any():
        cols_new[self_loop] = rng.integers(0, n, size=int(self_loop.sum())).astype(coo.col.dtype)
        self_loop = (cols_new == coo.row)
    return sparse.csr_matrix((coo.data.copy(), (coo.row, cols_new)),
                             shape=W.shape, dtype=W.dtype)


def _clustering_coefficient(W: sparse.csr_matrix, sample_size: int = 500,
                             seed: int = 0) -> float:
    """Average clustering coefficient. For sparse graphs we sample nodes."""
    # symmetrize for clustering (undirected version)
    A = (W != 0).astype(np.int8)
    A = (A + A.T) > 0  # treat as undirected presence
    A = A.astype(np.int8)
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    sample = rng.choice(n, size=min(sample_size, n), replace=False)
    c_vals = []
    for v in sample:
        nb = A[v].toarray().ravel().astype(bool)
        nb[v] = False
        deg = int(nb.sum())
        if deg < 2:
            c_vals.append(0.0); continue
        # count edges among neighbors
        nb_idx = np.where(nb)[0]
        sub = A[nb_idx][:, nb_idx]
        n_edges = sub.nnz
        c = n_edges / (deg * (deg - 1))
        c_vals.append(c)
    return float(np.mean(c_vals))


def _reciprocity(W: sparse.csr_matrix) -> float:
    """Fraction of directed edges that have a reverse edge."""
    A = (W != 0).astype(np.int8)
    AT = A.T
    common = A.multiply(AT)
    if A.nnz == 0: return 0.0
    return float(common.nnz / A.nnz)


def _triangle_count(W: sparse.csr_matrix, sample_size: int = 500,
                     seed: int = 0) -> dict:
    """Count various 3-node motifs by sampling triangles."""
    A = (W != 0).astype(np.int8)
    AT = A.T
    n = A.shape[0]
    rng = np.random.default_rng(seed + 7)
    sample_nodes = rng.choice(n, size=min(sample_size, n), replace=False)
    n_tri = 0
    n_ff = 0   # feed-forward: a->b, a->c, b->c
    n_fb = 0   # feedback: a->b, b->c, c->a
    for v in sample_nodes:
        out_v = A[v].toarray().ravel().astype(bool)
        in_v = AT[v].toarray().ravel().astype(bool)
        # triangle (undirected): v-u-w with v-w also edge
        nb = (out_v | in_v); nb[v] = False
        idx = np.where(nb)[0]
        if len(idx) < 2: continue
        # sample pairs
        for i in range(min(20, len(idx))):
            for j in range(i + 1, min(20, len(idx))):
                u, w = idx[i], idx[j]
                e_uw = bool(A[u, w] or A[w, u])
                if e_uw:
                    n_tri += 1
                # feed-forward
                if A[v, u] and A[v, w] and A[u, w]:
                    n_ff += 1
                if A[v, w] and A[w, u] and A[u, v]:
                    n_fb += 1
    return {"triangles_sampled": int(n_tri),
            "feed_forward_sampled": int(n_ff),
            "feedback_sampled": int(n_fb)}


def _degree_stats(W: sparse.csr_matrix) -> dict:
    in_deg = np.asarray(np.diff(W.indptr), dtype=np.float64)
    out_deg = np.asarray(np.diff(W.tocsc().indptr), dtype=np.float64)
    return {
        "in_deg_mean": float(in_deg.mean()),
        "in_deg_std": float(in_deg.std(ddof=1)) if len(in_deg) > 1 else 0.0,
        "in_deg_max": float(in_deg.max()),
        "out_deg_mean": float(out_deg.mean()),
        "out_deg_std": float(out_deg.std(ddof=1)) if len(out_deg) > 1 else 0.0,
        "out_deg_max": float(out_deg.max()),
    }


def main():
    os.environ.setdefault("FLYEM_DATA_DIR", _find_flyem_dir())
    from backend.flyem_connectome import load_flyem_projections
    print(f"Loading FlyEM ...")
    fdata = load_flyem_projections(os.environ["FLYEM_DATA_DIR"],
                                    target_sizes=None, verbose=False)
    OUTDIR = Path(__file__).parent / "results" / "e103_flyem_mb_abstract"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for circ in ("mushroom", "central_complex", "antennal", "lateral_horn"):
        if circ not in fdata["intra_projections"]:
            continue
        W = fdata["intra_projections"][circ]
        if W.nnz < 100 or W.shape[0] < 50:
            continue
        print(f"\n--- {circ} (H={W.shape[0]}, nnz={W.nnz}) ---")
        W_shuf = _shuffle_degree_preserve(W, seed=99)
        for variant, Wv in (("FLYEM", W), ("SHUFFLED", W_shuf)):
            print(f"  {variant}: computing clustering ...", flush=True)
            cc = _clustering_coefficient(Wv, sample_size=500, seed=42)
            rec = _reciprocity(Wv)
            print(f"  {variant}: computing triangles ...", flush=True)
            tri = _triangle_count(Wv, sample_size=400, seed=42)
            deg = _degree_stats(Wv)
            results.setdefault(circ, {})[variant] = {
                "clustering_coefficient": cc,
                "reciprocity": rec,
                **tri,
                **deg,
            }
            print(f"  {variant}: clustering={cc:.4f}  reciprocity={rec:.4f}  "
                  f"triangles_sampled={tri['triangles_sampled']}  "
                  f"ff={tri['feed_forward_sampled']}  "
                  f"fb={tri['feedback_sampled']}")
        # Print ratios
        rf = results[circ]["FLYEM"]; rs = results[circ]["SHUFFLED"]
        print(f"  Ratios (FLYEM/SHUFFLED):")
        for k in ("clustering_coefficient", "reciprocity",
                  "triangles_sampled", "feed_forward_sampled", "feedback_sampled",
                  "out_deg_std", "out_deg_max"):
            if rs[k] > 0:
                print(f"    {k:>26s}: {rf[k]/rs[k]:>6.2f}x   FLYEM={rf[k]:.3f}  SHUF={rs[k]:.3f}")
            else:
                print(f"    {k:>26s}: FLYEM={rf[k]:.3f}  SHUF=0")

    out_json = OUTDIR / "motifs_stats.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
