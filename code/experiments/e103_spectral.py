"""
E103 follow-up: spectral analysis of intra-circuit W_rec matrices.

For each circuit (mushroom, central_complex, antennal, lateral_horn),
compute the top eigenvalues of the (normalized) recurrent matrix in
three variants: FLYEM, ER-RANDOM-matched, FLYEM-SHUFFLED-degree-preserving.

Reservoir-computing theory predicts: working memory in a recurrent network
requires the spectral radius (largest eigenvalue magnitude) to be near 1
("edge of chaos"). If FlyEM circuits have spectral radius systematically
higher than ER-matched random, while shuffled (degree-preserved) preserves
this property, that supports the "in-degree heavy-tail enables WM"
hypothesis from E103+indegree analysis.

This is a static analysis (no simulation). Runs in ~1-2 min total.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import eigs as sparse_eigs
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


def _normalize_w(W: sparse.csr_matrix) -> sparse.csr_matrix:
    """Normalize weights as the E103 experiment does (1/sqrt(fan_in_avg))."""
    if W.nnz == 0:
        return W
    fan_in_avg = max(W.nnz / W.shape[0], 1.0)
    scale = (1.0 / np.sqrt(fan_in_avg)) / max(np.abs(W.data).mean(), 1e-6)
    Wn = W.copy().astype(np.float64)
    Wn.data = Wn.data * scale
    return Wn


def _build_random_er(H: int, target_nnz: int, seed: int) -> sparse.csr_matrix:
    rng = np.random.default_rng(seed + 31337)
    nnz = int(target_nnz)
    rows = rng.integers(0, H, size=nnz)
    cols = rng.integers(0, H, size=nnz)
    mask = rows != cols
    rows, cols = rows[mask], cols[mask]
    vals = rng.normal(0, 1.0 / np.sqrt(max(target_nnz / H, 1.0)),
                      size=rows.shape[0]).astype(np.float32)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(H, H), dtype=np.float32)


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


def _top_eigenvalues(W: sparse.csr_matrix, k: int = 20) -> np.ndarray:
    """Top-k eigenvalues by magnitude. Uses ARPACK."""
    n = W.shape[0]
    if n <= k + 2:
        # fall back to dense
        ev = np.linalg.eigvals(W.toarray().astype(np.complex128))
        idx = np.argsort(-np.abs(ev))[:k]
        return ev[idx]
    try:
        ev = sparse_eigs(W.astype(np.float64), k=k, which="LM",
                         return_eigenvectors=False, maxiter=2000, tol=1e-3)
        idx = np.argsort(-np.abs(ev))
        return ev[idx]
    except Exception as e:
        print(f"  [WARN] eigs failed ({e}); using dense fallback")
        ev = np.linalg.eigvals(W.toarray().astype(np.complex128))
        idx = np.argsort(-np.abs(ev))[:k]
        return ev[idx]


def _spectrum_stats(ev: np.ndarray) -> dict:
    mag = np.abs(ev)
    return {
        "spectral_radius": float(mag[0]) if len(mag) else 0.0,
        "top5_mean_mag": float(np.mean(mag[:5])) if len(mag) >= 5 else float("nan"),
        "top20_mean_mag": float(np.mean(mag[:min(20, len(mag))])),
        "n_eigenvalues_above_1": int((mag > 1.0).sum()),
        "top_eigenvalue_real": float(ev[0].real) if len(ev) else 0.0,
        "top_eigenvalue_imag": float(ev[0].imag) if len(ev) else 0.0,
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
    K = 20
    for circ in ("mushroom", "central_complex", "antennal", "lateral_horn"):
        if circ not in fdata["intra_projections"]:
            continue
        W = fdata["intra_projections"][circ]
        if W.nnz < 100 or W.shape[0] < 50:
            print(f"--- {circ}: skipping (too small)")
            continue
        H = W.shape[0]
        nnz = W.nnz
        print(f"\n--- {circ} (H={H}, nnz={nnz}) ---")
        # Normalize the three variants identically (same scaling as E103)
        W_flyem = _normalize_w(W)
        W_random = _normalize_w(_build_random_er(H, nnz, seed=42))
        W_shuffled = _normalize_w(_shuffle_degree_preserve(W, seed=99))

        print("  computing eigenvalues ...")
        ev_flyem = _top_eigenvalues(W_flyem, k=K)
        ev_random = _top_eigenvalues(W_random, k=K)
        ev_shuffled = _top_eigenvalues(W_shuffled, k=K)

        s_flyem = _spectrum_stats(ev_flyem)
        s_random = _spectrum_stats(ev_random)
        s_shuffled = _spectrum_stats(ev_shuffled)

        results[circ] = {
            "H": H, "nnz": nnz,
            "FLYEM": s_flyem,
            "RANDOM": s_random,
            "SHUFFLED": s_shuffled,
        }

        print(f"  {'metric':>24s}  {'FLYEM':>10s}  {'RANDOM':>10s}  {'SHUFFLED':>10s}")
        for k in ("spectral_radius", "top5_mean_mag", "top20_mean_mag",
                  "n_eigenvalues_above_1"):
            vf = s_flyem[k]; vr = s_random[k]; vs = s_shuffled[k]
            if isinstance(vf, float):
                print(f"  {k:>24s}  {vf:>10.4f}  {vr:>10.4f}  {vs:>10.4f}")
            else:
                print(f"  {k:>24s}  {vf:>10d}  {vr:>10d}  {vs:>10d}")

    out_json = OUTDIR / "spectral_stats.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
