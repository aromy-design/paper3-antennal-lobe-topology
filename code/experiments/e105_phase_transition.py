"""
E105 - Phase transition analysis: progressive shuffle of FlyEM circuits.

Instead of building synthetic networks (E104 approach), here we take the
REAL FlyEM intra-circuit connectivity and shuffle a fraction of edges
(degree-preserving) ranging from 0% (original) to 100% (full shuffle).

For each circuit (AL, MB, CX, LH) and each shuffle fraction, measure
WM learning capacity (t95, test_acc). Identify the critical threshold
beyond which the network can no longer learn.

Hypothesis (novel, not covered by Wang 2024):
  - AL has SHARP phase transition at low shuffle fraction (~20%)
  - LH has gradual transition at moderate fraction (~50%)
  - MB/CX have NO transition (always learn even at 100%)

If confirmed, this is a finding about "fragility phase transitions"
in biological recurrent circuits, potentially universal principle.
Connects to: critical brain hypothesis (Beggs, Plenz).

Shuffle fractions tested: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
Circuits: antennal, mushroom, lateral_horn (skip CX for time; smallest)
Seeds: 4 per (circuit, fraction)
"""
from __future__ import annotations
import os, sys, time, json, argparse
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.e103_flyem_mb_abstract import (
    _init_agent, _run_with_eligibility, _eprop_update, _trial_to_thresh,
)


def _find_flyem_dir() -> str:
    rel = Path("data/flyem/exported-traced-adjacencies-v1.2")
    here = Path(__file__).resolve().parent
    for d in [here, *here.parents]:
        cand = d / rel
        if (cand / "traced-neurons.csv").exists():
            return str(cand)
    return str(Path(__file__).resolve().parent.parent / rel)
DEFAULT_FLYEM = _find_flyem_dir()
if "FLYEM_DATA_DIR" not in os.environ:
    os.environ["FLYEM_DATA_DIR"] = DEFAULT_FLYEM

OUTDIR = Path(__file__).parent / "results" / "e105_phase_transition"
OUTDIR.mkdir(parents=True, exist_ok=True)


def partial_shuffle(W: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    """Shuffle a `fraction` of edges (degree-preserving for in-degree).
    For each row, keep (1-fraction) of the original column entries unchanged
    and replace the remaining `fraction` with random columns.
    """
    if fraction <= 0: return W
    if fraction >= 1.0:
        # Full configuration-model shuffle
        from experiments.e103_flyem_mb_abstract import _shuffle_csr_degree_preserving
        return _shuffle_csr_degree_preserving(W, seed=seed)
    rng = np.random.default_rng(seed)
    coo = W.tocoo()
    rows = coo.row.copy(); cols = coo.col.copy(); vals = coo.data.copy()
    n = W.shape[0]
    # Per-row random selection: which entries to randomize
    # For each unique row, fraction of indices get cols randomized
    new_cols = cols.copy()
    # iterate by row indices
    for r in np.unique(rows):
        idx = np.where(rows == r)[0]
        n_shuffle = max(1, int(round(fraction * len(idx))))
        chosen = rng.choice(idx, size=n_shuffle, replace=False)
        # Replace with random columns (avoid self-loops)
        repl = rng.integers(0, n, size=n_shuffle)
        for j, k in enumerate(chosen):
            while repl[j] == r:
                repl[j] = rng.integers(0, n)
        new_cols[chosen] = repl
    return sparse.csr_matrix((vals, (rows, new_cols)), shape=W.shape, dtype=W.dtype)


def _train(W_rec, seed, n_trials, C=2, A=2, T_obs=5, T_delay=50, lr=5e-4):
    rng = np.random.default_rng(seed + 7)
    H = W_rec.shape[0]
    # Normalize as E103 does
    fan_in_avg = max(W_rec.nnz / W_rec.shape[0], 1.0)
    target_mean = 1.0 / np.sqrt(fan_in_avg)
    current_mean = max(np.abs(W_rec.data).mean(), 1e-6)
    Wn = W_rec.copy()
    Wn.data = (Wn.data * (target_mean / current_mean)).astype(np.float32)

    agent = _init_agent(seed, H, C, A, Wn)
    correct = []
    for t in range(n_trials):
        c = int(rng.integers(0, C))
        ctx = np.zeros(C, dtype=np.float32); ctx[c] = 1.0
        logits, _, ei, er, rows, tail = _run_with_eligibility(agent, ctx, T_obs, T_delay)
        a = int(np.argmax(logits))
        correct.append(int(a == c))
        _eprop_update(agent, ctx, logits, c, ei, er, rows, tail, lr)
    # measure test acc
    rng_test = np.random.default_rng(seed + 999)
    correct_test = 0; n_test = 500
    for _ in range(n_test):
        c = int(rng_test.integers(0, C))
        ctx = np.zeros(C, dtype=np.float32); ctx[c] = 1.0
        logits, _, _, _, _, _ = _run_with_eligibility(agent, ctx, T_obs, T_delay)
        if int(np.argmax(logits)) == c: correct_test += 1
    return {
        "test_accuracy": correct_test / n_test,
        "final_train_acc": float(np.mean(correct[-min(500, len(correct)):])),
        "trial_to_95": _trial_to_thresh(correct, 0.95, 200),
        "trial_to_80": _trial_to_thresh(correct, 0.80, 200),
    }


def _worker(args):
    (circuit, fraction, seed, n_trials, fdata_path) = args
    if "FLYEM_DATA_DIR" not in os.environ:
        os.environ["FLYEM_DATA_DIR"] = fdata_path
    from backend.flyem_connectome import load_flyem_projections
    fdata = load_flyem_projections(fdata_path, target_sizes=None, verbose=False)
    W = fdata["intra_projections"][circuit].astype(np.float32)
    W_shuffled = partial_shuffle(W, fraction, seed=seed + 99)
    t0 = time.time()
    res = _train(W_shuffled, seed, n_trials)
    elapsed = time.time() - t0
    out = {
        "circuit": circuit,
        "fraction": fraction,
        "seed": seed,
        **res,
        "elapsed": elapsed,
    }
    t95 = res["trial_to_95"]; t95s = f"{t95}" if t95 is not None else "NEVER"
    print(f"circ={circuit:<14s} frac={fraction:.2f} seed={seed} "
          f"test={res['test_accuracy']:.3f} t95={t95s:>5s} {elapsed:.0f}s",
          flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--n_trials", type=int, default=2000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--circuits", nargs="+",
                   default=["antennal", "mushroom", "lateral_horn"])
    p.add_argument("--fractions", nargs="+", type=float,
                   default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.seeds = 1
        args.n_trials = 1000
        args.fractions = [0.0, 0.3, 1.0]
        args.circuits = ["antennal"]
        args.workers = 1

    tasks = []
    for circ in args.circuits:
        for frac in args.fractions:
            for s in range(args.seeds):
                tasks.append((circ, frac, s, args.n_trials, DEFAULT_FLYEM))

    print(f"E105 phase-transition  ({'SMOKE' if args.smoke else 'FULL'})")
    print(f"  circuits={args.circuits}  fractions={args.fractions}  seeds={args.seeds}")
    print(f"  n_trials={args.n_trials}  workers={args.workers}  total_tasks={len(tasks)}")

    t0 = time.time()
    results = []
    if args.workers <= 1:
        for t in tasks:
            results.append(_worker(t))
    else:
        with mp.Pool(args.workers) as pool:
            for r in pool.imap_unordered(_worker, tasks):
                results.append(r)
    total = time.time() - t0
    print(f"\n[main] Total: {total:.0f}s\n")

    out_json = OUTDIR / ("smoke.json" if args.smoke else "results.json")
    with open(out_json, "w") as f:
        json.dump({"args": vars(args), "results": results, "elapsed": total},
                  f, indent=2, default=str)
    print(f"Saved -> {out_json}\n")

    # Summary
    print("=== PHASE TRANSITION SUMMARY (n_solved at 95% accuracy) ===")
    print(f"{'circuit':<14s}  {'fraction':>8s}  {'n_solved':<10s}  {'t95_mean':>10s}  {'test_acc':>10s}")
    by_cf = {}
    for r in results:
        by_cf.setdefault((r["circuit"], r["fraction"]), []).append(r)
    for circ in args.circuits:
        for frac in args.fractions:
            rs = by_cf.get((circ, frac), [])
            if not rs: continue
            n_solved = sum(1 for r in rs if r["trial_to_95"] is not None)
            t95_solved = [r["trial_to_95"] for r in rs if r["trial_to_95"] is not None]
            t95_mean = np.mean(t95_solved) if t95_solved else float("nan")
            test_acc = np.mean([r["test_accuracy"] for r in rs])
            t95_str = f"{t95_mean:.0f}" if not np.isnan(t95_mean) else "NEVER"
            print(f"{circ:<14s}  {frac:>8.2f}  {n_solved}/{len(rs):<8d}  {t95_str:>10s}  {test_acc:>10.3f}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
