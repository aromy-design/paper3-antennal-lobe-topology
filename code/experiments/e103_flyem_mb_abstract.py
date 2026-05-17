"""
E103 -- Abstract trace conditioning with FlyEM Mushroom Body recurrent matrix.

E100-E102 demonstrated that the EMBODIED task is too noisy: the same e-prop
learning rule that solves abstract trace conditioning at 92-100% (Paper 2 E93)
gives only 0.55-0.58 AUC in the embodied InsectBrainV2+FlyEM setting.

E103 strips away embodiment and tests a clean hypothesis: does the
intra-circuit recurrent connectivity of the real Drosophila Mushroom Body
support working memory better than random sparse W_rec of matched density?

Architecture (mirrors E93 with H=2327 to match FlyEM MB Kenyon cell count):
  Input -> H spiking LIF neurons -> readout
  W_in:  dense (n_classes, H), trainable
  W_rec: sparse (H, H), three variants:
           RANDOM:  Erdos-Renyi sparse with matched density
           FLYEM:   actual MB-internal connectivity from Janelia hemibrain
           SHUFFLED: configuration-model rewiring of FLYEM (preserves in-degree)
  W_out: dense (H, n_classes), trainable
  B:     dense (n_classes, H) random frozen for error broadcast

Learning rule: e-prop (Bellec 2020), exactly as in E93.

Task: T_obs=5 ticks of one-hot cue, then T_delay=10 ticks of zero input,
then classify cue identity from final spike pattern.

Pre-registered hypothesis:
  H_E103: accuracy(FLYEM) >= 0.85 AND
          d(FLYEM vs RANDOM)   >= 2.0 AND
          d(FLYEM vs SHUFFLED) >= 2.0.

This is the cleanest possible test of "does biological MB topology
contribute to working memory beyond what random sparse can achieve". If
FLYEM beats both controls in this minimal abstract setting, the finding
is unambiguous.

Smoke: 1 seed x 3 cond x 2k trials (~10 min).
Full: 5 seeds x 3 cond x 20k trials.
"""
from __future__ import annotations
import os, sys, time, json, argparse, math
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy import sparse


def _find_flyem_dir() -> str:
    rel = Path("data/flyem/exported-traced-adjacencies-v1.2")
    here = Path(__file__).resolve().parent
    for d in [here, *here.parents]:
        cand = d / rel
        if (cand / "traced-neurons.csv").exists():
            return str(cand)
    return str((Path(__file__).resolve().parent.parent / rel))
DEFAULT_FLYEM = _find_flyem_dir()
if "FLYEM_DATA_DIR" not in os.environ:
    os.environ["FLYEM_DATA_DIR"] = DEFAULT_FLYEM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTDIR = Path(__file__).parent / "results" / "e103_flyem_mb_abstract"


def _surrogate_derivative(v, threshold, beta=5.0):
    return 1.0 / (1.0 + beta * np.abs(v - threshold)) ** 2


def _shuffle_csr_degree_preserving(W: sparse.csr_matrix, seed: int) -> sparse.csr_matrix:
    """Configuration-model shuffle: keep per-target in-degree exactly,
    redraw source indices uniformly. Preserves diagonal-free structure
    by re-rejecting self-loops."""
    rng = np.random.default_rng(seed)
    coo = W.tocoo()
    n = W.shape[0]
    cols_new = rng.integers(0, n, size=coo.col.shape[0]).astype(coo.col.dtype)
    # avoid self-loops: replace any col==row with a new random pick
    self_loop = (cols_new == coo.row)
    while self_loop.any():
        cols_new[self_loop] = rng.integers(0, n, size=int(self_loop.sum())).astype(coo.col.dtype)
        self_loop = (cols_new == coo.row)
    return sparse.csr_matrix((coo.data.copy(), (coo.row, cols_new)),
                             shape=W.shape, dtype=W.dtype)


def _lesion_top_indegree(W: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Silence the top-k neurons by in-degree (zero out their incoming
    AND outgoing edges). Returns a new CSR with those rows+columns set
    to zero. Used as a probe for hub-criticality."""
    if k <= 0: return W
    in_deg = np.asarray(np.diff(W.indptr), dtype=np.int64)
    top_idx = np.argsort(-in_deg)[:k]
    # zero target rows
    W = W.copy().tolil()
    for i in top_idx:
        W.rows[i] = []
        W.data[i] = []
    W = W.tocsr()
    # zero source columns (remove edges going INTO those neurons as well as
    # edges going OUT from them via column-wise masking)
    csc = W.tocsc()
    csc = csc.copy().tolil()
    for j in top_idx:
        csc.rows[j] = []
        csc.data[j] = []
    return csc.tocsr()


def _build_W_rec(condition: str, H: int, target_nnz: int,
                  flyem_data: dict | None, seed: int,
                  circuit_name: str = "mushroom",
                  lesion_top_k: int = 0) -> sparse.csr_matrix:
    """Return a sparse H x H recurrent matrix matched to target_nnz.
    `circuit_name` selects which FlyEM intra-circuit matrix to use
    (default: mushroom). Same RANDOM and SHUFFLED logic applies for any
    circuit; only the H and target_nnz change."""
    rng = np.random.default_rng(seed + 31337)
    if condition == "RANDOM":
        nnz = int(target_nnz)
        rows = rng.integers(0, H, size=nnz)
        cols = rng.integers(0, H, size=nnz)
        mask = rows != cols
        rows, cols = rows[mask], cols[mask]
        vals = rng.normal(0, 1.0 / np.sqrt(max(target_nnz / H, 1.0)),
                          size=rows.shape[0]).astype(np.float32)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(H, H), dtype=np.float32)
    if condition in ("FLYEM", "SHUFFLED", "FLYEM_LESION", "SHUFFLED_LESION"):
        if flyem_data is None or circuit_name not in flyem_data.get("intra_projections", {}):
            raise ValueError(f"FlyEM intra-circuit '{circuit_name}' not available")
        W = flyem_data["intra_projections"][circuit_name].astype(np.float32)
        if W.shape != (H, H):
            raise ValueError(f"FlyEM {circuit_name} shape {W.shape} != ({H},{H})")
        fan_in_avg = max(W.nnz / W.shape[0], 1.0)
        scale = (1.0 / np.sqrt(fan_in_avg)) / max(np.abs(W.data).mean(), 1e-6)
        Wn = W.copy()
        Wn.data = (Wn.data * scale).astype(np.float32)
        if condition == "FLYEM":
            return _lesion_top_indegree(Wn, lesion_top_k)
        if condition == "FLYEM_LESION":
            return _lesion_top_indegree(Wn, lesion_top_k if lesion_top_k > 0 else 10)
        # SHUFFLED or SHUFFLED_LESION
        Ws = _shuffle_csr_degree_preserving(Wn, seed=seed + 99)
        if condition == "SHUFFLED_LESION":
            return _lesion_top_indegree(Ws, lesion_top_k if lesion_top_k > 0 else 10)
        return _lesion_top_indegree(Ws, lesion_top_k)
    raise ValueError(f"Unknown condition: {condition}")


def _init_agent(seed, H, C, A, W_rec):
    rng = np.random.default_rng(seed)
    return {
        "W_in":  rng.normal(0, np.sqrt(2.0 / C),
                            size=(C, H)).astype(np.float32),
        "W_rec": W_rec,  # sparse CSR (H, H)
        "W_out": rng.normal(0, np.sqrt(2.0 / H),
                            size=(H, A)).astype(np.float32),
        # FROZEN random feedback for error broadcast (e-prop's key ingredient)
        "B":     rng.normal(0, np.sqrt(2.0 / A),
                            size=(A, H)).astype(np.float32),
        "H": H, "C": C, "A": A,
    }


def _run_with_eligibility(agent, ctx_oh, T_obs, T_delay, tau=8.0,
                           threshold=0.3, alpha=0.95):
    """Forward pass + accumulate eligibility traces for W_in and W_rec.
    Returns (logits, spike_train, mem_train, elig_in, elig_rec_data).
    elig_rec_data has same shape as W_rec.data (sparse-aligned)."""
    H = agent["H"]
    decay = 1.0 - 1.0 / tau
    T = T_obs + T_delay
    v = np.zeros(H, dtype=np.float32)
    spike = np.zeros(H, dtype=np.float32)
    zero_in = np.zeros_like(ctx_oh)

    elig_in_acc = np.zeros_like(agent["W_in"])
    W_rec = agent["W_rec"]
    elig_rec_data = np.zeros_like(W_rec.data)
    # precompute row indices of W_rec.data
    if not hasattr(_run_with_eligibility, "_row_cache"):
        _run_with_eligibility._row_cache = {}
    cache = _run_with_eligibility._row_cache
    key = id(W_rec)
    rows_of_data = cache.get(key)
    if rows_of_data is None or rows_of_data.shape[0] != W_rec.nnz:
        rows_of_data = np.repeat(np.arange(W_rec.shape[0]),
                                  np.diff(W_rec.indptr)).astype(np.int32)
        cache[key] = rows_of_data
    cols_of_data = W_rec.indices  # source neurons per data entry

    prev_spike = np.zeros(H, dtype=np.float32)
    spike_train = []
    for t in range(T):
        x_t = ctx_oh if t < T_obs else zero_in
        # I = W_in_pre @ x + W_rec @ prev_spike (sparse matvec)
        I = x_t @ agent["W_in"] + W_rec.dot(prev_spike)
        v = decay * v + (1.0 - decay) * I
        v = v * (1.0 - spike)
        psi = _surrogate_derivative(v, threshold)  # shape (H,)
        spike = (v > threshold).astype(np.float32)

        # Eligibility update:
        # W_in[c, j]: pre = x_t[c], post derivative = psi[j]
        elig_in_acc = alpha * elig_in_acc + np.outer(x_t, psi)
        # W_rec[j_target, k_source].data[m]: pre = prev_spike[ cols_of_data[m] ],
        #                                    post = psi[ rows_of_data[m] ]
        # Compute per-data-entry product:
        contrib = prev_spike[cols_of_data] * psi[rows_of_data]
        elig_rec_data = alpha * elig_rec_data + contrib

        spike_train.append(spike.copy())
        prev_spike = spike

    tail = np.mean(np.stack(spike_train[-3:], axis=0), axis=0)
    logits = tail @ agent["W_out"]
    return logits, spike_train, elig_in_acc, elig_rec_data, rows_of_data, tail


def _eprop_update(agent, ctx_oh, logits, target_idx, elig_in_acc,
                   elig_rec_data, rows_of_data, tail, lr=1e-3):
    # softmax cross-entropy gradient
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    error = p.copy()
    error[target_idx] -= 1.0  # shape (A,)
    # learning signal at hidden layer via frozen random feedback B
    L = error @ agent["B"]  # shape (H,)
    # dW_in[c, j] = elig_in_acc[c, j] * L[j]
    dW_in = elig_in_acc * L[np.newaxis, :]
    # dW_rec[j_target, k_source].data[m] = elig_rec_data[m] * L[ rows_of_data[m] ]
    dW_rec_data = elig_rec_data * L[rows_of_data]
    # dW_out: output layer can use direct gradient (e-prop allows)
    dW_out = np.outer(tail, error)

    agent["W_in"] -= (lr * dW_in).astype(np.float32)
    agent["W_rec"].data = np.clip(
        agent["W_rec"].data - (lr * dW_rec_data).astype(np.float32),
        -2.0, 2.0).astype(np.float32)
    agent["W_out"] -= (lr * dW_out).astype(np.float32)
    np.clip(agent["W_in"], -2.0, 2.0, out=agent["W_in"])
    np.clip(agent["W_out"], -2.0, 2.0, out=agent["W_out"])


def _train(seed, condition, flyem_data, H, target_nnz,
           n_trials, C, A, T_obs, T_delay, lr, circuit_name="mushroom",
           lesion_top_k=0):
    rng = np.random.default_rng(seed + 7)
    W_rec = _build_W_rec(condition, H, target_nnz, flyem_data, seed,
                         circuit_name=circuit_name,
                         lesion_top_k=lesion_top_k)
    agent = _init_agent(seed, H, C, A, W_rec)
    correct_hist = []
    for t in range(n_trials):
        c = int(rng.integers(0, C))
        ctx_oh = np.zeros(C, dtype=np.float32); ctx_oh[c] = 1.0
        logits, _, elig_in, elig_rec, rows, tail = \
            _run_with_eligibility(agent, ctx_oh, T_obs, T_delay)
        a = int(np.argmax(logits))
        correct_hist.append(int(a == c))
        _eprop_update(agent, ctx_oh, logits, c, elig_in, elig_rec, rows, tail, lr)
        if t > 0 and t % 2000 == 0:
            recent = np.mean(correct_hist[-1000:])
            print(f"  [{condition} seed{seed}] trial {t:>6d} "
                  f"recent_acc={recent:.3f}", flush=True)
    return agent, correct_hist


def _measure(agent, n, C, A, T_obs, T_delay, seed):
    rng = np.random.default_rng(seed + 999)
    correct = 0
    for _ in range(n):
        c = int(rng.integers(0, C))
        ctx_oh = np.zeros(C, dtype=np.float32); ctx_oh[c] = 1.0
        logits, _, _, _, _, _ = _run_with_eligibility(
            agent, ctx_oh, T_obs, T_delay)
        if int(np.argmax(logits)) == c:
            correct += 1
    return correct / n


def _trial_to_thresh(corr_hist, thresh=0.95, window=200):
    """Return the first trial index where the running mean over `window`
    trials reaches `thresh`. Returns None if never reached. Robust to
    short oscillations.
    """
    if len(corr_hist) < window:
        return None
    cs = np.cumsum(corr_hist)
    # running window mean: starts at trial `window`
    rolling = (cs[window:] - cs[:-window]) / window
    above = np.where(rolling >= thresh)[0]
    return int(above[0] + window) if len(above) else None


def _worker(args):
    (seed, condition, flyem_data, H, target_nnz, n_trials, C, A, T_obs,
     T_delay, lr, circuit_name, lesion_top_k) = args
    t0 = time.time()
    agent, corr_hist = _train(seed, condition, flyem_data, H, target_nnz,
                                n_trials, C, A, T_obs, T_delay, lr,
                                circuit_name=circuit_name,
                                lesion_top_k=lesion_top_k)
    test_acc = _measure(agent, n=2000, C=C, A=A, T_obs=T_obs, T_delay=T_delay, seed=seed)
    final_train = float(np.mean(corr_hist[-min(1000, len(corr_hist)):]))
    # convergence speed metrics
    trial_95 = _trial_to_thresh(corr_hist, thresh=0.95, window=200)
    trial_80 = _trial_to_thresh(corr_hist, thresh=0.80, window=200)
    elapsed = time.time() - t0
    W_rec = agent["W_rec"]
    result = {
        "seed": seed,
        "condition": condition,
        "circuit": circuit_name,
        "test_accuracy": test_acc,
        "final_train_acc": final_train,
        "trial_to_95": trial_95,
        "trial_to_80": trial_80,
        "W_rec_nnz": int(W_rec.nnz),
        "W_rec_shape": list(W_rec.shape),
        "n_trials": int(n_trials),
        "T_obs": T_obs, "T_delay": T_delay,
        "elapsed": elapsed,
    }
    t95_str = f"{trial_95}" if trial_95 is not None else "NEVER"
    t80_str = f"{trial_80}" if trial_80 is not None else "NEVER"
    print(f"seed={seed} circ={circuit_name:14s} {condition:9s} "
          f"nnz={W_rec.nnz:>7d} final={final_train:.3f} test={test_acc:.3f} "
          f"t95={t95_str:>5s} t80={t80_str:>5s} {elapsed:.0f}s",
          flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--n_trials", type=int, default=20_000)
    p.add_argument("--C", type=int, default=2, help="cue classes (binary)")
    p.add_argument("--A", type=int, default=2, help="action classes")
    p.add_argument("--T_obs", type=int, default=5)
    p.add_argument("--T_delay", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--conditions", nargs="+",
                   default=["RANDOM", "FLYEM", "SHUFFLED"])
    p.add_argument("--circuits", nargs="+", default=["mushroom"],
                   help="FlyEM circuits to test (mushroom, central_complex, "
                        "antennal, lateral_horn). Each tested independently.")
    p.add_argument("--lesion_top_k", type=int, default=0,
                   help="If >0, silence the top-k in-degree neurons in W_rec "
                        "(hub criticality probe).")
    args = p.parse_args()

    if args.smoke:
        args.seeds = 1
        args.n_trials = 2000
        args.workers = 1

    OUTDIR.mkdir(parents=True, exist_ok=True)
    print(f"E103 abstract trace conditioning + FlyEM MB W_rec "
          f"({'SMOKE' if args.smoke else 'FULL'})")
    print(f"  conditions={args.conditions}")
    print(f"  seeds={args.seeds}  n_trials={args.n_trials}  "
          f"workers={args.workers}")
    print(f"  C={args.C}  A={args.A}  T_obs={args.T_obs}  T_delay={args.T_delay}  lr={args.lr}")

    print(f"\n[main] Loading FlyEM connectome ...")
    from backend.flyem_connectome import load_flyem_projections
    t_load = time.time()
    fdata = load_flyem_projections(os.environ["FLYEM_DATA_DIR"],
                                    target_sizes=None, verbose=False)
    print(f"[main] Loaded in {time.time()-t_load:.0f}s. "
          f"sizes={fdata['sizes']}")
    print(f"[main] intra-circuit synapse counts: "
          f"{ {k: v.nnz for k, v in fdata['intra_projections'].items()} }")

    # Build task list across all (circuit, condition, seed) triples.
    seeds = list(range(1, args.seeds + 1))
    tasks = []
    for circ in args.circuits:
        if circ not in fdata["intra_projections"]:
            print(f"[main] WARN: circuit '{circ}' has no intra-connectivity, skipping")
            continue
        H_c = fdata["sizes"][circ]
        nnz_c = int(fdata["intra_projections"][circ].nnz)
        print(f"[main]   {circ:15s}: H={H_c:>5d}, nnz={nnz_c:>7d}")
        for c in args.conditions:
            for s in seeds:
                tasks.append((s, c, fdata, H_c, nnz_c, args.n_trials,
                              args.C, args.A, args.T_obs, args.T_delay,
                              args.lr, circ, args.lesion_top_k))

    print(f"\n[main] Dispatching {len(tasks)} runs to {args.workers} worker(s)...")
    t0 = time.time()
    results = []
    if args.workers <= 1:
        for task in tasks:
            results.append(_worker(task))
    else:
        with mp.Pool(args.workers) as pool:
            for r in pool.imap_unordered(_worker, tasks):
                results.append(r)
    total_elapsed = time.time() - t0
    print(f"\n[main] Total: {total_elapsed:.0f}s\n")

    out_json = OUTDIR / ("smoke.json" if args.smoke else "results.json")
    with open(out_json, "w") as f:
        json.dump({"args": vars(args), "results": results,
                   "elapsed": total_elapsed}, f, indent=2)
    print(f"[main] Saved -> {out_json}")

    print("\n=== ACCURACY SUMMARY (per circuit x condition) ===")
    chance = 1.0 / args.C
    print(f"  chance = {chance:.3f}")
    print(f"  {'circuit':14s}  {'condition':10s}  {'test_acc':>14s}  "
          f"{'final_train':>14s}  {'trial_to_80':>12s}  {'trial_to_95':>12s}  {'n_solved':>10s}")
    by_cc = {}
    for r in results:
        key = (r["circuit"], r["condition"])
        by_cc.setdefault(key, []).append(r)
    for circ in args.circuits:
        for cond in args.conditions:
            rows = by_cc.get((circ, cond), [])
            if not rows: continue
            vals = [r["test_accuracy"] for r in rows]
            finals = [r["final_train_acc"] for r in rows]
            t95 = [r["trial_to_95"] for r in rows]
            t80 = [r["trial_to_80"] for r in rows]
            m = np.mean(vals); s = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            fm = np.mean(finals); fs = np.std(finals, ddof=1) if len(finals) > 1 else 0.0
            t80_sol = [x for x in t80 if x is not None]
            t95_sol = [x for x in t95 if x is not None]
            t80_str = f"{np.mean(t80_sol):.0f}" if t80_sol else "NEVER"
            t95_str = f"{np.mean(t95_sol):.0f}" if t95_sol else "NEVER"
            n_solved = f"{len(t95_sol)}/{len(t95)}"
            print(f"  {circ:14s}  {cond:10s}  {m:>5.3f}+/-{s:.3f}  "
                  f"{fm:>5.3f}+/-{fs:.3f}  {t80_str:>12s}  {t95_str:>12s}  {n_solved:>10s}")

    print("\n=== HYPOTHESIS TEST: H_E103 per circuit ===")
    print("H_E103: acc(FLYEM) >= 0.85 AND d vs RANDOM >= 2.0 AND d vs SHUFFLED >= 2.0")
    for circ in args.circuits:
        flyem_rows = by_cc.get((circ, "FLYEM"), [])
        if not flyem_rows: continue
        flyem_v = [r["test_accuracy"] for r in flyem_rows]
        mean_flyem = np.mean(flyem_v)
        ds = {}
        for other in ("RANDOM", "SHUFFLED"):
            ov_rows = by_cc.get((circ, other), [])
            if ov_rows and len(flyem_v) > 1 and len(ov_rows) > 1:
                ov = [r["test_accuracy"] for r in ov_rows]
                pooled_sd = math.sqrt(
                    (np.var(flyem_v, ddof=1) + np.var(ov, ddof=1)) / 2)
                ds[other] = (mean_flyem - np.mean(ov)) / max(pooled_sd, 1e-6)
            else:
                ds[other] = float("nan")
        ok_random = ds.get("RANDOM", float("-inf")) >= 2.0
        ok_shuffled = ds.get("SHUFFLED", float("-inf")) >= 2.0
        ok_auc = mean_flyem >= 0.85
        mark = "*** PASS" if (ok_random and ok_shuffled and ok_auc) else ""
        print(f"  {circ:14s}  AUC(FLYEM)={mean_flyem:.3f}  "
              f"d_vs_RANDOM={ds.get('RANDOM', float('nan')):+.2f}  "
              f"d_vs_SHUFFLED={ds.get('SHUFFLED', float('nan')):+.2f}  {mark}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
