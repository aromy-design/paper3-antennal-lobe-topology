"""
FlyEM Drosophila Hemibrain connectome loader.

Replaces the random sparse projections in InsectBrainV2 with the actual
synapse-level connectivity from Janelia's FlyEM hemibrain dataset
(Scheffer et al. 2020, eLife; v1.2.1 release).

Public data:
  https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz
  (~150 MB, ~25k neurons in ROI-labelled hemibrain)

Workflow:
  1. Download tarball, extract:
       traced-neurons.csv      (bodyId, instance, type, status)
       traced-roi-connections.csv  (bodyId_pre, bodyId_post, roi, weight)
  2. Map each neuron to one of our 7 circuits via ROI / type / instance
  3. Build CSR projection matrices between circuits
  4. Substitute into InsectBrainV2

This module implements (3)+(4); (1)+(2) require manual download or scripted
fetch (gated below behind FLYEM_DATA_DIR env var).

Mapping (FlyEM ROI / cell-type -> our circuit):
  ME(R), ME(L), LO, LOP                                            -> vision
  AL                                                                -> antennal
  LH(R), LH(L)                                                      -> lateral_horn
  MB(+ALL: CA, PED, gamma, alpha, beta, prime lobes)                -> mushroom
  CX (FB, EB, NO, AB, PB)                                           -> central_complex
  SEZ (GNG)                                                         -> subesophageal
  VNC, descending neurons (DN_)                                     -> motor

Cell-type fallback when ROI is ambiguous: use 'instance' or 'type' string match.

Status:
  ✅ Module skeleton + mapping table
  ✅ Loader API (load_flyem_projections)
  ✅ Substitution helper (apply_to_brain)
  ⏳ Tested with real data — requires download
  ⏳ Validation: synapse counts vs Drosophila literature
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from scipy import sparse


# --- ROI to circuit mapping (Janelia FlyEM hemibrain v1.2.1 ROI nomenclature) ---
# Verified against actual ROI list in traced-roi-connections.csv (62 ROIs total).
ROI_TO_CIRCUIT = {
    # Optic lobes (vision) — ME/LOP missing in hemibrain (it's right-half + protocerebrum)
    "LO(R)": "vision",
    "AOTU(R)": "vision",     # anterior optic tubercle (visual descending)

    # Antennal lobe (olfactory primary)
    "AL(R)": "antennal", "AL(L)": "antennal",

    # Lateral horn (innate olfactory)
    "LH(R)": "lateral_horn", "LH(L)": "lateral_horn",

    # Mushroom body (associative learning)
    "CA(R)": "mushroom", "CA(L)": "mushroom",            # calyx
    "PED(R)": "mushroom",                                  # peduncle
    "a'L(R)": "mushroom", "a'L(L)": "mushroom",            # alpha-prime lobe
    "aL(R)": "mushroom", "aL(L)": "mushroom",              # alpha lobe
    "b'L(R)": "mushroom", "b'L(L)": "mushroom",            # beta-prime lobe
    "bL(R)": "mushroom", "bL(L)": "mushroom",              # beta lobe
    "gL(R)": "mushroom", "gL(L)": "mushroom",              # gamma lobe

    # Central complex (heading + path integration)
    "FB": "central_complex",                                # fan-shaped body
    "EB": "central_complex",                                # ellipsoid body
    "PB": "central_complex",                                # protocerebral bridge
    "NO": "central_complex",                                # noduli
    "AB(R)": "central_complex", "AB(L)": "central_complex",  # asymmetric body
    "IB": "central_complex",                                # inferior bridge
    "BU(R)": "central_complex", "BU(L)": "central_complex",  # bulb (input to EB)

    # Subesophageal zone (feeding, gustatory)
    "GNG": "subesophageal",                                 # gnathal ganglion (= SEZ)
    "PRW": "subesophageal",
    "SAD": "subesophageal",

    # Motor / descending pre-motor output
    # SLP+SMP+SIP collectively = superior protocerebrum (premotor staging)
    "SLP(R)": "motor",     # superior lateral protocerebrum
    "SMP(R)": "motor", "SMP(L)": "motor",  # superior medial protocerebrum
    "SIP(R)": "motor",     # superior intermediate protocerebrum
    "LAL(R)": "motor", "LAL(L)": "motor",  # lateral accessory lobe (CX->motor relay)
    "GA(R)": "motor",      # gall (LAL subregion)
    "CRE(R)": "motor", "CRE(L)": "motor",  # crepine (premotor)

    # Higher-order visual (ventrolateral protocerebrum) — vision-associated
    "AVLP(R)": "vision",
    "PVLP(R)": "vision",
    "PLP(R)": "vision",
    "WED(R)": "vision",    # wedge (visual + mechanosensory)
    "ICL(R)": "vision", "SCL(R)": "vision",  # inferior/superior clamp
    "VES(R)": "vision",    # vest

    # Auditory/mechanosensory -> antennal
    "SPS(R)": "antennal", "SPS(L)": "antennal",
    "IPS(R)": "antennal",
    "ATL(R)": "antennal", "ATL(L)": "antennal",
    "FLA(R)": "antennal",
    "CAN(R)": "antennal",
    "EPA(R)": "antennal",
    "ME(R)": "vision",    # in case present
    "LOP(R)": "vision",
    "OCG": "vision",      # ocellar ganglion
    "POC": "central_complex",
    "GOR(R)": "motor", "GOR(L)": "motor",  # gorget
    "HB": "motor",
}

# Cell-type prefixes to circuit (fallback)
TYPE_PREFIX_TO_CIRCUIT = {
    "DN_": "motor",   # descending neurons
    "DNa": "motor", "DNb": "motor", "DNp": "motor",
    "KC": "mushroom",     # Kenyon cells
    "MBON": "mushroom",   # MB output neurons
    "DAN": "mushroom",    # dopaminergic afferents
    "PN":  "antennal",    # projection neurons (uniglomerular -> AL)
    "LHN": "lateral_horn",
    "EPG": "central_complex",
    "PEG": "central_complex",
    "PEN": "central_complex",
    "Δ7":  "central_complex",
    "Mi":  "vision", "Tm": "vision", "L1": "vision", "L2": "vision",
    "T4":  "vision", "T5": "vision",
}


def assign_circuit(roi_set: set, cell_type: str | None, instance: str | None) -> str | None:
    """Assign a single neuron to one of our 7 circuits.

    Priority: ROI majority > type prefix > None (skip).
    """
    # ROI vote
    votes = {}
    for roi in roi_set:
        c = ROI_TO_CIRCUIT.get(roi)
        if c:
            votes[c] = votes.get(c, 0) + 1
    if votes:
        return max(votes, key=votes.get)

    # Type prefix
    if cell_type:
        for prefix, circ in TYPE_PREFIX_TO_CIRCUIT.items():
            if cell_type.startswith(prefix):
                return circ
    if instance:
        for prefix, circ in TYPE_PREFIX_TO_CIRCUIT.items():
            if instance.startswith(prefix):
                return circ

    return None


def load_flyem_projections(data_dir: str | Path,
                           target_sizes: dict | None = None,
                           verbose: bool = True) -> dict:
    """Load FlyEM hemibrain CSVs and build inter-circuit CSR projection matrices.

    Args:
        data_dir: directory containing 'traced-neurons.csv' and
                  'traced-roi-connections.csv' (extracted from Janelia tarball).
        target_sizes: dict {circuit_name: target_n}. If provided, downsample
                      neurons in each circuit to fit our InsectBrainV2 sizes.
                      If None, return native FlyEM sizes.
        verbose: print progress.

    Returns:
        dict with:
            'sizes': {circuit_name: n_neurons}
            'projections': {(src,dst): scipy.sparse.csr_matrix}  shape (n_dst, n_src)
            'metadata': {'n_neurons_total': int, 'n_synapses_total': int, ...}
    """
    import csv as _csv
    data_dir = Path(data_dir)
    nf = data_dir / "traced-neurons.csv"
    cf = data_dir / "traced-roi-connections.csv"
    if not nf.exists() or not cf.exists():
        raise FileNotFoundError(
            f"Missing FlyEM CSVs in {data_dir}. Expected:\n"
            f"  {nf}\n  {cf}\n"
            "Download from "
            "https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz "
            "and extract.")

    # 1. Parse neurons -> cell type / instance metadata
    if verbose: print(f"[FlyEM] Parsing {nf} ...")
    neuron_meta = {}   # bodyId -> (type, instance)
    with open(nf, newline="") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            bid = int(row["bodyId"])
            neuron_meta[bid] = (row.get("type"), row.get("instance"))

    # 1b. Aggregate ROI weights from connections (where each neuron has synapses)
    if verbose: print(f"[FlyEM] Aggregating ROI weights from {cf} (pass 1/2) ...")
    neuron_roi_weights = {}  # bodyId -> {roi: weight_sum}
    with open(cf, newline="") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            try:
                pre = int(row["bodyId_pre"])
                post = int(row["bodyId_post"])
                w = int(row["weight"])
            except (KeyError, ValueError):
                continue
            roi = row.get("roi", "").strip().strip('"')
            if not roi:
                continue
            for bid in (pre, post):
                if bid not in neuron_meta:
                    continue
                d = neuron_roi_weights.setdefault(bid, {})
                d[roi] = d.get(roi, 0) + w

    # 1c. Assign each neuron to its dominant circuit
    neuron_to_circuit = {}
    for bid, roi_w in neuron_roi_weights.items():
        # collapse ROIs to circuit votes weighted by synapse count
        circuit_votes = {}
        for roi, w in roi_w.items():
            c = ROI_TO_CIRCUIT.get(roi)
            if c:
                circuit_votes[c] = circuit_votes.get(c, 0) + w
        if circuit_votes:
            best = max(circuit_votes, key=circuit_votes.get)
            neuron_to_circuit[bid] = best
            continue
        # ROI fallback: use type prefix
        t, inst = neuron_meta.get(bid, (None, None))
        c = assign_circuit(set(), t, inst)
        if c:
            neuron_to_circuit[bid] = c

    if verbose:
        print(f"[FlyEM] {len(neuron_to_circuit)} neurons assigned to circuits")
        from collections import Counter
        cc = Counter(neuron_to_circuit.values())
        for k, v in sorted(cc.items()):
            print(f"         {k}: {v}")

    # 2. Optionally downsample to target sizes
    circuit_neurons = {}  # circuit -> list of bodyIds
    for bid, c in neuron_to_circuit.items():
        circuit_neurons.setdefault(c, []).append(bid)

    if target_sizes:
        rng = np.random.default_rng(0)
        for c, bids in list(circuit_neurons.items()):
            tgt = target_sizes.get(c, len(bids))
            if len(bids) > tgt:
                idx = rng.choice(len(bids), size=tgt, replace=False)
                circuit_neurons[c] = [bids[i] for i in idx]
            # if fewer than target, keep all (no upsampling)

    # bodyId -> (circuit, local_index)
    neuron_idx = {}
    final_sizes = {}
    for c, bids in circuit_neurons.items():
        final_sizes[c] = len(bids)
        for i, bid in enumerate(bids):
            neuron_idx[bid] = (c, i)

    # 3. Parse synapse adjacencies -> build projections per (src,dst) circuit
    if verbose: print(f"[FlyEM] Parsing {cf} (this may take a minute) ...")
    edge_lists = {}  # (src,dst) -> (rows, cols, weights)   inter-circuit
    intra_edge_lists = {}  # circuit -> (rows, cols, weights)   within-circuit
    n_synapses = 0
    n_intra_synapses = 0
    with open(cf, newline="") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            try:
                pre = int(row["bodyId_pre"])
                post = int(row["bodyId_post"])
                w = float(row["weight"])
            except (KeyError, ValueError):
                continue
            if pre not in neuron_idx or post not in neuron_idx:
                continue
            src_c, src_i = neuron_idx[pre]
            dst_c, dst_i = neuron_idx[post]
            if src_c == dst_c:
                # within-circuit: collect for the intra-circuit recurrent matrix
                if src_c not in intra_edge_lists:
                    intra_edge_lists[src_c] = ([], [], [])
                intra_edge_lists[src_c][0].append(dst_i)
                intra_edge_lists[src_c][1].append(src_i)
                intra_edge_lists[src_c][2].append(w)
                n_intra_synapses += 1
                continue
            key = (src_c, dst_c)
            if key not in edge_lists:
                edge_lists[key] = ([], [], [])
            edge_lists[key][0].append(dst_i)
            edge_lists[key][1].append(src_i)
            edge_lists[key][2].append(w)
            n_synapses += 1

    # 4. Build CSR matrices (normalized weights)
    projections = {}
    for (src, dst), (rows, cols, vals) in edge_lists.items():
        n_dst = final_sizes[dst]
        n_src = final_sizes[src]
        # normalize: scale to ~1 per outgoing synapse (Drosophila weights are integer counts)
        vals = np.asarray(vals, dtype=np.float32)
        vals = vals / max(vals.mean(), 1.0)  # mean-normalized, preserves contrast
        m = sparse.csr_matrix((vals, (rows, cols)), shape=(n_dst, n_src), dtype=np.float32)
        projections[(src, dst)] = m
        if verbose:
            print(f"[FlyEM] {src:>16s} -> {dst:<16s}: {m.nnz:>7d} synapses")

    # 4b. Build intra-circuit recurrent matrices (square, n x n per circuit)
    intra_projections = {}
    for circ, (rows, cols, vals) in intra_edge_lists.items():
        n = final_sizes[circ]
        vals = np.asarray(vals, dtype=np.float32)
        vals = vals / max(vals.mean(), 1.0)
        m = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
        intra_projections[circ] = m
        if verbose:
            print(f"[FlyEM] {circ:>16s} -> {circ:<16s}: {m.nnz:>7d} intra-circuit synapses")

    return {
        "sizes": final_sizes,
        "projections": projections,
        "intra_projections": intra_projections,
        "metadata": {
            "n_neurons_total": sum(final_sizes.values()),
            "n_synapses_total": n_synapses,
            "n_intra_synapses_total": n_intra_synapses,
            "data_dir": str(data_dir),
        },
    }


# Map projection key -> InsectBrainV2 attribute name
PROJECTION_NAMES = {
    ("vision", "mushroom"): "W_vis_to_mush",
    ("antennal", "mushroom"): "W_ant_to_mush",
    ("mushroom", "lateral_horn"): "W_mush_to_lh",
    ("mushroom", "motor"): "W_mush_to_motor",
    ("central_complex", "motor"): "W_cx_to_motor",
    ("lateral_horn", "motor"): "W_lh_to_motor",
    ("subesophageal", "motor"): "W_seg_to_motor",
}


def _pad_csr_rows(m, n_rows_target: int):
    """Pad a CSR matrix with extra zero rows at the bottom.

    Needed when the brain pads a destination circuit (e.g. motor) to a
    multiple of n_actions. The FlyEM matrix has the raw circuit size;
    the brain has the padded size. We append zero rows so the shape
    matches without distorting the data.
    """
    n_pad = int(n_rows_target) - int(m.shape[0])
    if n_pad <= 0:
        return m
    n_cols = int(m.shape[1])
    zero_rows = sparse.csr_matrix((n_pad, n_cols), dtype=m.dtype)
    return sparse.vstack([m, zero_rows], format="csr").astype(m.dtype)


def apply_to_brain(brain, flyem_data: dict, allow_missing: bool = True,
                    pad_rows: bool = True):
    """Substitute random sparse projections in InsectBrainV2 with FlyEM data.

    Only substitutes projections present in BOTH the brain and the data.
    Missing projections are left unchanged (random) unless allow_missing=False.

    If pad_rows=True (default) and the brain's destination dimension is a
    small multiple of the FlyEM destination dimension (e.g. motor padded
    from 5782 to 5784 to be divisible by n_actions), the FlyEM matrix is
    extended with zero rows so the shapes match. The added padding has no
    effect on dynamics (the extra motor neurons receive no input from this
    projection, matching what they'd receive in FlyEM: nothing).

    Eligibility traces (brain._traces) are resized to match the new nnz of
    each substituted projection, since the random init and FlyEM data have
    different sparsity patterns. Without this, brain.step() would crash
    when broadcasting trace * W.data.

    Args:
        brain: InsectBrainV2 instance
        flyem_data: output of load_flyem_projections()
        allow_missing: if False, raises ValueError on missing projections.
        pad_rows: if True, zero-pad destination dim when brain > flyem by a
                  small margin (typically <= n_actions).

    Returns:
        list of substituted projection names.
    """
    substituted = []
    has_traces = hasattr(brain, "_traces") and isinstance(brain._traces, dict)
    has_slow = hasattr(brain, "_traces_slow") and isinstance(brain._traces_slow, dict)
    for (src, dst), attr in PROJECTION_NAMES.items():
        if (src, dst) in flyem_data["projections"]:
            new_w = flyem_data["projections"][(src, dst)]
            old_w = getattr(brain, attr)
            # Optional padding: brain destination is larger than FlyEM by a
            # small margin (motor pad for n_actions divisibility).
            if pad_rows and new_w.shape[1] == old_w.shape[1] and new_w.shape[0] < old_w.shape[0]:
                gap = int(old_w.shape[0]) - int(new_w.shape[0])
                if gap <= 16:  # tolerate small motor-pad gap
                    new_w = _pad_csr_rows(new_w, old_w.shape[0])
            if new_w.shape != old_w.shape:
                if allow_missing:
                    print(f"[FlyEM] WARN: {attr} shape mismatch "
                          f"flyem={new_w.shape} brain={old_w.shape}, skipping")
                    continue
                raise ValueError(
                    f"Shape mismatch for {attr}: FlyEM {new_w.shape}, brain {old_w.shape}")
            setattr(brain, attr, new_w)
            substituted.append(attr)
            # resize eligibility trace to match new nnz
            if has_traces and attr in brain._traces:
                brain._traces[attr] = np.zeros_like(new_w.data)
            # resize slow-neuromodulator trace as well
            if has_slow and attr in brain._traces_slow:
                brain._traces_slow[attr] = np.zeros_like(new_w.data)
            # invalidate e-prop row-index cache so it gets rebuilt on next plasticity step
            if hasattr(brain, "_rows_cache") and isinstance(brain._rows_cache, dict):
                brain._rows_cache.pop(attr, None)
        elif not allow_missing:
            raise ValueError(f"FlyEM data missing projection {src}->{dst}")
    return substituted


def shuffle_projections(flyem_data: dict, seed: int = 0,
                        preserve: str = "degree") -> dict:
    """Return a copy of flyem_data with each inter-circuit projection rewired.

    Two modes:
      "degree":  configuration model. For each CSR matrix, redraw the source
                 indices column uniformly at random while keeping (rows, vals)
                 unchanged. This preserves per-target in-degree exactly and
                 preserves the global out-degree distribution in expectation;
                 it destroys the specific pre->post pairing (topology).
      "edges":   simple permutation of weights across the existing nnz slots;
                 keeps the sparsity pattern identical, only scrambles weight
                 magnitudes. Weaker null model; included for completeness.

    Args:
        flyem_data: output of load_flyem_projections().
        seed: RNG seed for the shuffle.
        preserve: one of "degree" or "edges".

    Returns:
        dict with same keys as input, but with rewired CSR matrices in
        'projections'. 'sizes' and 'metadata' are kept (metadata gets a
        'shuffled' flag).
    """
    if preserve not in ("degree", "edges"):
        raise ValueError(f"preserve must be 'degree' or 'edges', got {preserve!r}")
    rng = np.random.default_rng(seed)
    new_proj = {}
    for (src, dst), m in flyem_data["projections"].items():
        coo = m.tocoo()
        rows = coo.row.copy()
        cols = coo.col.copy()
        vals = coo.data.copy()
        n_src = m.shape[1]
        if preserve == "degree":
            # redraw source partners uniformly; in-degree of each target is
            # exactly preserved because we touch only cols, not rows.
            cols = rng.integers(0, n_src, size=cols.shape[0]).astype(cols.dtype)
        else:  # "edges"
            # permute weights across existing edges; keeps sparsity pattern.
            perm = rng.permutation(vals.shape[0])
            vals = vals[perm]
        new_proj[(src, dst)] = sparse.csr_matrix(
            (vals, (rows, cols)), shape=m.shape, dtype=m.dtype)
    new_data = {
        "sizes": dict(flyem_data["sizes"]),
        "projections": new_proj,
        "metadata": dict(flyem_data.get("metadata", {})),
    }
    new_data["metadata"]["shuffled"] = preserve
    new_data["metadata"]["shuffle_seed"] = int(seed)
    return new_data


def download_instructions():
    return """
To use FlyEM real connectome:

  1. Download tarball (~150 MB):
       curl -O https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz

  2. Extract:
       tar xzf exported-traced-adjacencies-v1.2.tar.gz
       # produces a folder with traced-neurons.csv and traced-roi-connections.csv

  3. Set environment variable:
       export FLYEM_DATA_DIR=/path/to/extracted/folder

  4. Use in code:
       from backend.flyem_connectome import load_flyem_projections, apply_to_brain
       data = load_flyem_projections(os.environ['FLYEM_DATA_DIR'],
                                      target_sizes=brain.sizes)
       apply_to_brain(brain, data)
"""


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=os.environ.get("FLYEM_DATA_DIR"))
    p.add_argument("--target_sizes", action="store_true",
                   help="downsample to InsectBrainV2 default sizes")
    args = p.parse_args()

    if not args.data_dir:
        print(download_instructions())
        raise SystemExit(1)

    target = None
    if args.target_sizes:
        from backend.insect_brain_v2 import CIRCUIT_SIZES
        target = CIRCUIT_SIZES

    data = load_flyem_projections(args.data_dir, target_sizes=target, verbose=True)
    print()
    print("=== SUMMARY ===")
    print(f"Total neurons: {data['metadata']['n_neurons_total']}")
    print(f"Total inter-circuit synapses: {data['metadata']['n_synapses_total']}")
    print(f"Sizes: {data['sizes']}")
    print(f"Projections: {len(data['projections'])} matrices")
