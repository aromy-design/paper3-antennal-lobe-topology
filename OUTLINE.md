# Paper 3 — Working Memory in Biological Brains: Learning Rule + Topology

## Target: Nature Communications (or eLife as fallback)

## Tagline

> "Working memory in biological circuits requires both gradient-based
> plasticity AND specific topology in labeled-line areas. The Drosophila
> antennal lobe is the unique circuit where structural fragility
> emerges."

## Story arc (4 main findings)

### Finding 1 — STDP + eligibility fails working memory
**Source:** Paper 2 (E57-E79, n=10 validated)

- Spiking biological agent (InsectBrainV2, 91k neurons) with STDP +
  eligibility traces FAILS trace conditioning at all delays (AUC ~0.50-0.62)
- Tiny LIF SNN (64 neurons) with surrogate-gradient BPTT achieves AUC=1.000
- Established: STDP local rule insufficient for WM, even at biological scale

### Finding 2 — e-prop closes the gap with appropriate topology
**Source:** Paper 2 (E93-E96) + new abstract setting (E103 baseline)

- E-prop (Bellec 2020): biologically plausible, local + frozen feedback
- E93: tiny SNN with e-prop → 92-100% WM accuracy
- E103: scaling to FlyEM-sized circuits (H~2k) preserves the gap:
  - ER random W_rec: 0/20 seed converge
  - FlyEM intra-circuit W_rec: 20/20 seed converge (t95=354)
- **Heavy-tail in-degree distribution is necessary for WM**

### Finding 3 — Cross-circuit comparison reveals AL specificity
**Source:** new (E103 battery)

- Tested 6 circuits of Drosophila hemibrain (MB, CX, AL, LH, vision, motor)
- For 5/6 circuits, heavy-tail in-degree is also SUFFICIENT
  (degree-preserving shuffle works identical to original)
- **AL is the exception**: 20/20 FLYEM converge vs 3/20 SHUFFLED
  (Fisher p=1.28×10⁻⁸, survives Bonferroni + BH-FDR)
- Effect grows with delay: T_delay=20 → 5/8 SHUFFLED converge,
  T_delay=200 → 0/8 SHUFFLED converge

### Finding 4 — Phase transition fragility in AL
**Source:** new (E105 phase transition)

- Progressive shuffle (0% → 100%) reveals:
  - MB: no transition (constant t95 ~211)
  - LH: gradual slowdown (2.5x at 100%)
  - **AL: phase transition** (n_solved drops 4/4 → 1/4 between 95% and 100%)
- Mechanism: AL has 4-5x more feed-forward triangles per edge
- Biological interpretation: glomerular labeled-line organization

## Structure (Nature Communications format)

### Abstract (~200 words)
Three key sentences:
1. Hook: brains compute working memory; what does it require?
2. Findings: STDP fails → e-prop solves → AL specifically needs topology
3. Significance: first principle relating circuit topology to WM capacity

### Introduction (~700 words, 3 paragraphs)
- ¶1: Working memory in biological brains; computational requirements
- ¶2: Connectome data + simulation paradigm; Wang 2024 limitations
- ¶3: Our approach + main findings

### Results (~2000 words, 4 figures)
- §1: STDP + eligibility insufficient (Fig 1: STDP failure curve)
- §2: e-prop with FlyEM topology succeeds; ER fails (Fig 2)
- §3: AL uniquely fragile (Fig 3: cross-circuit + delay scaling)
- §4: Phase transition (Fig 4: shuffle fraction curve)

### Discussion (~800 words, 3-4 paragraphs)
- ¶1: Implications for olfactory coding (Drosophila vs other insects?)
- ¶2: Neuromorphic chip design: when does specific topology matter?
- ¶3: Limitations + future directions
- ¶4: Conclusions

### Methods (~1500 words)
- E-prop derivation/implementation
- FlyEM data processing
- Shuffle protocol (configuration model)
- Trace conditioning task
- Decoder methodology
- Sanity checks

## Figures

### Figure 1: STDP failure
- Panel A: trace conditioning task schematic
- Panel B: AUC decoder per circuit, TRAINED vs NAIVE (E57 results)
- Panel C: scaling with delay (E61-E72 results)
- **Take-away**: STDP fails, regardless of brain scale

### Figure 2: e-prop + heavy-tail necessary
- Panel A: e-prop schematic
- Panel B: ER vs FlyEM bar chart, n_solved (20/20 vs 0/20)
- Panel C: in-degree distribution comparison
- Panel D: spectral radius comparison
- **Take-away**: ER fails, biological topology enables WM

### Figure 3: AL uniquely fragile
- Panel A: 6 circuits bar chart (n_solved FLYEM vs SHUFFLED, n=8)
- Panel B: AL scaling with delay (T_delay=20, 50, 100, 200)
- Panel C: motif analysis (FF triangles per edge by circuit)
- Panel D: schematic of AL glomerular organization
- **Take-away**: AL is the unique labeled-line circuit; mechanism is FF motifs

### Figure 4: Phase transition
- Panel A: t95 vs shuffle fraction (3 circuits)
- Panel B: n_solved vs shuffle fraction
- Panel C: critical threshold identification
- Panel D: connection to fly behavior (predicted experiment)
- **Take-away**: phase transition is AL-unique; quantifies fragility

### Supplementary Figures
- S1: full plasticity sanity checks (E73-E78)
- S2: per-circuit spectral analyses
- S3: lesion top-k hub neurons (distributed not hub-driven)
- S4: out-degree preserving shuffle control
- S5: alternative tasks (multi-cue, longer delays)

## Data + Code repository

- `paper_v3/code/` — minimal reproduction scripts
- `paper_v3/data/` — JSON results from all experiments
- `paper_v3/figures/` — SVG + PNG figures
- GitHub: link to public repo (or Zenodo DOI)

## Suggested reviewers

- **Wolfgang Maass** (TU Graz) — e-prop original author
- **Larry Abbott** (Columbia) — theoretical neuroscience
- **Jeff Lichtman** (Harvard) — connectomics
- **Bruno Olshausen** (Berkeley) — sparse coding
- **Carlos Brody** (Princeton) — working memory

## Timeline

- Week 1: figures + methods
- Week 2: results writing
- Week 3: introduction + discussion
- Week 4: revisions + cover letter + submission

## Open questions for user

1. Include vision/motor n=20 confirmation? (cancelled earlier; would
   strengthen the "AL unique" claim)
2. Cross-delay phase transition (E105 at T_delay=100, 200)?
3. Critical reviewers list (above) ok?
