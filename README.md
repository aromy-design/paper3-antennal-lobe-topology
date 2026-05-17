# The antennal lobe is the unique Drosophila circuit where specific topology is required for working memory

Author: Emanuele Cerni — Independent researcher
Contact: man.cerni05@gmail.com

## Summary

We train spiking recurrent neural networks with the biologically
plausible e-prop learning rule on a binary trace-conditioning working-
memory task, substituting the recurrent weight matrix with the intra-
circuit connectivity of each of six Drosophila hemibrain regions
(mushroom body, central complex, antennal lobe, lateral horn, vision,
motor).

**Main result.** Erdős-Rényi random graphs fail to learn the task in
every tested circuit, demonstrating that heavy-tail in-degree
distribution is necessary. For five of the six regions, this
distributional property is also sufficient: a degree-preserving
configuration-model shuffle of the FlyEM matrix leaves learning
intact. The antennal lobe is the only exception: random rewiring
collapses learning ($p = 1.28 \times 10^{-8}$, $n = 20$ seeds,
Fisher exact, survives Bonferroni and BH-FDR), the effect grows
monotonically with memory delay, and the network shows a sharp drop
in convergence between 95% and 100% shuffle. Motif analysis traces
the source to the antennal lobe's labeled-line glomerular
organization (four-to-five times more feed-forward triangles per edge
than other circuits).

## Repository contents

```
paper3-repo/
├── README.md                     — this file
├── OUTLINE.md                    — story arc + figure plan
├── manuscript/
│   ├── main.tex / main.pdf       — 16-page manuscript
│   ├── supplementary.tex / .pdf  — 3-page supplementary information
│   ├── cover_letter.tex / .pdf   — 2-page cover letter
│   └── references.bib            — bibliography
├── figures/
│   └── fig{1-4}_*.{png,svg,pdf}  — 4 main figures (PNG, SVG, PDF)
└── code/
    ├── paper_figures/
    │   └── fig{1-4}_*.py         — matplotlib scripts for each figure
    ├── experiments/
    │   ├── e103_flyem_mb_abstract.py — main e-prop training script
    │   ├── e103_analyze_indegree.py  — in-degree distribution analysis
    │   ├── e103_spectral.py          — spectral radius analysis
    │   ├── e103_motifs.py            — feed-forward triangle analysis
    │   ├── e103_statistical_analysis.py — Fisher + Bonferroni
    │   └── e105_phase_transition.py  — progressive shuffle scan
    └── backend/
        └── flyem_connectome.py   — FlyEM data loader + shuffle helpers
```

## How to reproduce

### 1. Install dependencies

```
python -m pip install numpy scipy matplotlib
```

Tested with Python 3.10+.

### 2. Download FlyEM hemibrain data

The Drosophila hemibrain v1.2.1 traced-adjacencies dataset is freely
available from Janelia:
https://www.janelia.org/project-team/flyem/hemibrain

Extract the tarball so that the following two files are present:
```
data/flyem/exported-traced-adjacencies-v1.2/traced-neurons.csv
data/flyem/exported-traced-adjacencies-v1.2/traced-roi-connections.csv
```

(The scripts auto-discover this path; alternatively set the
environment variable `FLYEM_DATA_DIR` to point at the directory.)

### 3. Run the main experiment

```
python code/experiments/e103_flyem_mb_abstract.py --seeds 20 \
    --T_delay 50 --workers 4 --circuits antennal
```

Time: ~30 minutes with 4 worker processes.

### 4. Generate the figures

```
python code/paper_figures/fig1_stdp_failure.py
python code/paper_figures/fig2_eprop_topology.py
python code/paper_figures/fig3_cross_circuit.py
python code/paper_figures/fig4_phase_transition.py
```

### 5. Compile the manuscript (LaTeX)

Requires MiKTeX or TeX Live.

```
cd manuscript
pdflatex main.tex
bibtex   main
pdflatex main.tex
pdflatex main.tex
```

## License

- Code: MIT
- Manuscript + figures: CC-BY 4.0
- Drosophila hemibrain data: see Janelia FlyEM project terms.

## Citation

If you use this work, please cite:

> Cerni, E. (2026). The antennal lobe is the unique Drosophila
> circuit where specific topology is required for working memory.
> OSF Preprints. (DOI to be added after submission.)
