# Data and code for *Period Homeostasis Near Hopf Bifurcation*

Python notebooks, source code, and computed data supporting the manuscript by
Steve Manns, Janet Best, and Martin Golubitsky. The notebooks reproduce Figures
1–6 and the numerical comparison in Table 5, using the Kim–Forger SNF and
Tyson–Hong–Thron–Novak models.

## Installation

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
jupyter lab
```

On Windows, activate with `.venv\Scripts\activate` instead. Select the Python
kernel from this environment, open a notebook below, and run all cells in order.
Paths work when the kernel starts in either the repository root or `notebooks/`.

## Reproducing the manuscript

| Figure | Notebook in `notebooks/` | Files written to `outputs/` |
| --- | --- | --- |
| 1: normal-form example | `figure1_normal_form.ipynb` | `figure1a.png`, `figure1b.png` |
| 2: Kim–Forger parameter plane | `figure2_parameter_space.ipynb` | `figure2a.png`, `figure2b.png` |
| 3: HH graph | `figure3_hh_graphs.ipynb` | `figure3a.png`, `figure3b.png` |
| 4: rhythm comparison; Table 5 | `figure4_trajectories.ipynb` | `figure4a.png`, `figure4b.png`, `table5.csv` |
| 5: six period input-output curves | `figure5_period_input_output.ipynb` | `figure5a.png`–`figure5f.png` |
| 6: Tyson parameter plane | `figure6_tyson_parameter_space.ipynb` | `figure6a.png`–`figure6d.png` |

The notebooks are independent in their default mode. Figures 2, 3, and 6 use
supplied computed data, so plotting takes seconds. Figures 4 and 5 integrate
the equations again; Figure 5 is the slowest default notebook and takes several
minutes (about eight minutes in our check), depending on hardware.

To recompute the heatmap data, set `REGENERATE = True` in Figure 2 or Figure 6.
These calculations are substantially slower than plotting and save separate
recomputed data, leaving the supplied manuscript data intact. Figure 2 also
recomputes the IPH curves and their lower-branch merger. Figure 5 uses the supplied refined chair
point, which can be recomputed through Figure 2. 

## Numerical methods and files

`src/kim_forger_snf/` contains the Kim–Forger equations, analytical Hopf curve,
period and amplitude measurements, IPH detection, local branch continuation,
and plotting functions.

`src/tyson/` contains the Tyson equations, Hopf calculations, periodic-orbit
collocation and continuation, period sensitivities, and Figure 6 workflow.

`data/` contains the supplied Kim–Forger grid, IPH curves, chair-point results,
and numerical settings. `data/tyson_manuscript/` contains the two Figure 6
datasets and their settings. All datasets are computed from the models; no
external dataset or manuscript PDF is needed to run the notebooks.
`outputs/` contains the generated manuscript panels and Table 5.


Focused numerical checks can be run with:

```bash
python -m unittest discover -s tests -v
```

The notebooks were checked with Python 3.12, NumPy 2.5.1, SciPy 1.18.0,
Matplotlib 3.11.1, and pandas 3.0.5. Small numerical or rendering differences
may occur with other versions.

## Citation

Steve Manns, Janet Best, and Martin Golubitsky, *Period Homeostasis Near Hopf
Bifurcation*, manuscript in preparation.

The revised manuscript version of the code is `0.3.0`; the existing `v0.2.0`
release belongs to the initial submission. The repository's Zenodo concept
DOI is [10.5281/zenodo.21613689](https://doi.org/10.5281/zenodo.21613689).
The earlier `v0.1.0` archive is
[10.5281/zenodo.21613690](https://doi.org/10.5281/zenodo.21613690).
The version-specific DOI for the revised manuscript release is pending.
