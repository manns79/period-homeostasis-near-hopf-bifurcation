# Figure 6 data

`small/` covers the manuscript window `0 ≤ vp ≤ .06`, `0 ≤ k1 ≤ 6`;
`large/` covers `0 ≤ vp ≤ .6`, `0 ≤ k1 ≤ 60`.
Each directory contains:

- `oscillation_grid.csv`: sampled `vp`, `k1`, normalized slice `fraction` and
  `index`, period, peak-to-peak amplitudes, extrema, and solver diagnostics.
- `hopf_curve.csv`: Hopf coordinates, equilibrium values, frequency, and
  normal-form coefficients, including the first Lyapunov coefficient.
- `iph_curves.csv`: IPH coordinates, branch labels, periods,
  amplitudes, derivatives, and available endpoint/validation diagnostics.
- `figure_settings.json`: parameters, domains, color limits, and CSV SHA-256 hashes.

Fixed parameters: `vm=1, km=.1, k2=.03, k3=.1, ke=200, pc=.1, jp=.05`.
The Figure 6 notebook verifies and renders supplied data by default.
Set `REGENERATE=True` to recompute into a fresh `data/tyson_manuscript/regenerated/`.
Regeneration uses supplied sampling coordinates and IPH initial guesses;
all plotted numerical observables are solved anew. Allow several minutes.
The large panels omit the upper IPH branch, which is not regenerated there.


