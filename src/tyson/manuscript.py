"""Manuscript Figure 6: render bundled results or recompute plotted numerical data.

Regeneration uses supplied sampling coordinates and IPH initial guesses, never
supplied periods, amplitudes, derivatives, or Hopf coefficients as results.
All numerical calls use the original manuscript km=0.1 and jp=0.05.
"""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.lines import Line2D
from matplotlib.path import Path as PlotPath
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd

from tyson.global_cycles import hopf_bounds
from tyson.model import Parameters


POINTS = {
    # Section 2.3, page 22: author's example on the upper IPH curve.
    "small": dict(vp=0.05, k1=4.0715, role="comparison", marker="D", size=140,
                  label=r"$(0.05,\,4.0715)$", offset=(-125, 42)),
    # Published operating point, also recorded in the extended figure metadata.
    "large": dict(vp=0.5, k1=10.0, role="reference", marker="*", size=300,
                  label=r"$(0.5,\,10)$", offset=(-75, 36)),
}


PARAMETERS = Parameters(km=0.1, jp=0.05)
DATA = Path(__file__).resolve().parents[2] / "data/tyson_manuscript"


def load_dataset(directory=DATA, window="small"):
    """Load a window and verify the original CSV checksums."""
    if window not in ("small", "large"):
        raise ValueError("window must be small or large")
    directory = Path(directory) / window
    settings = json.loads((directory / "figure_settings.json").read_text())
    if Parameters(**settings["parameters"]) != PARAMETERS:
        raise ValueError("Expected the manuscript parameters (km=.1, jp=.05).")
    frames = {}
    for name in ("oscillation_grid", "hopf_curve", "iph_curves"):
        path = directory / f"{name}.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != settings["data_hashes"][path.name]:
            raise ValueError(f"Saved figure data checksum mismatch: {path}")
        frames[name] = pd.read_csv(path)
    grid = frames["oscillation_grid"]
    if not grid.status.eq("ok").all() or grid.duplicated(["vp", "index"]).any():
        raise ValueError("Expected the original complete, successful grid.")
    return frames, settings


def mesh_coordinates(grid, parameters):
    vps = np.sort(grid.vp.unique())
    fractions = np.sort(grid.fraction.unique())
    if len(grid) != len(vps) * len(fractions):
        raise ValueError("Grid is not rectangular in the saved sampling coordinates.")
    xedges = np.r_[vps[0], (vps[:-1] + vps[1:]) / 2, vps[-1]]
    fedges = np.r_[fractions[0], (fractions[:-1] + fractions[1:]) / 2, fractions[-1]]
    bounds = np.array([[h["k1"] for h in hopf_bounds(float(vp), parameters)]
                       for vp in xedges])
    x = np.broadcast_to(xedges[:, None], (len(xedges), len(fedges)))
    y = bounds[:, 0, None] + np.diff(bounds, axis=1) * fedges
    return vps, x, y


def annotate_parameter_point(ax, point):
    """Use Figure 2's marker and coordinate-label styling, with local offsets."""
    ax.scatter([point["vp"]], [point["k1"]], marker=point["marker"],
               s=point["size"], c="#00cbe8", edgecolors="black", linewidths=1.1,
               zorder=7, label="_nolegend_")
    ax.annotate(
        point["label"], xy=(point["vp"], point["k1"]), xytext=point["offset"],
        textcoords="offset points", ha="left", va="center", fontsize=17,
        color="black", zorder=8,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.95),
        arrowprops=dict(arrowstyle="-", color="black", linewidth=0.9,
                        shrinkA=3, shrinkB=10,
                        path_effects=[effects.Stroke(linewidth=2.5, foreground="white"),
                                      effects.Normal()]),
    )


def plot_panel(frames, settings, window, observable):
    grid, hopf, iph = (frames[name] for name in
                      ("oscillation_grid", "hopf_curve", "iph_curves"))
    vps, x, y = mesh_coordinates(grid, Parameters(**settings["parameters"]))
    values = grid.pivot(index="vp", columns="index", values=observable).reindex(vps).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Expected finite saved observables throughout the grid.")
    cmap, label = (("magma", "Period (hours)") if observable == "period" else
                   ("cividis", r"Peak-to-peak amplitude of $M$"))
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    vmin, vmax = settings["color_ranges"][observable]
    mesh = ax.pcolormesh(x, y, values, cmap=cmap, vmin=vmin, vmax=vmax,
                         rasterized=True, shading="flat")
    polygon = hopf[["vp", "k1"]].to_numpy()
    polygon = np.vstack([polygon, polygon[0]])
    codes = np.r_[PlotPath.MOVETO, np.repeat(PlotPath.LINETO, len(polygon) - 2), PlotPath.CLOSEPOLY]
    mesh.set_clip_path(PathPatch(PlotPath(polygon, codes), transform=ax.transData))
    # Supplied coefficients must be negative; regeneration recomputes them.
    # Match Figure 2's solid-green convention for supercritical Hopf bifurcations.
    if not np.isfinite(hopf.lyapunov1).all() or not hopf.lyapunov1.lt(0).all():
        raise ValueError("The supercritical label requires negative Hopf coefficients.")
    hopf_line, = ax.plot(
        hopf.vp, hopf.k1, color="#14943b", linestyle="-", linewidth=3.5, zorder=4,
        path_effects=[effects.Stroke(linewidth=5.5, foreground="white"), effects.Normal()],
    )
    hopf_line.set_gid("hopf")
    for branch, points in iph.groupby("branch"):
        if window == "large" and branch == "hopf_connected":
            continue
        points = points.sort_values("vp")
        line, = ax.plot(
            points.vp, points.k1, color="#dd2020", linewidth=1.8, zorder=5,
            path_effects=[effects.Stroke(linewidth=3.0, foreground="white"), effects.Normal()],
        )
        line.set_gid(branch)
    ax.set(xlim=settings["domain"]["vp"], ylim=settings["domain"]["k1"],
           xlabel=r"$v_p$", ylabel=r"$k_1$")
    ax.legend(handles=[
        Line2D([], [], color="#14943b", linestyle="-", linewidth=2.6,
               label=r"Supercritical $\mathcal{H}$"),
        Line2D([], [], color="#dd2020", linewidth=2.1, label=r"$\mathcal{S}$"),
    ], loc="upper left", fontsize=18, labelspacing=0.25, framealpha=0.95)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.025, label=label)
    ax.xaxis.label.set_size(24)
    ax.yaxis.label.set_size(24)
    ax.tick_params(axis="both", labelsize=20)
    ax.xaxis.get_offset_text().set_size(20)
    ax.yaxis.get_offset_text().set_size(20)
    colorbar.set_label(label, fontsize=24, labelpad=14)
    colorbar.ax.tick_params(labelsize=20)
    colorbar.ax.yaxis.get_offset_text().set_size(20)
    annotate_parameter_point(ax, POINTS[window])
    return fig, ax, mesh


def render(directory=DATA, output=None, dpi=300):
    """Return four figures (a–d); optionally save PNGs to output."""
    datasets = {w: load_dataset(directory, w) for w in ("small", "large")}
    figures = []
    if output is not None:
        Path(output).mkdir(parents=True, exist_ok=True)
    for panel, window, observable in [("a", "small", "period"),
                                      ("b", "large", "period"),
                                      ("c", "small", "amplitude_M"),
                                      ("d", "large", "amplitude_M")]:
        fig, _, _ = plot_panel(*datasets[window], window, observable)
        if output is not None:
            fig.savefig(Path(output) / f"figure6{panel}.png", dpi=dpi)
        figures.append(fig)
    return figures


def regenerate_slice(vp, fractions, tol=1e-7):
    """Recompute a full grid slice by periodic BVP continuation."""
    from .global_cycles import continue_cycle, seed_cycle

    low, high = hopf_bounds(float(vp), PARAMETERS)
    ks = low["k1"] + np.asarray(fractions) * (high["k1"] - low["k1"])
    mid = len(ks) // 2
    center = seed_cycle(vp, ks[mid], PARAMETERS, tol)
    records = {}
    for indices in ([mid], range(mid-1, -1, -1), range(len(ks)-1, mid, -1)):
        seed = center if indices[0] != len(ks)-1 else seed_cycle(vp, ks[-1], PARAMETERS, tol)
        for index in indices:
            try:
                orbit = seed if index == mid else continue_cycle(seed, vp, ks[index], PARAMETERS, tol)
            except RuntimeError:
                orbit = seed_cycle(vp, ks[index], PARAMETERS, tol)
            record = orbit.record(PARAMETERS)
            if record["log_floquet_multiplier"] >= 0:
                raise RuntimeError(f"Nonattracting cycle at {vp=}, {index=}")
            records[index] = dict(record, fraction=float(fractions[index]), index=index, status="ok")
            seed = orbit
    return [records[i] for i in range(len(ks))]


def regenerate_iph(vp, guess, branch):
    """Correct an IPH initial guess using the differentiated periodic BVP."""
    from scipy.optimize import root_scalar
    from .global_cycles import audit_return, continue_cycle, seed_cycle, sensitivity

    # Large relaxation cycles can reach the collocation residual floor at 1e-9.
    # Keep the small-cycle tolerance tight and independently audit all roots.
    tolerance = 1e-9 if vp <= .11 else 1e-8
    cache = {}

    def derivative(k):
        if k not in cache:
            if cache:
                seed = min(cache.values(), key=lambda pair: abs(pair[1].k1-k))[1]
                orbit = continue_cycle(seed, vp, k, PARAMETERS, tolerance)
            else:
                orbit = seed_cycle(vp, k, PARAMETERS, tolerance)
            cache[k] = (sensitivity(orbit, PARAMETERS, 1e-7), orbit)
        return cache[k][0]

    low, high = hopf_bounds(vp, PARAMETERS)
    step = min(1e-5, .05*(guess-low["k1"]), .05*(high["k1"]-guess))
    if step <= 0:
        raise ValueError("IPH seed must lie inside the Hopf bounds")
    solution = root_scalar(derivative, x0=guess, x1=guess+step,
                           method="secant", xtol=1e-12, maxiter=30)
    k = solution.root
    if not solution.converged or abs(derivative(k)) > 2e-5:
        raise RuntimeError(f"IPH correction failed at {vp=}, {branch=}")
    h = min(1e-4, .1*(k-low["k1"]), .1*(high["k1"]-k))
    curvature = (derivative(k+h)-derivative(k-h))/(2*h)
    if (curvature > 0) != (branch == "interior_minimum"):
        raise RuntimeError(f"IPH correction reached the wrong branch: {branch}")
    orbit = cache[k][1]
    return dict(orbit.record(PARAMETERS), derivative_k1=derivative(k),
                curvature_k1=curvature, branch=branch, bvp_tolerance=tolerance,
                **audit_return(orbit, PARAMETERS))


def regenerate(output, template=DATA, progress=print, workers=4):
    """Recompute both windows, including all plotted IPH branches and their endpoints.

    Templates specify mesh coordinates and continuation initial guesses only.
    No cached numerical outputs are reused. Shared small/large points are solved
    once per invocation. Output must be a fresh directory, preserving originals.
    This calculation can take many minutes; failures raise immediately.
    """
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import asdict
    from .hopf import coefficients
    from scipy.optimize import brentq, root
    from .global_cycles import continue_cycle, sensitivity
    from .global_cycles import seed_cycle, audit_return

    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh regeneration directory")
    templates = {w: load_dataset(template, w) for w in ("small", "large")}
    output.mkdir(parents=True)
    # Locate the boundary zero using the supplied Hopf endpoint as a bracket seed.
    source = templates["small"][0]["iph_curves"]
    boundary = source.loc[source.vp.idxmin()]
    x = brentq(lambda x: coefficients(x, PARAMETERS)["frequency_k1"],
               .99*boundary.protein, 1.01*boundary.protein, xtol=1e-14)
    meeting = coefficients(x, PARAMETERS)

    def fold_equations(z):
        vp, k = z[0]*.1, z[1]
        orbit = seed_cycle(vp, k, PARAMETERS, 1e-9)
        h = 2e-4
        left = sensitivity(continue_cycle(orbit, vp, k-h, PARAMETERS, 1e-9), PARAMETERS, 1e-7)
        right = sensitivity(continue_cycle(orbit, vp, k+h, PARAMETERS, 1e-9), PARAMETERS, 1e-7)
        return [sensitivity(orbit, PARAMETERS, 1e-7), (right-left)/(2*h)]

    fold_seed = source[source.endpoint == "interior_pair"].iloc[0]
    solution = root(fold_equations, [fold_seed.vp/.1, fold_seed.k1],
                    tol=1e-8, options={"eps": 1e-8})
    if not solution.success or np.max(np.abs(fold_equations(solution.x))) > 2e-5:
        raise RuntimeError("Interior IPH endpoint did not converge")
    orbit = seed_cycle(solution.x[0]*.1, solution.x[1], PARAMETERS, 1e-9)
    fold = dict(orbit.record(PARAMETERS), endpoint="interior_pair", **audit_return(orbit, PARAMETERS))
    grids, roots = {}, {}
    for window, (frames, saved) in templates.items():
        folder = output / window
        folder.mkdir()
        grid_rows, iph_rows = [], []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {}
            for vp, group in frames["oscillation_grid"].groupby("vp", sort=True):
                fs = group.sort_values("index").fraction.to_numpy()
                key = (float(vp), tuple(fs))
                if key not in grids:
                    jobs[key] = pool.submit(regenerate_slice, float(vp), fs)
            for key, job in jobs.items():
                grids[key] = job.result()
                progress(f"Grid vp={key[0]:.8f}: {len(key[1])} cycles")
        for vp, group in frames["oscillation_grid"].groupby("vp", sort=True):
            key = (float(vp), tuple(group.sort_values("index").fraction))
            grid_rows.extend(grids[key])
        for row in frames["iph_curves"].to_dict("records"):
            vp, branch = float(row["vp"]), row["branch"]
            if window == "large" and branch == "hopf_connected":
                continue  # This branch is omitted by the manuscript large panels.
            if row.get("endpoint") == "interior_pair":
                record = dict(fold, branch=branch)
            elif abs(vp-saved["hopf_siph"]["vp"]) < 1e-12:
                record = dict(meeting, branch=branch)
            else:
                key = (vp, branch)
                if key not in roots:
                    roots[key] = regenerate_iph(vp, float(row["k1"]), branch)
                    progress(f"IPH vp={vp:.8f}: {branch}")
                record = roots[key]
            iph_rows.append(record)
        generated = {
            "oscillation_grid": pd.DataFrame(grid_rows),
            "iph_curves": pd.DataFrame(iph_rows),
            "hopf_curve": pd.DataFrame([coefficients(float(x), PARAMETERS)
                                         for x in frames["hopf_curve"].protein]),
        }
        hashes = {}
        for name, frame in generated.items():
            path = folder / f"{name}.csv"
            frame.to_csv(path, index=False, float_format="%.16g")
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        # Retain manuscript color limits to make numerical comparisons visible.
        settings = {key: saved[key] for key in
                    ("domain", "color_ranges", "period_units", "amplitude")
                    if key in saved}
        settings.update(parameters=asdict(PARAMETERS), data_hashes=hashes,
                        grid_slices=generated["oscillation_grid"].vp.nunique(),
                        grid_orbits=len(grid_rows), grid_bvp_tolerance=1e-7,
                        hopf_siph={k: meeting[k] for k in ("vp", "k1")},
                        regeneration="Fresh BVP solutions; supplied coordinates and IPH initial guesses.",
                        omitted_branches=["hopf_connected"] if window == "large" else [])
        if window == "large":
            orbit = seed_cycle(.5, 10., PARAMETERS, 1e-9)
            settings["operating_point"] = dict(orbit.record(PARAMETERS), **audit_return(orbit, PARAMETERS))
        (folder / "figure_settings.json").write_text(json.dumps(settings, indent=2)+"\n")
        load_dataset(output, window)
    return output
