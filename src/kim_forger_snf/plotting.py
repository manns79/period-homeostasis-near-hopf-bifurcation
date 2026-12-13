"""Manuscript heatmaps and period curves with consistent typography."""

import matplotlib.patheffects as pe
from matplotlib.path import Path
from matplotlib.patches import PathPatch
import numpy as np

from .hopf import A_GENERALIZED_HOPF, A_SINGULAR, hopf_curve


def plot_hopf_iph(ax, iph, *, xlim=None, ylim=None, legend_style="global"):
    """Overlay branches with the notation of Figure 2 (global) or Figure 3 (hh)."""
    if legend_style not in ("global", "hh"):
        raise ValueError("legend_style must be 'global' or 'hh'.")
    outline = [pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()]
    hopf_segments = (
        (1e-6, A_GENERALIZED_HOPF, "--", r"Subcritical $\mathcal{H}$"),
        (A_GENERALIZED_HOPF, A_SINGULAR - 1e-6, "-", r"Supercritical $\mathcal{H}$"),
    ) if legend_style == "global" else (
        (1e-6, A_SINGULAR - 1e-6, "-", r"$\mathcal{H}$"),
    )
    for left, right, style, label in hopf_segments:
        a = np.linspace(left, right, 2000)
        kd = hopf_curve(a)
        visible = np.ones(len(a), dtype=bool)
        if xlim is not None:
            visible &= (kd >= xlim[0]) & (kd <= xlim[1])
        if ylim is not None:
            visible &= (a >= ylim[0]) & (a <= ylim[1])
        if visible.any():
            ax.plot(kd, a, color="green", linestyle=style, linewidth=2,
                    label=label, path_effects=outline, zorder=3)
    kd_g = hopf_curve(A_GENERALIZED_HOPF)
    if (legend_style == "global"
            and (xlim is None or xlim[0] <= kd_g <= xlim[1])
            and (ylim is None or ylim[0] <= A_GENERALIZED_HOPF <= ylim[1])):
        ax.plot(kd_g, A_GENERALIZED_HOPF, "g.", markersize=20,
                label=r"$\mathcal{G}$", zorder=5)
    labeled = False
    iph_lines = []
    for _, group in iph.groupby("branch", sort=True):
        group = group.sort_values("K_d")
        visible = np.ones(len(group), dtype=bool)
        if xlim is not None:
            visible &= group["K_d"].between(*xlim).to_numpy()
        if ylim is not None:
            visible &= group["A"].between(*ylim).to_numpy()
        if visible.any():
            line, = ax.plot(group["K_d"], group["A"], color="red", linewidth=2,
                           marker="." if len(group) == 1 else None,
                           label=r"$\mathcal{S}$" if not labeled else None,
                           path_effects=outline, zorder=4)
            iph_lines.append(line)
            labeled = True
    if iph.duplicated(["K_d", "A"]).any():
        # A later branch's white outline must not create a visual gap at a
        # shared simulated endpoint. Redraw the red segments above all halos.
        for line in iph_lines:
            ax.plot(line.get_xdata(), line.get_ydata(), color="red", linewidth=2, zorder=4.1)


def _edges(centers):
    """Cell edges stay inside the first and last sampled coordinates."""
    return np.r_[centers[0], (centers[:-1] + centers[1:]) / 2, centers[-1]]


def plot_observable_heatmap(
    ax, grid, iph, *, observable="period", xlim=None, ylim=None,
    cmap=None, vmin=None, vmax=None, legend_style="global",
):
    """Plot cached values without extrapolating across the Hopf boundary.

    Returns the QuadMesh (usable for a colorbar). Colors default to the range
    of successful samples in the visible window; pass vmin/vmax for a shared
    scale across views. Failed cells remain transparent. The red overlay is
    always period homeostasis, including on the amplitude figure. Use
    legend_style="hh" for Figure 3's legend; the default matches Figure 2.
    """
    if observable not in ("period", "amplitude_M"):
        raise ValueError("observable must be 'period' or 'amplitude_M'.")
    groups = [g.sort_values("A_index") for _, g in grid.groupby("slice_index", sort=True)]
    if len(groups) < 2 or len(groups[0]) < 3:
        raise ValueError("A heatmap requires at least two K_d slices and three A samples.")
    indices = np.array([g["slice_index"].iloc[0] for g in groups])
    n = len(groups[0])
    if np.any(np.diff(indices) != 1) or any(not np.array_equal(g["A_index"], np.arange(n)) for g in groups):
        raise ValueError("Plot a complete rectangular index grid; retain failed rows with NaN values.")
    kds = np.array([g["K_d"].iloc[0] for g in groups])
    a = np.array([g["A"].to_numpy() for g in groups])
    if np.any(np.diff(kds) <= 0) or not np.all(np.isfinite(a)) or np.any(np.diff(a, axis=1) <= 0):
        raise ValueError("Grid coordinates must be finite and strictly increasing.")
    values = np.array([g[observable].to_numpy(float) for g in groups])
    valid = np.array([g["status"].to_numpy() == "ok" for g in groups]) & np.isfinite(values)
    values = np.ma.array(values, mask=~valid)

    kd_edges = _edges(kds)
    s_edges = _edges(np.linspace(0, 1, n))
    lower = np.interp(kd_edges, kds, a[:, 0])
    upper = np.interp(kd_edges, kds, a[:, -1])
    x = np.broadcast_to(kd_edges[:, None], (len(kd_edges), n + 1))
    y = lower[:, None] + (upper - lower)[:, None] * s_edges

    visible = valid.copy()
    if xlim is not None:
        visible &= (kds[:, None] >= xlim[0]) & (kds[:, None] <= xlim[1])
    if ylim is not None:
        visible &= (a >= ylim[0]) & (a <= ylim[1])
    if visible.any():
        if vmin is None:
            vmin = float(values.data[visible].min())
        if vmax is None:
            vmax = float(values.data[visible].max())
    mesh = ax.pcolormesh(
        x, y, values, shading="flat", rasterized=True,
        cmap=cmap or ("magma" if observable == "period" else "cividis"),
        vmin=vmin, vmax=vmax, zorder=1,
    )
    # Linear cell edges can otherwise cut across the curved analytical boundary.
    a_boundary = np.linspace(1e-6, A_SINGULAR - 1e-6, 6000)
    boundary = np.column_stack([np.maximum(0, hopf_curve(a_boundary)), a_boundary])
    vertices = np.vstack([[0, 0], boundary, [0, A_SINGULAR], [0, 0]])
    mesh.set_clip_path(PathPatch(Path(vertices), transform=ax.transData))
    plot_hopf_iph(ax, iph, xlim=xlim, ylim=ylim, legend_style=legend_style)
    ax.set(xlabel=r"$K_d$", ylabel=r"$A$")
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    if legend_style == "hh":
        # Keep Figure 3's input ticks compact: 8.00–10.00 with a 1e-2 multiplier.
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, -2), useOffset=False)
    ax.legend(loc="best", fontsize=20)
    return mesh


def style_heatmap_axes(ax, colorbar):
    """Apply the axis/colorbar typography without changing legends."""
    ax.xaxis.label.set_size(24)
    ax.yaxis.label.set_size(24)
    ax.tick_params(axis="both", labelsize=20)
    ax.xaxis.get_offset_text().set_size(20)
    ax.yaxis.get_offset_text().set_size(20)
    colorbar.set_label(colorbar.ax.get_ylabel(), fontsize=24, labelpad=14)
    colorbar.ax.tick_params(labelsize=20)
    colorbar.ax.yaxis.get_offset_text().set_size(20)


def plot_period_input_output(ax, A_grid, period, K_d, *, xlim=None, ylim=None):
    """Draw one Figure 5 panel using the manuscript typography."""
    ax.plot(A_grid, period, "r-", linewidth=2)
    ax.set_xlabel(r"$A$", fontsize=24)
    ax.set_ylabel("Period", fontsize=24)
    ax.tick_params(axis="both", labelsize=20)
    ax.xaxis.get_offset_text().set_size(20)
    ax.yaxis.get_offset_text().set_size(20)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    exponent = int(np.floor(np.log10(K_d)))
    coefficient = f"{K_d / 10.0**exponent:.10g}"
    kd_label = rf"10^{{{exponent}}}"
    if coefficient != "1":
        kd_label = rf"{coefficient} \times {kd_label}"
    ax.set_title("Period Input-Output Function\n" + rf"$K_d = {kd_label}$",
                 fontsize=26, pad=12)


def style_figure2(ax, colorbar):
    """Apply the submission's Figure 2 typography and comparison markers.

    Marker convention for the analogous model figures: a cyan star denotes
    the published reference point; a cyan diamond denotes our comparison.
    Coordinates use the rounded values stated in the manuscript caption.
    """
    style_heatmap_axes(ax, colorbar)
    ax.legend(loc="upper right", fontsize=18, labelspacing=0.25, framealpha=0.95)

    for a, marker, size, label, offset in (
        (0.0659, "*", 300, r"$(10^{-5},\,0.0659)$", (18, 0)),
        (0.1189, "D", 140, r"$(10^{-5},\,0.1189)$", (18, 32)),
    ):
        ax.scatter([1e-5], [a], marker=marker, s=size, c="#00cbe8",
                   edgecolors="black", linewidths=1.1, zorder=7,
                   label="_nolegend_")
        ax.annotate(
            label, xy=(1e-5, a), xytext=offset, textcoords="offset points",
            ha="left", va="center", fontsize=17, color="black",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="none", alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="black", linewidth=0.9,
                            shrinkA=3, shrinkB=10,
                            path_effects=[pe.Stroke(linewidth=2.5, foreground="white"),
                                          pe.Normal()]),
            zorder=8,
        )
