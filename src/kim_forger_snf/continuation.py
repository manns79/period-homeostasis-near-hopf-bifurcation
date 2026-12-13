"""Continue the lower IPH pair using new model simulations.

The continued quantity is the original Figure 4 period estimator. Parameterize
the IPH curve by A and solve T_A(A, K_d)=0 for K_d, so the calculation can reach
the turning point in K_d. Locate the merger by solving T_A=T_AA=0. All period
values in the derivative stencils come from ODE integrations, not a fit to the
previous branch coordinates.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, root

from .iph import find_iph_points_from_curve
from .period import PeriodSettings, compute_period


class PeriodSamples:
    """Memoize ODE evaluations and retain a reproducible simulation record."""

    def __init__(self, settings=None, run="primary"):
        self.settings = settings or PeriodSettings()
        self.run = run
        self.values = {}

    def __call__(self, kd, a):
        key = (float(kd), float(a))
        if key not in self.values:
            self.values[key] = compute_period(*key, self.settings)
        return self.values[key]

    def records(self):
        return [dict(run=self.run, K_d=kd, A=a, period=value)
                for (kd, a), value in self.values.items()]


def period_derivatives(period, kd, a, h=1e-4):
    """Five-point estimates of T_A and T_AA from simulated periods."""
    values = np.array([period(kd, a + j * h) for j in (-2, -1, 0, 1, 2)])
    first = (values[0] - 8 * values[1] + 8 * values[3] - values[4]) / (12 * h)
    second = (-values[0] + 16 * values[1] - 30 * values[2] + 16 * values[3] - values[4]) / (12 * h**2)
    return float(first), float(second)


def locate_iph_fold(period, kd_guess, a_guess, *, h=1e-4):
    """Solve the two fold conditions in scaled parameter coordinates.

    """
    def equations(z):
        kd, a = kd_guess + 1e-6 * z[0], a_guess + 1e-3 * z[1]
        first, second = period_derivatives(period, kd, a, h)
        return [first, 1e-3 * second]

    result = root(equations, [0.0, 0.0], options={"eps": 1e-4, "xtol": 1e-5, "maxfev": 100})
    kd, a = float(kd_guess + 1e-6 * result.x[0]), float(a_guess + 1e-3 * result.x[1])
    first, second = period_derivatives(period, kd, a, h)
    if not np.all(np.isfinite([kd, a, first, second])) or abs(first) > 1e-5 or abs(second) > 0.03:
        raise RuntimeError(f"Could not resolve an IPH fold: {result.message}; residuals={first}, {second}.")
    return dict(K_d=kd, A=a, period=float(period(kd, a)), derivative_A=first, derivative_AA=second)


def _trace_point(task):
    branch, a, kd_bounds, h, settings = task
    samples = PeriodSamples(settings)
    kd = brentq(lambda k: period_derivatives(samples, k, a, h)[0], *kd_bounds, xtol=1e-12)
    first, second = period_derivatives(samples, kd, a, h)
    if abs(first) > 1e-5:
        raise RuntimeError("Continuation point failed the period derivative residual check.")
    row = dict(branch=branch, K_d=kd, A=a, period=samples(kd, a),
               derivative_A=first, derivative_AA=second, point_type="stationary_point")
    return row, samples.records()


def _sample_validation_point(task):
    kd, a, settings = task
    return dict(run="fold_slices", K_d=kd, A=a, period=compute_period(kd, a, settings))


def continue_lower_iph(original, *, workers=1, points_per_arm=25, h=1e-4, progress=None):
    """Simulate the extension of original branches 1 and 3 and verify the fold.

    Returns (continued_points, raw_period_samples, metadata). Each arm contains
    a copy of the SAME simulation-based fold point. No straight bridge or
    extrapolated branch endpoint is inserted. Original points are unchanged.
    """
    if workers < 1 or points_per_arm < 4 or not np.isfinite(h) or h <= 0:
        raise ValueError("Require workers >= 1, points_per_arm >= 4, and h > 0.")
    settings = PeriodSettings()
    ends = original[original.branch.isin([1, 3])].sort_values("K_d").groupby("branch").tail(1)
    if len(ends) != 2 or np.ptp(ends.K_d) > 1e-15:
        raise ValueError("Expected the two lower branches to end on the same K_d slice.")
    ends = ends.sort_values("A")
    start = float(ends.K_d.iloc[0])
    kd_bounds = (start, start + 5e-6)
    a_bounds = (float(ends.A.min() - 5e-4), float(ends.A.max() + 5e-4))
    samples = PeriodSamples(settings)
    fold = locate_iph_fold(samples, start + 1.5e-6, float(ends.A.mean()), h=h)
    if not start < fold["K_d"] < kd_bounds[1] or not a_bounds[0] < fold["A"] < a_bounds[1]:
        raise RuntimeError("Fold search left the local continuation region.")
    if progress:
        progress(f"Fold estimate: K_d={fold['K_d']:.12g}, A={fold['A']:.12g}")

    # At the last original slice, refine the seed extrema using actual periods.
    left = brentq(lambda a: period_derivatives(samples, start, a, h)[0], a_bounds[0], fold["A"], xtol=1e-9)
    right = brentq(lambda a: period_derivatives(samples, start, a, h)[0], fold["A"], a_bounds[1], xtol=1e-9)
    tasks = []
    for branch, endpoint in [(int(ends.branch.iloc[0]), left), (int(ends.branch.iloc[1]), right)]:
        for a in np.linspace(endpoint, fold["A"], points_per_arm)[1:-1]:
            tasks.append((branch, float(a), kd_bounds, h, settings))

    rows, raw = [], samples.records()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, records in pool.map(_trace_point, tasks):
            rows.append(row)
            raw.extend(records)
        # Direct local period curves test the two-extrema / no-extrema transition.
        delta_kd = 2e-8
        a_grid = np.linspace(fold["A"] - 0.0012, fold["A"] + 0.0012, 161)
        checks = []
        for kd in (fold["K_d"] - delta_kd, fold["K_d"] + delta_kd):
            curve = list(pool.map(_sample_validation_point, [(kd, float(a), settings) for a in a_grid]))
            raw.extend(curve)
            points = find_iph_points_from_curve(kd, a_grid, np.array([p["period"] for p in curve]))
            checks.append(dict(K_d=kd, n_A=len(a_grid), A_bounds=[float(a_grid[0]), float(a_grid[-1])],
                               iph_count=len(points), iph_A=[p.A for p in points]))
    if [c["iph_count"] for c in checks] != [2, 0]:
        raise RuntimeError(f"Local simulations did not verify a two-to-zero IPH merger: {checks}")

    validations = []
    for name, check_settings in (
        ("half_step", settings),
        ("tight_solver", replace(settings, rtol=1e-11, atol=1e-13, max_step=0.005)),
    ):
        check_samples = PeriodSamples(check_settings, name)
        check_fold = locate_iph_fold(check_samples, fold["K_d"], fold["A"], h=h / 2)
        raw.extend(check_samples.records())
        delta_a = abs(check_fold["A"] - fold["A"])
        delta_k = abs(check_fold["K_d"] - fold["K_d"])
        if delta_a > 2e-6 or delta_k > 2e-9:
            raise RuntimeError(f"Fold estimate is not stable under {name}: delta A={delta_a}, delta K_d={delta_k}.")
        validations.append(dict(run=name, derivative_step=h / 2, settings=asdict(check_settings),
                                fold=check_fold, delta_A=delta_a, delta_K_d=delta_k))
        if progress:
            progress(f"{name}: delta A={delta_a:.3g}, delta K_d={delta_k:.3g}")

    for branch in (1, 3):
        rows.append(dict(branch=branch, **fold, point_type="fold"))
    continued = pd.DataFrame(rows).sort_values(["branch", "K_d"]).reset_index(drop=True)
    if not (continued.K_d > start).all():
        raise RuntimeError("Continuation did not stay beyond the last original slice.")
    package = Path(__file__).parent
    metadata = dict(
        schema_version=1, measurement_method="figure4_fixed_transient",
        method="A-parameterized root solves of T_A=0; common endpoint solves T_A=T_AA=0",
        derivative_method="five-point centered finite differences of simulated periods",
        derivative_step=h, points_per_arm=points_per_arm, settings=asdict(settings),
        start_K_d=start, K_d_bracket=list(kd_bounds), A_search_bounds=list(a_bounds),
        refined_seed_A=[left, right], fold=fold, validation_slices=checks,
        refinement_checks=validations,
        source_sha256={name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                       for name in ("model.py", "period.py", "continuation.py")},
    )
    return continued, pd.DataFrame(raw).drop_duplicates(["run", "K_d", "A"]), metadata


def add_lower_iph_continuation(original, continued):
    """Add a verified local extension to the global overlays only."""
    required = {"branch", "K_d", "A", "period", "point_type"}
    if not required.issubset(continued.columns) or set(continued.branch) != {1, 3}:
        raise ValueError("Expected simulation-based continuation of lower branches 1 and 3.")
    folds = continued[continued.point_type == "fold"]
    if len(folds) != 2 or set(folds.branch) != {1, 3} or not np.allclose(
        folds[["K_d", "A", "period"]].iloc[0], folds[["K_d", "A", "period"]].iloc[1], rtol=0, atol=1e-14,
    ):
        raise ValueError("The continuation arms must share one verified fold point.")
    for branch, group in continued.groupby("branch"):
        if not (group.K_d > original.loc[original.branch == branch, "K_d"].max()).all():
            raise ValueError("Continuation may only extend, not replace, original branch points.")
    return pd.concat([original, continued[list(original.columns)]], ignore_index=True).sort_values(["branch", "K_d"])


def save_lower_iph_continuation(original_path, destination, *, workers=1, progress=print):
    """Generate the continuation CSV, supporting simulation table, and metadata."""
    original_path, destination = Path(original_path), Path(destination)
    points, samples, metadata = continue_lower_iph(pd.read_csv(original_path), workers=workers, progress=progress)
    metadata["original_iph_sha256"] = hashlib.sha256(original_path.read_bytes()).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    points.to_csv(destination, index=False)
    samples.to_csv(destination.with_name(destination.stem + "_samples.csv"), index=False)
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return points, metadata
