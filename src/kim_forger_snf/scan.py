"""Resumable parameter scans shared by the period and amplitude heatmaps."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .hopf import periodic_interval
from .iph import find_iph_points_from_curve
from .observables import CycleObservables, ObservableSettings, compute_observables


DEFAULT_K_D_VALUES = tuple(np.arange(1e-6, 2.65e-4 + 5e-6, 5e-6))
GRID_COLUMNS = ["slice_index", "A_index", "K_d", "A"] + [f.name for f in fields(CycleObservables)]
IPH_COLUMNS = ["branch", "slice_index", "K_d", "A", "period"]


def _atomic_write(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _compute_point(args):
    kd, a, settings = args
    return asdict(compute_observables(kd, a, settings))


def load_observable_grid(cache_path: str | Path) -> pd.DataFrame:
    """Load a complete cached scan for plotting, using its recorded grid size.
    
    """
    path = Path(cache_path)
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata.get("schema_version") != 2 or metadata.get("measurement_method") != "figure4_fixed_transient":
        raise ValueError("Expected a Figure 4 fixed-transient cache; regenerate the heatmap data.")
    grid = pd.read_csv(path)
    n_kd, n_a = len(metadata["K_d_values"]), metadata["n_A"]
    expected = pd.MultiIndex.from_product([range(n_kd), range(n_a)])
    if list(grid.columns) != GRID_COLUMNS:
        raise ValueError("Unexpected observable-cache columns.")
    actual = pd.MultiIndex.from_frame(grid[["slice_index", "A_index"]])
    if len(actual) != len(expected) or actual.has_duplicates or len(expected.difference(actual)):
        raise ValueError("Incomplete grid cache; resume scan_observables before plotting.")
    return grid.sort_values(["slice_index", "A_index"]).reset_index(drop=True)


def scan_observables(
    K_d_values=DEFAULT_K_D_VALUES,
    *,
    n_A: int = 200,
    settings: ObservableSettings | None = None,
    margin_fraction: float = 0.005,
    margin_absolute: float = 1.0e-5,
    cache_path: str | Path | None = None,
    workers: int = 1,
    progress=None,
) -> pd.DataFrame:
    """Compute both observables per point, checkpointing each complete K_d slice.

    An existing cache is reused only when its JSON settings/source fingerprint
    match this request. Incomplete slices are recomputed on resume. Failed
    points remain in the cache with NaN observables and a status.
    Use a new cache path for different settings; caches are never silently
    overwritten. Processes (not threads) support independent LSODA solvers.
    ``progress(completed_slices, total_slices, slice_dataframe)`` is optional.
    """
    settings = settings or ObservableSettings()
    kds = np.asarray(K_d_values, dtype=float)
    if kds.ndim != 1 or len(kds) < 2 or not np.all(np.isfinite(kds)) or np.any(kds <= 0) or np.any(np.diff(kds) <= 0):
        raise ValueError("Provide at least two finite, positive, increasing K_d values.")
    if not isinstance(n_A, int) or n_A < 3 or not isinstance(workers, int) or workers < 1:
        raise ValueError("n_A must be an integer >= 3 and workers an integer >= 1.")
    if not all(np.isfinite(x) and x >= 0 for x in (margin_fraction, margin_absolute)):
        raise ValueError("Boundary margins must be finite and nonnegative.")
    if max(margin_fraction, margin_absolute) == 0:
        raise ValueError("Use a positive inward margin to avoid sampling exactly on Hopf.")
    bounds = [periodic_interval(kd, margin_fraction=margin_fraction, margin_absolute=margin_absolute) for kd in kds]
    a_grids = [np.linspace(left, right, n_A) for left, right in bounds]
    package = Path(__file__).parent
    metadata = {
        "schema_version": 2,
        "measurement_method": "figure4_fixed_transient",
        "period_definition": "first max-to-max interval after transient; last N intervals if periods_to_average > 1",
        "amplitude_definition": "max(M) - min(M) on the same selected complete cycle(s); peak-to-peak",
        "K_d_values": kds.tolist(), "n_A": n_A,
        "margin_fraction": margin_fraction, "margin_absolute": margin_absolute,
        "settings": asdict(settings),
        "source_sha256": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ("model.py", "hopf.py", "period.py", "observables.py")
        },
    }
    metadata = json.loads(json.dumps(metadata))
    cached = pd.DataFrame(columns=GRID_COLUMNS)
    path = Path(cache_path) if cache_path is not None else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            if json.loads(meta_path.read_text()) != metadata:
                raise ValueError(f"Cache settings or numerical source changed: {path}. Use a new cache path.")
        elif path.exists():
            raise ValueError(f"Missing cache metadata: {meta_path}.")
        else:
            _atomic_write(meta_path, json.dumps(metadata, indent=2) + "\n")
        if path.exists():
            cached = pd.read_csv(path)
            if list(cached.columns) != GRID_COLUMNS or cached.duplicated(["slice_index", "A_index"]).any():
                raise ValueError(f"Invalid columns or duplicate grid points in {path}.")
            if not cached["slice_index"].isin(range(len(kds))).all():
                raise ValueError(f"Unexpected slice indices in {path}.")

    slices = []
    # Avoid starting worker processes if the whole cache can be reused.
    executor = None
    try:
        for i, (kd, a_grid) in enumerate(zip(kds, a_grids)):
            group = cached[cached["slice_index"] == i].sort_values("A_index")
            complete = len(group) == n_A and np.array_equal(group["A_index"], np.arange(n_A))
            if complete:
                if not np.allclose(group["A"], a_grid, rtol=0, atol=1e-14) or not np.allclose(group["K_d"], kd, rtol=0, atol=1e-16):
                    raise ValueError(f"Cached coordinates disagree with the requested grid at slice {i}.")
            else:
                tasks = [(float(kd), float(a), settings) for a in a_grid]
                if workers > 1:
                    if executor is None:
                        executor = ProcessPoolExecutor(max_workers=workers)
                    results = list(executor.map(_compute_point, tasks))
                else:
                    results = list(map(_compute_point, tasks))
                group = pd.DataFrame([
                    dict(slice_index=i, A_index=j, K_d=kd, A=a, **result)
                    for j, (a, result) in enumerate(zip(a_grid, results))
                ], columns=GRID_COLUMNS)
                # Retain later cached slices when resuming a partially populated file.
                cached = pd.concat([cached[cached["slice_index"] != i], group], ignore_index=True)
                if path is not None:
                    _atomic_write(path, cached.sort_values(["slice_index", "A_index"]).to_csv(index=False))
            slices.append(group)
            if progress is not None:
                progress(i + 1, len(kds), group)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    return pd.concat(slices, ignore_index=True)


def iph_branches_from_grid(grid: pd.DataFrame, *, max_A_jump: float = 0.01) -> pd.DataFrame:
    """Recompute IPH for comparison with the original overlay data.

    Derivatives never bridge missing/failed points. A branch ends when
    absent from a slice; missing slices cannot be joined by a plotted line.
    """
    if not np.isfinite(max_A_jump) or max_A_jump <= 0:
        raise ValueError("max_A_jump must be positive.")
    assigned, active = [], {}
    next_branch = 1
    previous_slice = None
    for slice_index, group in grid.groupby("slice_index", sort=True):
        if previous_slice is not None and slice_index != previous_slice + 1:
            active = {}
        group = group.sort_values("A_index")
        a = group["A"].to_numpy(float)
        periods = group["period"].to_numpy(float).copy()
        periods[group["status"].to_numpy() != "ok"] = np.nan
        kd = float(group["K_d"].iloc[0])
        # Insert missing indices as NaNs so gradients cannot bridge a removed row.
        indexed = pd.Series(periods, index=group["A_index"])
        full_indices = np.arange(int(group["A_index"].min()), int(group["A_index"].max()) + 1)
        if len(full_indices) != len(group):
            periods = indexed.reindex(full_indices).to_numpy()
            a = np.interp(full_indices, group["A_index"], a)
        points = find_iph_points_from_curve(kd, a, periods) if len(a) >= 3 else []
        used, new_active = set(), {}
        for point in points:
            candidates = [(abs(point.A - last_a), branch) for branch, last_a in active.items() if branch not in used]
            distance, branch = min(candidates, default=(np.inf, None))
            if distance > max_A_jump:
                branch = next_branch
                next_branch += 1
            used.add(branch)
            new_active[branch] = point.A
            assigned.append(dict(branch=branch, slice_index=slice_index, K_d=kd, A=point.A, period=point.period))
        active = new_active
        previous_slice = slice_index
    return pd.DataFrame(assigned, columns=IPH_COLUMNS)


def compare_iph_points(current: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Report counts and symmetric nearest-A distances on matching K_d slices.

    Distances compare point sets, not branch identities. Count differences are
    retained so disappearance/appearance is not hidden by nearest matching.
    """
    rows = []
    for kd in sorted(set(current["K_d"]) | set(reference["K_d"])):
        if any(np.isclose(kd, row["K_d"], rtol=0, atol=1e-15) for row in rows):
            continue
        a = current.loc[np.isclose(current["K_d"], kd, rtol=0, atol=1e-15), "A"].to_numpy()
        b = reference.loc[np.isclose(reference["K_d"], kd, rtol=0, atol=1e-15), "A"].to_numpy()
        distance = np.nan
        if len(a) and len(b):
            distances = abs(a[:, None] - b[None, :])
            distance = float(max(distances.min(axis=0).max(), distances.min(axis=1).max()))
        rows.append(dict(K_d=kd, new_count=len(a), reference_count=len(b), max_nearest_A_distance=distance))
    return pd.DataFrame(rows, columns=["K_d", "new_count", "reference_count", "max_nearest_A_distance"])
