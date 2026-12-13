"""Figure 4's period estimator and peak-to-peak M amplitude from one trajectory."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .model import rhs
from .period import PeriodSettings


# Use the original executable defaults rather than maintaining a second set.
ObservableSettings = PeriodSettings


@dataclass(frozen=True)
class CycleObservables:
    period: float = np.nan
    amplitude_M: float = np.nan
    M_max: float = np.nan
    M_min: float = np.nan
    status: str = "not_computed"
    t_final: float = 0.0
    cycles_used: int = 0
    cycle_start: float = np.nan
    cycle_end: float = np.nan
    message: str = ""


def compute_observables(
    K_d: float, A: float, settings: PeriodSettings | None = None,
) -> CycleObservables:
    """Measure Figure 4's period and peak-to-peak amplitude on the same cycles.

    With the original defaults, integrate to t=80, discard extrema before
    t=50, and use the FIRST two remaining M maxima to estimate the period.
    Amplitude is max(M) - min(M) on that same max-to-max interval, including
    both endpoints.

    For periods_to_average > 1, match compute_period by averaging the LAST N
    complete periods; average their individual peak-to-peak amplitudes too.
    """
    settings = settings or PeriodSettings()
    if not np.isfinite(K_d) or not np.isfinite(A) or K_d <= 0 or A <= 0:
        raise ValueError("K_d and A must be finite and positive.")
    n = settings.periods_to_average
    if not isinstance(n, int) or n < 1:
        raise ValueError("periods_to_average must be a positive integer.")

    def maximum(t, y):
        return rhs(t, y, A, K_d)[0]

    def minimum(t, y):
        return rhs(t, y, A, K_d)[0]

    maximum.direction = -1
    minimum.direction = 1
    sol = solve_ivp(
        lambda t, y: rhs(t, y, A, K_d),
        (settings.t_start, settings.t_end), settings.initial_condition,
        method=settings.method, rtol=settings.rtol, atol=settings.atol,
        max_step=settings.max_step, events=(maximum, minimum),
    )
    t_final = float(sol.t[-1])
    if not sol.success:
        return CycleObservables(status="integration_failed", t_final=t_final, message=sol.message)

    retained = sol.t_events[0] >= settings.transient_time
    times = sol.t_events[0][retained]
    peaks = sol.y_events[0][retained, 0] if len(sol.t_events[0]) else np.array([])
    if len(times) < n + 1:
        return CycleObservables(
            status="insufficient_extrema", t_final=t_final,
            message=f"Need {n + 1} maxima after transient; found {len(times)}.",
        )
    selected = slice(0, 2) if n == 1 else slice(-n - 1, None)
    times, peaks = times[selected], peaks[selected]
    lows, highs = [], []
    for i, (left, right) in enumerate(zip(times[:-1], times[1:])):
        within = (sol.t_events[1] > left) & (sol.t_events[1] < right)
        if not within.any():
            return CycleObservables(
                status="insufficient_extrema", t_final=t_final,
                message="No minimum found between the selected consecutive maxima.",
            )
        lows.append(float(np.min(sol.y_events[1][within, 0])))
        highs.append(float(max(peaks[i], peaks[i + 1])))

    return CycleObservables(
        period=float(np.mean(np.diff(times))),
        amplitude_M=float(np.mean(np.asarray(highs) - lows)),
        M_max=float(np.mean(highs)), M_min=float(np.mean(lows)),
        status="ok", t_final=t_final, cycles_used=n,
        cycle_start=float(times[0]), cycle_end=float(times[-1]),
    )
