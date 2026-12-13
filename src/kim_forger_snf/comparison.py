"""Cycle measurements for the Figure 4 / Table 5 comparison."""

import numpy as np
from scipy.integrate import quad_vec, solve_ivp

from .model import rhs
from .period import PeriodSettings, PeriodComputationError


def measure_cycle(K_d, A, settings=None):
    """Measure all states on the first complete M-max cycle after the cutoff.

    Amplitude is peak-to-peak (not half-range). Each state uses its own
    derivative-zero events plus the cycle endpoints. Means are time integrals
    divided by the common M-max-to-M-max period.
    """
    settings = settings or PeriodSettings()
    if settings.periods_to_average != 1:
        raise ValueError("measure_cycle requires periods_to_average=1")
    if not (np.isfinite(K_d) and np.isfinite(A) and K_d > 0 and A > 0):
        raise ValueError("K_d and A must be finite and positive")
    events = []
    for index in range(3):
        for direction in (-1, 1):
            def event(t, y, index=index):
                return rhs(t, y, A, K_d)[index]
            event.direction = direction
            events.append(event)
    sol = solve_ivp(
        lambda t, y: rhs(t, y, A, K_d),
        (settings.t_start, settings.t_end), settings.initial_condition,
        method=settings.method, rtol=settings.rtol, atol=settings.atol,
        max_step=settings.max_step, events=events, dense_output=True,
    )
    if not sol.success:
        raise PeriodComputationError(sol.message)
    maxima = sol.t_events[0]
    retained = maxima[maxima >= settings.transient_time]
    if len(retained) < 2:
        raise PeriodComputationError("Need two M maxima after transient")
    left, right = retained[:2]
    period = right - left
    means, error = quad_vec(sol.sol, left, right, epsabs=1e-11, epsrel=1e-9)
    result = dict(K_d=K_d, A=A, period=float(period),
                  cycle_start=float(left), cycle_end=float(right),
                  mean_quadrature_error=float(error / period))
    for index, name in enumerate(('M', 'P_c', 'P')):
        times = np.concatenate(sol.t_events[2 * index:2 * index + 2])
        times = np.r_[left, times[(times > left) & (times < right)], right]
        values = sol.sol(times)[index]
        result[f'amplitude_{name}'] = float(np.ptp(values))
        result[f'mean_{name}'] = float(means[index] / period)
    return result
