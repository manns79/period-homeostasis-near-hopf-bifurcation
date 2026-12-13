"""Dimensional two-state model; time is in hours.

k1 is the reduced-model parameter, not k1 before subtracting
k2 in the original three-state model. Defaults follow manuscript Table 6.
"""

from dataclasses import dataclass
from math import factorial

import numpy as np


@dataclass(frozen=True)
class Parameters:
    vm: float = 1.0
    km: float = 0.1
    k2: float = 0.03
    k3: float = 0.1
    ke: float = 200.0
    pc: float = 0.1
    jp: float = 0.05


def functions(x, p=Parameters()):
    """Return f, a, b in M'=f(P)-km*M, P'=vp*M-k1*a(P)-b(P)."""
    q = 2 / (1 + np.sqrt(1 + 8 * p.ke * x))
    return (p.vm / (1 + (x * (1 - q) / (2 * p.pc))**2),
            x * q / (p.jp + x), p.k2 * x / (p.jp + x) + p.k3 * x)


def rhs(t, state, vp, k1, p=Parameters()):
    m, x = state
    f, a, b = functions(x, p)
    return np.array([f - p.km * m, vp * m - k1 * a - b])


def first_derivatives(x, p=Parameters()):
    """Vectorized first derivatives for the variational boundary problem."""
    s = np.sqrt(1 + 8 * p.ke * x)
    q = 2 / (1 + s)
    qp = -8 * p.ke / (s * (1 + s)**2)
    u = x * (1 - q) / (2 * p.pc)
    up = (1 - q - x * qp) / (2 * p.pc)
    return (-2 * p.vm * u * up / (1 + u*u)**2,
            ((q + x*qp) * (p.jp + x) - x*q) / (p.jp + x)**2,
            p.k2 * p.jp / (p.jp + x)**2 + p.k3)


def _inverse(c):
    out = np.zeros_like(c)
    out[0] = 1 / c[0]
    for n in range(1, len(c)):
        out[n] = -np.dot(c[1:n + 1], out[n - 1::-1]) / c[0]
    return out


def derivatives(x, p=Parameters(), order=3):
    """Analytic derivatives of f, a, b via Taylor-series arithmetic.

    These are algebraic coefficients, not finite differences. Column n is
    the nth derivative (including its factorial), allowing stable cubic
    normal-form calculations without differencing nearly equal values.
    """
    if x <= 0 or order < 1:
        raise ValueError("Require positive protein concentration and order >= 1.")
    size = order + 1
    product = lambda a, b: np.convolve(a, b)[:size]
    xx = np.zeros(size)
    xx[:2] = [x, 1]
    ss = np.zeros(size)
    ss[0] = np.sqrt(1 + 8 * p.ke * x)
    for n in range(1, size):
        ss[n] = ((8 * p.ke if n == 1 else 0)
                 - np.dot(ss[1:n], ss[n - 1:0:-1])) / (2 * ss[0])
    ss[0] += 1
    monomer = product(xx, 2 * _inverse(ss))
    u = (xx - monomer) / (2 * p.pc)
    denominator = product(u, u)
    denominator[0] += 1
    f = p.vm * _inverse(denominator)
    denominator = xx.copy()
    denominator[0] += p.jp
    reciprocal = _inverse(denominator)
    a = product(monomer, reciprocal)
    b = p.k2 * product(xx, reciprocal) + p.k3 * xx
    return np.array([f, a, b]) * np.array([factorial(n) for n in range(size)])


def jacobian(state, vp, k1, p=Parameters()):
    f, a, b = derivatives(float(state[1]), p, order=1)
    return np.array([[-p.km, f[1]], [vp, -k1 * a[1] - b[1]]])


def differences(x, delta, p=Parameters()):
    """Exact f(x+delta)-f(x), etc., without subtractive cancellation.

    Used by the amplitude-scaled BVP as its amplitude approaches zero.
    """
    s0, s1 = np.sqrt(1 + 8 * p.ke * x), np.sqrt(1 + 8 * p.ke * (x + delta))
    q0, q1 = 2 / (1 + s0), 2 / (1 + s1)
    dq = -16 * p.ke * delta / ((s1 + s0) * (1 + s0) * (1 + s1))
    monomer = x * q0
    dm = delta * q1 + x * dq
    u = (x - monomer) / (2 * p.pc)
    du = (delta - dm) / (2 * p.pc)
    df = -p.vm * du * (2 * u + du) / ((1 + u*u) * (1 + (u + du)**2))
    denominator = (p.jp + x) * (p.jp + x + delta)
    da = (dm * (p.jp + x) - monomer * delta) / denominator
    db = p.k2 * p.jp * delta / denominator + p.k3 * delta
    return df, da, db
