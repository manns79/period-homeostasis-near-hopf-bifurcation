"""Global Hopf bounds and stable periodic-orbit continuation for the Tyson model.

Integration supplies a seed only. Every reported orbit solves the periodic
boundary problem, with phase at an mRNA maximum. Sensitivities differentiate
that problem at fixed vp, using a transverse gauge for the orbit derivative.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import simpson, solve_bvp, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks

from .hopf import coefficients, hopf_point
from .model import Parameters, first_derivatives, functions, jacobian, rhs


@lru_cache(maxsize=16)
def hopf_tip(p=Parameters()):
    pole = brentq(lambda x: first_derivatives(x, p)[1], .001, 1.)
    tip = minimize_scalar(lambda x: hopf_point(x, p)['vp'],
                          bounds=(pole+1e-7, 1.), method='bounded',
                          options={'xatol': 1e-15})
    return pole, hopf_point(tip.x, p)


def hopf_bounds(vp, p=Parameters()):
    """The two positive Hopf intersections, in increasing k1 order."""
    pole, tip = hopf_tip(p)
    if vp <= tip['vp']:
        raise ValueError('vp must exceed the minimum of the Hopf curve.')
    residual = lambda x: hopf_point(x, p)['vp']-vp
    upper_x = max(1., 2*tip['protein'])
    while residual(upper_x) < 0:
        upper_x *= 2
    xs = [brentq(residual, pole+1e-12, tip['protein'], xtol=1e-14),
          brentq(residual, tip['protein'], upper_x, xtol=1e-14)]
    return sorted([hopf_point(x, p) for x in xs], key=lambda h: h['k1'])


def equilibrium(vp, k1, p=Parameters()):
    def residual(x):
        f, a, b = functions(x, p)
        return vp*f/p.km-k1*a-b
    right = 1.
    while residual(right) > 0:
        right *= 2
    x = brentq(residual, 0., right, xtol=1e-14)
    return np.array([functions(x, p)[0]/p.km, x])


@dataclass
class Orbit:
    vp: float
    k1: float
    period: float
    center: np.ndarray
    scales: np.ndarray
    solution: object

    def physical(self, s):
        return self.center[:, None]+self.scales[:, None]*self.solution.sol(np.atleast_1d(s))

    def record(self, p=Parameters()):
        s = np.linspace(0, 1, 2001)
        states = self.physical(s)
        extrema = []
        for component in range(2):
            bounds = []
            for sign in (-1, 1):
                i = np.argmin(sign*states[component])
                result = minimize_scalar(lambda t: sign*self.physical(t)[component, 0],
                                         bounds=(s[max(0, i-1)], s[min(len(s)-1, i+1)]),
                                         method='bounded', options={'xatol': 1e-13})
                bounds.append(sign*min(result.fun, sign*states[component, i]))
            extrema.append(bounds)
        # Integrate on the adaptive collocation mesh: a uniform time grid
        # misses the very fast protein excursion of relaxation cycles.
        gx, gw = np.polynomial.legendre.leggauss(4)
        mesh = self.solution.x
        half, middle = np.diff(mesh)/2, (mesh[:-1]+mesh[1:])/2
        points = middle[:, None]+half[:, None]*gx
        _, ap, bp = first_derivatives(self.physical(points.ravel())[1], p)
        trace = (-p.km-self.k1*ap-bp).reshape(points.shape)
        log_multiplier = self.period*np.sum(half*(trace@gw))
        return dict(vp=self.vp, k1=self.k1, period=self.period,
                    amplitude_M=extrema[0][0]-extrema[0][1],
                    amplitude_P=extrema[1][0]-extrema[1][1],
                    M_max=extrema[0][0], M_min=extrema[0][1],
                    log_floquet_multiplier=float(log_multiplier),
                    max_rms_residual=float(self.solution.rms_residuals.max()),
                    boundary_residual=float(np.max(np.abs(self.solution.y[:, 0]-self.solution.y[:, -1]))),
                    nodes=len(self.solution.x))


def collocate(vp, k1, samples, period, p=Parameters(), tol=1e-7, mesh=None):
    """Correct a physical, approximately periodic seed at fixed parameters."""
    center, scales = samples.mean(axis=1), np.ptp(samples, axis=1)/2
    if min(scales) < 1e-10:
        raise RuntimeError('Vanishing seed amplitude.')
    unscale = lambda y: center[:, None]+scales[:, None]*y
    fun = lambda s, y, params: params[0]*rhs(s, unscale(y), vp, k1, p)/scales[:, None]
    bc = lambda a, b, params: np.r_[a-b, rhs(0, center+scales*a, vp, k1, p)[0]/scales[0]]

    def fun_jac(s, y, params):
        state = unscale(y)
        fp, ap, bp = first_derivatives(state[1], p)
        matrix = np.empty((2, 2, len(s)))
        matrix[0, 0], matrix[0, 1] = -p.km*params[0], fp*params[0]*scales[1]/scales[0]
        matrix[1, 0], matrix[1, 1] = vp*params[0]*scales[0]/scales[1], -(k1*ap+bp)*params[0]
        return matrix, (rhs(s, state, vp, k1, p)/scales[:, None])[:, None, :]

    def bc_jac(a, b, params):
        return (np.vstack([np.eye(2), jacobian(center+scales*a, vp, k1, p)[0]*scales/scales[0]]),
                np.vstack([-np.eye(2), np.zeros(2)]), np.zeros((3, 1)))

    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        sol = solve_bvp(fun, bc, np.linspace(0, 1, samples.shape[1]) if mesh is None else mesh,
                        (samples-center[:, None])/scales[:, None], p=[period],
                        tol=tol, bc_tol=tol*.01, max_nodes=30000 if tol < 1e-8 else 12000,
                        fun_jac=fun_jac, bc_jac=bc_jac)
    if not sol.success or not np.isfinite(sol.p[0]) or sol.p[0] <= 0:
        raise RuntimeError(f'Periodic BVP failed: {sol.message}')
    orbit = Orbit(float(vp), float(k1), float(sol.p[0]), center, scales, sol)
    physical = orbit.physical(np.linspace(0, 1, 1001))
    if np.ptp(physical[0]) < .03*np.ptp(samples[0]) or physical.min() <= 0:
        raise RuntimeError('Collapsed or nonphysical periodic solution.')
    # One mRNA maximum per period excludes multiple traversals of a cycle.
    n = physical.shape[1]-1
    peaks = find_peaks(np.tile(physical[0, :-1], 3), prominence=.1*np.ptp(physical[0]))[0]
    if np.count_nonzero((peaks >= n) & (peaks < 2*n)) != 1:
        raise RuntimeError('Multiple-cycle solution.')
    if not .4*period < orbit.period < 2*period:
        raise RuntimeError('Unexpected period jump.')
    return orbit


def seed_cycle(vp, k1, p=Parameters(), tol=1e-7):
    eq = equilibrium(vp, k1, p)
    matrix = jacobian(eq, vp, k1, p)
    eig, vectors = np.linalg.eig(matrix)
    index = np.argmax(eig.imag)
    sigma, omega = eig[index].real, eig[index].imag
    if sigma <= 0:
        raise ValueError('Seed requires an unstable equilibrium inside the Hopf bounds.')
    # A normal-form seed is essential at the narrow tip: direct settling
    # becomes arbitrarily slow as the real eigenvalue part approaches zero.
    bounds = hopf_bounds(vp, p)
    near = min(bounds, key=lambda h: abs(h['k1']-k1))
    normal = coefficients(near['protein'], p)
    q = vectors[:, index]*np.exp(-1j*np.angle(vectors[0, index]))
    radius = np.sqrt(-2*sigma/normal['g21_real'])
    s = np.linspace(0, 1, 301)
    harmonic = eq[:, None]+2*radius*np.real(q[:, None]*np.exp(2j*np.pi*s))
    if 0 < omega and sigma < .015:
        try:
            return collocate(vp, k1, harmonic, 2*np.pi/omega, p, tol)
        except RuntimeError:
            pass

    def maximum(t, state):
        return rhs(t, state, vp, k1, p)[0]
    maximum.direction = -1
    seed = np.maximum(eq*np.array([1.1, .9]), 1e-6)
    integration = solve_ivp(lambda t, y: rhs(t, y, vp, k1, p), (0, 600), seed,
                            method='LSODA', rtol=1e-9, atol=1e-11, max_step=.5,
                            events=maximum, dense_output=True)
    if not integration.success or len(integration.t_events[0]) < 3:
        raise RuntimeError('Could not obtain an oscillatory integration seed.')
    left, right = integration.t_events[0][-2:]
    mesh = np.unique(np.r_[s, (integration.t[(integration.t > left) & (integration.t < right)]-left)/(right-left)])
    mesh = np.r_[mesh[:-1][np.r_[True, np.diff(mesh[:-1]) > 1e-9]], 1.]
    mesh = mesh[np.r_[np.diff(mesh) > 1e-9, True]]
    mesh[0] = 0.
    try:
        return collocate(vp, k1, integration.sol(left+mesh*(right-left)), right-left, p, tol, mesh)
    except RuntimeError:
        # Nearly coincident integration/phase mesh points can prevent the BVP
        # residual from reaching tolerance. Resample the same independent IVP
        # seed uniformly and let collocation refine its own mesh.
        mesh = np.linspace(0, 1, 1001)
        return collocate(vp, k1, integration.sol(left+mesh*(right-left)), right-left, p, tol, mesh)


def continue_cycle(seed, vp, k1, p=Parameters(), tol=1e-7, depth=0):
    """Continue with automatic subdivision; never accept equilibrium collapse."""
    stride = max(1, len(seed.solution.x)//1200)
    mesh = np.unique(np.r_[seed.solution.x[::stride], 1.])
    samples = seed.physical(mesh)
    if vp == seed.vp:
        bounds = hopf_bounds(vp, p)
        low, high = (b['k1'] for b in bounds)
        old_distance = min(seed.k1-low, high-seed.k1)
        new_distance = min(k1-low, high-k1)
        if new_distance < old_distance and new_distance < .01*(high-low):
            # Predict the sqrt(distance) amplitude decrease near either Hopf.
            ratio = np.sqrt(new_distance/old_distance)
            old_eq, new_eq = equilibrium(vp, seed.k1, p), equilibrium(vp, k1, p)
            samples = new_eq[:, None]+ratio*(samples-old_eq[:, None])
    try:
        return collocate(vp, k1, samples, seed.period, p, tol, mesh)
    except RuntimeError:
        if depth >= 12:
            raise
        midpoint = continue_cycle(seed, (seed.vp+vp)/2, (seed.k1+k1)/2, p, tol, depth+1)
        return continue_cycle(midpoint, vp, k1, p, tol, depth+1)


def sensitivity(orbit, p=Parameters(), tol=1e-8):
    """P_k1 at fixed vp from the linearized periodic boundary problem.

    The gauge z_P(0)=0 is transverse at the mRNA maximum (P'(0)!=0).
    This gauge chooses an orbit derivative, without changing P_k1.
    """
    period, vp, k1 = orbit.period, orbit.vp, orbit.k1
    scale = np.ptp(orbit.physical(np.linspace(0, 1, 301))[0])

    def fun(s, z, params):
        state = orbit.physical(s)
        fp, ap, bp = first_derivatives(state[1], p)
        a = functions(state[1], p)[1]
        return period*np.array([-p.km*z[0]+fp*z[1],
                                 vp*z[0]-(k1*ap+bp)*z[1]-scale*a])+scale*params[0]*rhs(s, state, vp, k1, p)

    def fun_jac(s, z, params):
        state = orbit.physical(s)
        fp, ap, bp = first_derivatives(state[1], p)
        matrix = np.empty((2, 2, len(s)))
        matrix[0, 0], matrix[0, 1] = -p.km*period, fp*period
        matrix[1, 0], matrix[1, 1] = vp*period, -(k1*ap+bp)*period
        return matrix, scale*rhs(s, state, vp, k1, p)[:, None, :]

    bc = lambda a, b, params: np.r_[a-b, a[1]]
    bc_jac = lambda a, b, params: (np.array([[1., 0], [0, 1], [0, 1]]),
                                   np.array([[-1., 0], [0, -1], [0, 0]]), np.zeros((3, 1)))
    s = orbit.solution.x
    sol = solve_bvp(fun, bc, s, np.zeros((2, len(s))), p=[0.], tol=tol,
                    bc_tol=tol*.01, max_nodes=40000, fun_jac=fun_jac, bc_jac=bc_jac)
    if not sol.success:
        raise RuntimeError(f'Period sensitivity failed: {sol.message}')
    return float(sol.p[0])


def audit_return(orbit, p=Parameters()):
    """Independent one-period IVP and variational trace integral."""
    def extended(t, state):
        _, ap, bp = first_derivatives(state[1], p)
        return np.r_[rhs(t, state[:2], orbit.vp, orbit.k1, p), -p.km-orbit.k1*ap-bp]
    start = orbit.physical(0)[:, 0]
    sol = solve_ivp(extended, (0, orbit.period), np.r_[start, 0.], method='DOP853',
                    rtol=1e-11, atol=1e-13, max_step=.1)
    if not sol.success:
        raise RuntimeError(sol.message)
    record = orbit.record(p)
    return dict(relative_return_residual=float(np.max(np.abs(sol.y[:2, -1]-start))/record['amplitude_M']),
                ivp_log_floquet=float(sol.y[2, -1]),
                floquet_quadrature_error=abs(float(sol.y[2, -1])-record['log_floquet_multiplier']))
