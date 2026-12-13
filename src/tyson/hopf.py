"""Analytical Hopf curve and cubic Hopf frequency sensitivity.

G21 uses the standard unit-right-eigenvector, <p,q>=1 convention, with
l1=Re(G21)/(2*omega). Its imaginary/real ratio supplies the nonlinear
frequency correction. The equilibrium is differentiated with the parameters.
"""

import numpy as np

from .model import Parameters, derivatives, jacobian, rhs


def hopf_point(x, p=Parameters()):
    f, a, b = derivatives(x, p, order=1)
    k1 = (-p.km - b[1]) / a[1]
    vp = p.km * (k1 * a[0] + b[0]) / f[0]
    det = -p.km**2 - vp * f[1]
    return dict(protein=x, M=f[0] / p.km, vp=vp, k1=k1, determinant=det)


def coefficients(x, p=Parameters()):
    point = hopf_point(x, p)
    vp, k1, det = point["vp"], point["k1"], point["determinant"]
    if min(vp, k1, det) <= 0:
        raise ValueError("Require positive parameters and positive Hopf determinant.")
    omega = np.sqrt(det)
    f, a, b = derivatives(x, p, order=3)
    matrix = jacobian([point["M"], x], vp, k1, p)
    eigenvalues, vectors = np.linalg.eig(matrix)
    q = vectors[:, np.argmax(eigenvalues.imag)]
    eigenvalues, vectors = np.linalg.eig(matrix.T)
    left = vectors[:, np.argmin(eigenvalues.imag)]
    left = left / np.conj(np.vdot(left, q))
    second = np.array([f[2], -k1 * a[2] - b[2]])
    third = np.array([f[3], -k1 * a[3] - b[3]])
    B = lambda u, v: second * u[1] * v[1]
    C = lambda u, v, w: third * u[1] * v[1] * w[1]
    g21 = np.vdot(left, C(q, q, q.conj())
                  - 2 * B(q, np.linalg.solve(matrix, B(q, q.conj())))
                  + B(q.conj(), np.linalg.solve(2j * omega * np.eye(2) - matrix, B(q, q))))
    result = dict(point, omega=omega, period=2 * np.pi / omega,
                  g21_real=g21.real, g21_imag=g21.imag,
                  lyapunov1=g21.real / (2 * omega),
                  equilibrium_residual=float(np.linalg.norm(rhs(0, [point["M"], x], vp, k1, p), np.inf)))
    for parameter, explicit_rhs in (("k1", [0, -a[0]]), ("vp", [0, point["M"]])):
        eq_derivative = np.linalg.solve(matrix, -np.array(explicit_rhs))
        matrix_derivative = np.array([[0, second[0] * eq_derivative[1]],
                                      [float(parameter == "vp"), second[1] * eq_derivative[1]
                                       - (a[1] if parameter == "k1" else 0)]])
        eig_derivative = np.vdot(left, matrix_derivative @ q)
        result["sigma_" + parameter] = eig_derivative.real
        result["omega_linear_" + parameter] = eig_derivative.imag
        result["frequency_" + parameter] = eig_derivative.imag - g21.imag / g21.real * eig_derivative.real
    return result
