import numpy as np
from scipy.integrate import quad, solve_ivp

from grsim import OSCollapse, Observer
from grsim.raytrace import B_CRIT, _trace

star = OSCollapse(6.0)
obs = Observer(star, n_b=120)


def test_pg_time_matches_geodesic_integration():
    E = star.E

    def rhs(tau, s):
        r, T = s
        v2 = 2.0 / r
        ur = np.sqrt(max(E**2 - 1 + v2, 0.0))
        return [-ur, (E**2 + v2) / (E + np.sqrt(v2) * ur)]

    eta = 2.6                      # well inside the horizon (eta_h ~ 1.91)
    e0 = 0.05                      # start just after the moment of rest
    sol = solve_ivp(rhs, [star.tau(e0), star.tau(eta)], [star.R(e0), star.T_pg(e0)],
                    rtol=1e-11, atol=1e-12)
    assert abs(sol.y[0, -1] - star.R(eta)) < 1e-5
    assert abs(sol.y[1, -1] - star.T_pg(eta)) < 1e-5


def test_schwarzschild_time_matches_integration():
    eta = 1.5
    val, _ = quad(lambda e: star.E / (1 - 2 / star.R(e)) * np.sqrt(star.R0**3 / 8) * (1 + np.cos(e)), 0, eta)
    assert abs(val - star.t_schw(eta)) < 1e-8


def test_redshift_is_du_dtau():
    eta = np.array([0.5, 1.0, 1.5, 1.8])
    h = 1e-6
    du = star.u_surface(star.R(eta + h)) - star.u_surface(star.R(eta - h))
    dtau = star.tau(eta + h) - star.tau(eta - h)
    f = 1 - 2 / star.R(eta)
    assert np.allclose(du / dtau, star.redshift(f), rtol=1e-6)


def test_ray_delay_matches_quadrature():
    b = 4.0
    x, f, sW, H = _trace(b, 1 / star.R0)
    k = len(x) // 3
    integrand = lambda r: (1 / np.sqrt(1 - b**2 * (1 - 2 / r) / r**2) - 1) / (1 - 2 / r)
    val, _ = quad(integrand, 1 / x[k], np.inf)
    assert abs(val - H[k]) < 1e-7
    assert np.allclose(sW**2, 1 - b**2 * f * x**2, atol=1e-8)


def test_static_star_before_collapse():
    assert abs(obs.flux(-5.0)[0] - 1.0) < 1e-8


def test_late_time_decay_rates():
    t = np.linspace(45.0, 75.0, 31)
    slope_g = np.polyfit(t, np.log(obs.centre(t)[2]), 1)[0]
    assert abs(slope_g - 0.25) < 1e-3                 # 1+z ~ exp(t/4M)
    slope_F = np.polyfit(t, np.log(obs.flux(t)), 1)[0]
    assert abs(slope_F + 1 / B_CRIT) < 0.01           # L ~ exp(-t/(3 sqrt3 M))
