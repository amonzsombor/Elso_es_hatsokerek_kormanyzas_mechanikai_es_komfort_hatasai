"""
Comfort-optimal normal acceleration in steady cornering for an SAE L4 passenger in the
driver's seat, with and without a non-driving-related activity (NDRA).

Source
    Peng, C. et al. (2026). Optimal lateral acceleration for different levels of automated
    driving: a test track study of passenger evaluation for curve negotiation.
    Transportation Research Part F 122, 103760. Table 2 (multilevel Bayesian multinomial
    logit; categories Too slow (s), Optimal (reference), Too fast (f); posterior means).

Notation (SI units)
    V       speed of S (centre of mass)                                   [m/s]
    R       signed radius of the path of S, > 0 left turn, < 0 right turn [m]
    delta   side-slip angle of S, tan(delta) = h (project 4WS skate model) [rad]
    a_n     normal acceleration of S, a_n = V^2/|R|                       [m/s^2]
    z       standardised radius, z = (|R| - 64.2) / 61.2                  [-]
    eta_k   log-odds of rating category k versus Optimal                  [-]

Model
    1. Table 2 gives eta_k(a, z) at a = 2, 3, 4 m/s^2 (a is categorical in the paper).
       Between the nodes eta_k is the quadratic through the three nodes, so it is exact
       at a = 2, 3, 4:
           eta(a) = e2 + (e3 - e2)(a - 2) + (e4 - 2 e3 + e2)/2 (a - 2)(a - 3)
    2. P_opt(a, z) = 1 / (1 + exp(eta_s) + exp(eta_f)), averaged over ride 1 and ride 2
       (each condition was driven twice; ride order moves a* by <= 0.06 m/s^2).
    3. a*(R) = argmax_a P_opt(a, z). The maximum is unique and interior for |R| in [26, 96].
    4. delta: comfort is assumed to depend on the total acceleration, so a* does not depend
       on delta. delta only splits a* into body-frame components. Steady state of the skate
       model (a_Sx = -sigma1^2 h k, a_Sy = sigma1^2 k, sigma1 = V cos(delta)) gives
           ax* = -sign(R) a* sin(delta),   ay* = sign(R) a* cos(delta).
       If delta is not given, front-wheel steering is assumed (as in the paper's vehicle):
           sin(delta) = b / R.

Radius scaling
    The paper uses a "standardised" radius. z = (R - 64.2)/61.2 (mean and 2 x SD of the five
    curve radii 26, 30, 74, 95, 96 m) reproduces Fig. 5d-e with RMS error 0.005; a 1 x SD
    scaling gives 0.17 (see test_reproduces_fig5 in test_lateral_comfort.py).

Closed form (linear fit of a*, max error over |R| in [26, 96] m given in brackets)
    no NDRA:  a* = 4.155 - 0.01463 |R|   (0.016 m/s^2)
    NDRA:     a* = 3.472 - 0.01120 |R|   (0.034 m/s^2)

Validity
    |R| in [26, 96] m and a_n in [2, 4] m/s^2 (V about 26 to 71 km/h); typical participant
    (random intercepts = 0); visual-manual NDRA (SuRT smartphone game). p_opt is NaN whenever
    V^2/|R| is outside [2, 4] (no extrapolation in acceleration).

Whole steering domain (clip=True, the default)
    On a grid of steering angles (|dF| <= 45 deg, |dR| <= 25 deg) the radius of S runs from
    about 2 m to infinity (R = +-inf for parallel steering), so most of the grid lies outside
    the radii of the study. To keep a_opt defined everywhere, a_opt is held at its boundary
    value outside [26, 96] m:
        |R| < 26 m:  a*(26) = 3.76 (no NDRA), 3.21 (NDRA)
        |R| > 96 m:  a*(96) = 2.75 (no NDRA), 2.43 (NDRA)
    This is the most conservative choice. Evaluating the Table 2 logit model outside the
    radii it was fitted on gives a* < 2 m/s^2 for |R| > ~200 m (e.g. 1.37 m/s^2 at 500 m),
    i.e. below the lowest acceleration actually driven, and the linear fit becomes negative
    for |R| > ~280 m; neither is supported by the data. Comfort.in_range marks the points
    where a_opt comes from the measured radius range. clip=False restores the old
    behaviour (NaN outside [26, 96] m).
"""

from typing import NamedTuple

import numpy as np

# Table 2 posterior means (log-odds versus Optimal)
TABLE2 = {
    "slow": dict(b0=1.30, a3=-2.89, a4=-5.05, ndra=-2.31, r=-2.45, o2=0.65,
                 a3_ndra=0.30, a4_ndra=0.40, a3_r=-0.89, a4_r=0.16,
                 a3_o2=-1.58, a4_o2=-1.17, ndra_r=0.77, ndra_o2=0.33, r_o2=-0.34),
    "fast": dict(b0=-4.41, a3=1.31, a4=4.97, ndra=-0.13, r=1.12, o2=-0.73,
                 a3_ndra=0.99, a4_ndra=0.71, a3_r=1.13, a4_r=1.25,
                 a3_o2=0.07, a4_o2=0.34, ndra_r=-0.79, ndra_o2=0.54, r_o2=0.62),
}

R_MEAN, R_SCALE = 64.2, 61.2   # [m] radius standardisation (mean, 2 x SD)
R_MIN, R_MAX = 26.0, 96.0      # [m] radii driven in the study
A_MIN, A_MAX = 2.0, 4.0        # [m/s^2] accelerations driven in the study
A_CG, B_CG = 1.2, 1.8          # [m] S to front / rear axle, as in delta.py


def _eta(c, a, z, ndra, order):
    """Log-odds of one category: Table 2 at a = 2, 3, 4, quadratic in a between them."""
    e2 = (c["b0"] + c["ndra"] * ndra + c["r"] * z + c["o2"] * order
          + c["ndra_r"] * ndra * z + c["ndra_o2"] * ndra * order + c["r_o2"] * z * order)
    e3 = e2 + c["a3"] + c["a3_ndra"] * ndra + c["a3_r"] * z + c["a3_o2"] * order
    e4 = e2 + c["a4"] + c["a4_ndra"] * ndra + c["a4_r"] * z + c["a4_o2"] * order
    return e2 + (e3 - e2) * (a - 2.0) + 0.5 * (e4 - 2.0 * e3 + e2) * (a - 2.0) * (a - 3.0)


def p_optimal(a, R, ndra):
    """P(rated Optimal) at normal acceleration a [m/s^2] on radius |R| [m], averaged over
    ride 1 and ride 2. No range checks: use inside the validity ranges only."""
    z = (np.abs(R) - R_MEAN) / R_SCALE
    p = 0.0
    for order in (0, 1):
        es = _eta(TABLE2["slow"], a, z, ndra, order)
        ef = _eta(TABLE2["fast"], a, z, ndra, order)
        p = p + 0.5 / (1.0 + np.exp(es) + np.exp(ef))
    return p


# a*(R) lookup table: exact argmax on a 0.0005 m/s^2 grid, 0.5 m radius step
_R_TAB = np.linspace(R_MIN, R_MAX, 141)
_A_GRID = np.linspace(A_MIN, A_MAX, 4001)
_A_TAB = {n: _A_GRID[p_optimal(_A_GRID[:, None], _R_TAB[None, :], n).argmax(axis=0)]
          for n in (0, 1)}


def radius_and_delta(delta_F, delta_R, a=A_CG, b=B_CG):
    """Signed path radius R [m] of S and side-slip angle delta [rad] from the steering
    angles [rad] (skate model: h = (b tan dF + a tan dR)/L, k = (tan dF - tan dR)/L,
    R = sqrt(1 + h^2)/k, delta = arctan h). R = +-inf where k = 0 (straight / crab walk)."""
    L = a + b
    h = (b * np.tan(delta_F) + a * np.tan(delta_R)) / L
    k = (np.tan(delta_F) - np.tan(delta_R)) / L
    with np.errstate(divide="ignore"):
        R = np.sqrt(1.0 + h**2) / k
    return R, np.arctan(h)


class Comfort(NamedTuple):
    a_opt: np.ndarray     # comfort-optimal total (normal) acceleration [m/s^2]
    ax_opt: np.ndarray    # its body-frame x component [m/s^2]
    ay_opt: np.ndarray    # its body-frame y component [m/s^2]
    p_opt: np.ndarray     # P(rated Optimal) at the given V; NaN if V^2/|R| outside [2, 4]
    in_range: np.ndarray  # True where |R| is inside the radii of the study [26, 96] m


def _an_optimal(V, R, delta, ndra, clip):
    V, R = np.asarray(V, dtype=float), np.asarray(R, dtype=float)
    R_abs = np.abs(R)
    R_eval = np.clip(R_abs, R_MIN, R_MAX)
    in_range = (R_abs >= R_MIN) & (R_abs <= R_MAX)
    valid_R = clip | in_range
    a_opt = np.where(valid_R, np.interp(R_eval, _R_TAB, _A_TAB[ndra]), np.nan)

    if delta is None:
        delta = np.arcsin(np.clip(B_CG / R, -1.0, 1.0))   # front-wheel steering
    s = np.sign(R)
    ax_opt = -s * a_opt * np.sin(delta)
    ay_opt = s * a_opt * np.cos(delta)

    a_n = V**2 / R_abs
    valid_a = (a_n >= A_MIN) & (a_n <= A_MAX)
    p_opt = np.where(valid_R & valid_a, p_optimal(np.clip(a_n, A_MIN, A_MAX), R_eval, ndra), np.nan)
    return Comfort(a_opt, ax_opt, ay_opt, p_opt, in_range)


def an_optimal_NDRA(V, R, delta=None, clip=True):
    """Comfort-optimal acceleration, passenger engaged in a visual-manual NDRA.
    V [m/s], R [m] (signed), delta [rad]; scalars or numpy arrays (broadcast).
    clip=True: boundary value outside |R| in [26, 96] m (see module docstring)."""
    return _an_optimal(V, R, delta, 1, clip)


def an_optimal_noNDRA(V, R, delta=None, clip=True):
    """Comfort-optimal acceleration, passenger watching the road (no NDRA).
    V [m/s], R [m] (signed), delta [rad]; scalars or numpy arrays (broadcast).
    clip=True: boundary value outside |R| in [26, 96] m (see module docstring)."""
    return _an_optimal(V, R, delta, 0, clip)


if __name__ == "__main__":
    # Usage on a steering grid as in delta.py: one comfort map per speed
    dF, dR = np.meshgrid(np.radians(np.linspace(0.1, 45, 101)),
                         np.radians(np.linspace(-25, 25, 101)))
    R, delta = radius_and_delta(dF, dR)
    for V_kmh in (50, 90, 130):
        V = V_kmh / 3.6
        c = an_optimal_noNDRA(V, R, delta)
        a_S = V**2 / np.abs(R)                     # steady-state |a| of S on the grid
        ok = c.in_range
        print(f"V={V_kmh:3d} km/h: {ok.mean():5.1%} of grid with |R| in [26, 96] m; "
              f"there a_S/a* = {np.nanmin(a_S[ok] / c.a_opt[ok]):.2f} .. "
              f"{np.nanmax(a_S[ok] / c.a_opt[ok]):.2f}; "
              f"max P_opt = {np.nanmax(c.p_opt) if np.isfinite(c.p_opt).any() else float('nan'):.2f}")
