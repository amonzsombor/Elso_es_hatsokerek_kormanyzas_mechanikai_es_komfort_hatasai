# Dinamikus bicikli modell összkerék kormányzásra
import numpy as np
import matplotlib.pyplot as plt
from contourpy import contour_generator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from lateral_comfort_functions import an_optimal_NDRA, an_optimal_noNDRA, radius_and_delta

import os

mappa = r"C:\Users\User\Documents\egyetem\Szakdolgozat\képek"
os.makedirs(mappa, exist_ok=True)

import matplotlib as mpl

# PDF-export beállítások
mpl.rcParams["path.simplify"] = True
mpl.rcParams["path.simplify_threshold"] = 0.1

# Betűtípusok megfelelő beágyazása PDF-be
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["pdf.use14corefonts"] = False

# Alapértelmezett mentési formátum
mpl.rcParams["savefig.format"] = "pdf"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

from matplotlib.ticker import MaxNLocator

def format_axes(ax):
    ax.tick_params(axis="both", labelsize=10)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    if hasattr(ax, "zaxis"):
        ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="z", labelsize=10)

# ============================================================
# 1. GEOMETRIA
# ============================================================
L = 3.0
w = 1.8
a = 1.2
b = L - a
X_driver = a / 2.0
Y_driver = w / 4.0

# ============================================================
# 2. TÖMEG- ÉS TEHETETLENSÉGI PARAMÉTEREK
# ============================================================
m_s = 1900.0
m_R = 2*29.0
m_F = 2*29.0
m = m_s + m_R + m_F
theta_s = 3300.0
theta_R = 2*2.32
theta_F = 2*2.32
theta = (theta_s + theta_R + theta_F)

# ============================================================
# 3. HAJTÓERŐK
# ============================================================
F_R = 5000.0
F_F = 0.0

# ============================================================
# 4. KORMÁNYZÁSI RÁCS
# ============================================================

N_F = 300
N_R = 300

delta_F_deg = -np.linspace(0.1,45.0, N_F )
delta_R_deg = np.linspace(-25.0,25.0,N_R)
delta_F_grid, delta_R_grid = np.meshgrid(np.radians(delta_F_deg),np.radians(delta_R_deg))

# ============================================================
# 5. KINEMATIKAI MENNYISÉGEK
# ============================================================

def kinematic_quantities(delta_F,delta_R):

    tan_F = np.tan(delta_F)
    tan_R = np.tan(delta_R)
    K = (b * tan_F+ a * tan_R) / (a + b)
    H = (tan_F- tan_R) / (a + b)

    # A tényleges jármű-kormányszög
    delta_veh = np.arctan2(K, 1.0)
    SWA = delta_veh*15
    # Sebességpólus
    denom = tan_F - tan_R
    x_P = np.divide(
        -(a * tan_R + b * tan_F),
        denom,
        out=np.full_like(denom, np.nan, dtype=float),
        where=denom != 0,
    )
    y_P = np.divide(
        a + b,
        denom,
        out=np.full_like(denom, np.nan, dtype=float),
        where=denom != 0,
    )
    R = np.divide(
        np.hypot(a * tan_R + b * tan_F, a + b),
        np.abs(denom),
        out=np.full_like(denom, np.inf, dtype=float),
        where=denom != 0,
    )
    return K, H, delta_veh, x_P, y_P, R

# ============================================================
# 6. DINAMIKAI SZÁMÍTÁS EGY ADOTT IDŐPONTRA
# ============================================================

def calculate_udot( u,delta_F,delta_R,delta_F_dot,delta_R_dot,delta_F_ddot,delta_R_ddot):

    sec2_F = 1.0 / np.cos(delta_F)**2
    sec2_R = 1.0 / np.cos(delta_R)**2
    K = ( b * np.tan(delta_F)+ a * np.tan(delta_R)) / (a + b)
    H = (np.tan(delta_F)- np.tan(delta_R)) / (a + b)
    K_dot = (b * sec2_F * delta_F_dot+ a * sec2_R * delta_R_dot) / (a + b)
    H_dot = (sec2_F * delta_F_dot- sec2_R * delta_R_dot) / (a + b)
    A = np.empty(delta_F.shape + (3, 3))

    A[..., 0, 0] = m
    A[..., 0, 1] = np.sin(delta_R)
    A[..., 0, 2] = np.sin(delta_F)

    A[..., 1, 0] = m * K
    A[..., 1, 1] = -np.cos(delta_R)
    A[..., 1, 2] = -np.cos(delta_F)
    A[..., 2, 0] = theta * H
    A[..., 2, 1] = b * np.cos(delta_R)
    A[..., 2, 2] = -a * np.cos(delta_F)

    rhs = np.empty( delta_F.shape + (3,) )
    rhs[..., 0] = (F_R * np.cos(delta_R) + F_F * np.cos(delta_F) + m * u**2 * K * H )
    rhs[..., 1] = (F_R * np.sin(delta_R)+ F_F * np.sin(delta_F)- m * u * K_dot- m * u**2 * H )
    rhs[..., 2] = (a * F_F * np.sin(delta_F)- b * F_R * np.sin(delta_R)- theta * u * H_dot- theta_R * delta_R_ddot- theta_F * delta_F_ddot )

    solution = np.linalg.solve(A,rhs[..., np.newaxis])
    return solution[..., 0, 0]

# ============================================================
# 7. SMOOTHSTEP KORMÁNYZÁS
# ============================================================
def steering_profile( t, delta_target):

    T_steer = 1.0
    if t <= 0.0:
        s = 0.0
    elif t >= T_steer:
        s = 1.0
    else:
        s = t / T_steer

    if t <= 0.0:
        delta_factor = 0.0
        factor_dot = 0.0
        factor_ddot = 0.0

    elif t >= T_steer:
        delta_factor = 1.0
        factor_dot = 0.0
        factor_ddot = 0.0

    else:
        delta_factor = ( 3.0 * s**2- 2.0 * s**3 )
        factor_dot = ( 6.0 * s - 6.0 * s**2 ) / T_steer
        factor_ddot = ( 6.0 - 12.0 * s) / T_steer**2
    return (delta_target * delta_factor, delta_target * factor_dot, delta_target * factor_ddot )

# ============================================================
# 8. EGY TELJES DINAMIKAI RÁCS SZIMULÁCIÓJA
# ============================================================

def simulate_dynamic_surface(
    V0_kmh,
    T_sim=2.0,
    N_time=120,
    steering_F_grid=None,
    steering_R_grid=None,
):
    steering_F_grid = (
        delta_F_grid if steering_F_grid is None else steering_F_grid
    )
    steering_R_grid = (
        delta_R_grid if steering_R_grid is None else steering_R_grid
    )
    u = np.full_like(steering_F_grid, V0_kmh / 3.6, dtype=float)
    dt = T_sim / N_time
    max_abs_ay = np.zeros_like(u)
    for step in range(N_time):
        t = step * dt

        # RK4 első tag
        dF, dF_dot, dF_ddot = steering_profile(t,steering_F_grid )
        dR, dR_dot, dR_ddot = steering_profile(t,steering_R_grid )
        k1 = calculate_udot(u,dF,dR,dF_dot,dR_dot,dF_ddot,dR_ddot)
   
        # RK4 második tag
        u2 = u + 0.5 * dt * k1
        dF, dF_dot, dF_ddot = steering_profile(t + 0.5 * dt,steering_F_grid)
        dR, dR_dot, dR_ddot = steering_profile(t + 0.5 * dt,steering_R_grid)
        k2 = calculate_udot(u2, dF,dR,dF_dot,dR_dot,dF_ddot,dR_ddot)

        # RK4 harmadik tag
        u3 = u + 0.5 * dt * k2
        k3 = calculate_udot( u3,dF,dR, dF_dot,dR_dot,dF_ddot,dR_ddot)

        # RK4 negyedik tag
        u4 = u + dt * k3
        dF, dF_dot, dF_ddot = steering_profile(t + dt,steering_F_grid)
        dR, dR_dot, dR_ddot = steering_profile(t + dt, steering_R_grid)
        k4 = calculate_udot(u4,dF,dR,dF_dot,dR_dot,dF_ddot,dR_ddot)
        u = u + (dt / 6.0) * (k1+ 2.0 * k2+ 2.0 * k3+ k4)

        # Dinamikus sofőr oldalgyorsulás
        K, H, _, _, _, _ = kinematic_quantities(dF,dR)
        K_dot = (b * (1.0 / np.cos(dF)**2) * dF_dot+ a * (1.0 / np.cos(dR)**2) * dR_dot) / (a + b)
        H_dot = ((1.0 / np.cos(dF)**2) * dF_dot- (1.0 / np.cos(dR)**2) * dR_dot) / (a + b)

        u_dot = calculate_udot(u,dF,dR, dF_dot, dR_dot,dF_ddot,dR_ddot )
        omega = u * H
        omega_dot = ( H * u_dot + u * H_dot )
        v = u * K
        a_sx = ( u_dot- v * omega)
        a_sy = (K * u_dot+ u * K_dot+ u * omega  )
        a_y_driver = ( a_sy + X_driver * omega_dot- Y_driver * omega**2 )
        max_abs_ay = np.maximum( max_abs_ay, np.abs(a_y_driver) )

    return {"u_final": u,"max_abs_ay": max_abs_ay }


def calculate_target_curve(V_kmh, target_delta, only_counterphase):
    d_R_deg = np.linspace(-25.0, 25.0, 2001)
    d_R = np.radians(d_R_deg)
    tan_F = (
        (a + b) * np.tan(np.radians(target_delta)) - a * np.tan(d_R)
    ) / b
    d_F = np.arctan(tan_F)
    d_F_deg = np.degrees(d_F)
    _, _, delta_veh, x_P, _, R = kinematic_quantities(d_F, d_R)
    dynamic = simulate_dynamic_surface(
        V_kmh,
        steering_F_grid=d_F,
        steering_R_grid=d_R,
    )
    ratio = np.divide(
        d_F_deg,
        d_R_deg,
        out=np.full_like(d_F_deg, np.nan),
        where=np.abs(d_R_deg) > 1e-12,
    )
    valid = (
        (d_F_deg >= -45.0)
        & (d_F_deg <= 0.0)
        & (x_P <= 0.0)
        & np.isfinite(R)
    )
    if only_counterphase:
        valid &= d_R_deg >= 0.0
    return {
        "d_F": d_F_deg,
        "d_R": d_R_deg,
        "delta": np.degrees(delta_veh),
        "xP": x_P,
        "R": R,
        "ay": dynamic["max_abs_ay"],
        "ratio": np.where(
            valid & np.isfinite(ratio) & (ratio >= -5.0) & (ratio <= 5.0),
            ratio,
            np.nan,
        ),
        "valid": valid,
    }



def overlay_comfort_surfaces(
    ax, calculated, V_kmh, signed_R, side_slip,
    target_curves, targets, swa_colors
):
    models = (
        (r"$a_{komfort}$ (nem NDRA)", an_optimal_noNDRA, "o"),
        (r"$a_{komfort}$ (NDRA)", an_optimal_NDRA, "s"),
    )

    handles = [
        Patch(
            facecolor="gray",
            alpha=0.6,
            label=r"Számolt $|a_{y,\mathrm{sofőr}}|$",
        )
    ]

    # --------------------------------------------------------
    # 1. KOMFORTFELÜLETEK KIRAJZOLÁSA
    # --------------------------------------------------------
    for label, model, marker in models:

        comfort_surface = model(
            V_kmh / 3.6,
            signed_R,
            side_slip
        ).a_opt

        valid_surface = (
            np.isfinite(calculated)
            & np.isfinite(comfort_surface)
        )

        ax.plot_surface(
            deg_F_grid,
            deg_R_grid,
            np.where(valid_surface, comfort_surface, np.nan),
            color="gray",
            alpha=0.3,
            linewidth=0,
            rasterized=True,
        )

    # --------------------------------------------------------
    # 2. METSZÉSPONTOK KERESÉSE MINDEN CÉLGÖRBÉN
    # --------------------------------------------------------
    for target in targets:

        curve = target_curves[(V_kmh, target)]
        swa_color = swa_colors[target]

        d_F = np.asarray(curve["d_F"])
        d_R = np.asarray(curve["d_R"])
        ay = np.asarray(curve["ay"])

        valid_curve = (
            curve["valid"]
            & np.isfinite(ay)
            & np.isfinite(d_F)
            & np.isfinite(d_R)
        )

        # Csak érvényes pontok megtartása
        d_F = d_F[valid_curve]
        d_R = d_R[valid_curve]
        ay = ay[valid_curve]

        # Rendezés a hátsó kormányszög szerint
        order = np.argsort(d_R)

        d_F = d_F[order]
        d_R = d_R[order]
        ay = ay[order]

        # A célgörbe menti sugár és oldalkúszási szög
        signed_R_curve, side_slip_curve = radius_and_delta(
            np.radians(d_F),
            np.radians(d_R),
            a,
            b,
        )

        # ----------------------------------------------------
        # 3. KOMFORTÉRTÉKEK ÉS KÜLÖNBSÉG
        # ----------------------------------------------------
        for label, model, marker in models:

            comfort = model(
                V_kmh / 3.6,
                signed_R_curve,
                side_slip_curve,
            ).a_opt

            difference = ay - comfort

            valid = (
                np.isfinite(comfort)
                & np.isfinite(difference)
            )

            # ------------------------------------------------
            # 4. DIAGNOSZTIKA
            # ------------------------------------------------
            if np.any(valid):

                valid_idx = np.flatnonzero(valid)

                min_idx = valid_idx[
                    np.argmin(np.abs(difference[valid]))
                ]

                print(
                    f"\nV = {V_kmh:.0f} km/h, "
                    f"SWA = {target * 15:.0f}°, {label}"
                )

                print(
                    f"  Számított ay tartomány: "
                    f"{np.min(ay[valid]):.3f} – "
                    f"{np.max(ay[valid]):.3f} m/s²"
                )

                print(
                    f"  Komfort tartomány: "
                    f"{np.min(comfort[valid]):.3f} – "
                    f"{np.max(comfort[valid]):.3f} m/s²"
                )

                print(
                    f"  Különbség tartomány: "
                    f"{np.min(difference[valid]):.3f} – "
                    f"{np.max(difference[valid]):.3f} m/s²"
                )

                print(
                    f"  Legkisebb abszolút eltérés: "
                    f"{abs(difference[min_idx]):.6f} m/s²"
                )

            # ------------------------------------------------
            # 5. VALÓDI METSZÉSPONTOK KERESÉSE
            # ------------------------------------------------
            intersection_points = []

            for i in range(len(difference) - 1):

                if not (valid[i] and valid[i + 1]):
                    continue

                d1 = difference[i]
                d2 = difference[i + 1]

                if d1 == 0:
                    t = 0.0
                elif d1 * d2 < 0:
                    t = -d1 / (d2 - d1)
                else:
                    continue

                # Lineáris interpoláció
                d_F_int = (
                    d_F[i]
                    + t * (d_F[i + 1] - d_F[i])
                )

                d_R_int = (
                    d_R[i]
                    + t * (d_R[i + 1] - d_R[i])
                )

                ay_int = (
                    ay[i]
                    + t * (ay[i + 1] - ay[i])
                )

                comfort_int = (
                    comfort[i]
                    + t * (comfort[i + 1] - comfort[i])
                )

                a_int = (ay_int + comfort_int) / 2.0

                intersection_points.append(
                    (a_int, d_F_int, d_R_int)
                )

            # ------------------------------------------------
            # 6. VALÓDI METSZÉSPONTOK KIVÁLASZTÁSA
            # ------------------------------------------------
            if intersection_points:

                best = min(
                    intersection_points,
                    key=lambda p: p[0]
                )

                a_min, dF_min, dR_min = best

                print(
                    f"  Valódi metszéspontok száma: "
                    f"{len(intersection_points)}"
                )

                print(
                    f"  Minimális metszéspont: "
                    f"ay = {a_min:.3f} m/s², "
                    f"dF = {dF_min:.3f}°, "
                    f"dR = {dR_min:.3f}°"
                )

                ax.scatter(
                    dF_min,
                    dR_min,
                    a_min,
                    color=swa_color,
                    edgecolors="black",
                    linewidths=1.5,
                    s=160,
                    marker=marker,
                    depthshade=False,
                    zorder=10,
                )

                legend_label = (
                    f"{label}; min = "
                    f"{a_min:.2f} m/s²"
                )

            # ------------------------------------------------
            # 7. HA NINCS METSZÉSPONT: MÁSODFOKÚ INTERPOLÁCIÓ
            # ------------------------------------------------
            else:

                print("  Nincs valódi metszéspont.")

                # Érvényes adatok kiválasztása
                valid_idx = np.flatnonzero(valid)

                dF_valid = d_F[valid]
                dR_valid = d_R[valid]
                ay_valid = ay[valid]
                comfort_valid = comfort[valid]
                diff_valid = difference[valid]

                if len(dR_valid) == 0:
                    print(
                        "  Nem áll rendelkezésre elegendő "
                        "érvényes adat a becsléshez."
                    )

                    legend_label = f"{label}: nincs becslés"

                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            color=swa_color,
                            marker="D",
                            linestyle="None",
                            label=legend_label,
                        )
                    )
                    continue

                # A legkisebb abszolút eltérésű mintapont
                i = np.argmin(np.abs(diff_valid))

                dR_est = dR_valid[i]

                # Másodfokú interpoláció a d_R szerint
                if (
                    0 < i < len(dR_valid) - 1
                    and diff_valid[i - 1] * diff_valid[i + 1] > 0
                ):

                    x_local = dR_valid[i - 1:i + 2]
                    y_local = diff_valid[i - 1:i + 2]

                    coeff = np.polyfit(
                        x_local,
                        y_local,
                        2
                    )

                    A, B, C = coeff

                    megfelelő_görbület = (
                        (diff_valid[i] > 0 and A > 0)
                        or
                        (diff_valid[i] < 0 and A < 0)
                    )

                    if abs(A) > 1e-12 and megfelelő_görbület:

                        vertex = -B / (2 * A)

                        if (
                            x_local[0]
                            <= vertex
                            <= x_local[-1]
                        ):
                            dR_est = vertex

                # A többi mennyiség lineáris interpolációja
                dF_est = np.interp(
                    dR_est,
                    dR_valid,
                    dF_valid
                )

                ay_est = np.interp(
                    dR_est,
                    dR_valid,
                    ay_valid
                )

                comfort_est = np.interp(
                    dR_est,
                    dR_valid,
                    comfort_valid
                )

                difference_est = ay_est - comfort_est

                a_est = (
                    ay_est + comfort_est
                ) / 2.0

                # Becsült pont megjelenítése
                ax.scatter(
                    dF_est,
                    dR_est,
                    a_est,
                    color=swa_color,
                    edgecolors="black",
                    linewidths=1.5,
                    s=160,
                    marker=marker,
                    depthshade=False,
                    zorder=10,
                )

                legend_label = (
                    f"{label}; "
                    f"a ≈ {a_est:.2f} m/s²"
                    "\n(interpolált becslés)"
                )

                print(
                    f"  INTERPOLÁLT BECSLÉS | "
                    f"a = {a_est:.3f} m/s² | "
                    f"d_F = {dF_est:.3f}° | "
                    f"d_R = {dR_est:.3f}° | "
                    f"Eltérés = "
                    f"{abs(difference_est):.6f} m/s²"
                )

            # ------------------------------------------------
            # 8. JELMAGYARÁZAT
            # ------------------------------------------------
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=swa_color,
                    marker=marker,  
                    markerfacecolor=swa_color,
                    markeredgecolor="black",
                    markeredgewidth=1.5,
                    linestyle="None",
                    label=legend_label,
                )
            )

    return handles


# ============================================================
# 9. A 4 ESET
# ============================================================

cases = [
    {
        "case": 1,
        "V": 10.0,
        "targets": [-30.0/15.0],
        "only_counterphase": True,
        "quantity": "R"
    },
    {
        "case": 2,
        "V": 50.0,
        "targets": [-5.0/15.0, -10.0/15.0],
        "only_counterphase": True,
        "quantity": "ay"
    },
    {
        "case": 3,
        "V": 90.0,
        "targets": [-1.0/15.0, -5.0/15.0],
        "only_counterphase": False,
        "quantity": "ay"
    },
    {
        "case": 4,
        "V": 130.0,
        "targets": [-1.0/15.0],
        "only_counterphase": False,
        "quantity": "ay"
    }
]

# ============================================================
# 10. DINAMIKUS FELÜLETEK
# ============================================================
dynamic_results = {}
for sorszam, case in enumerate(cases, start=1):
    V = case["V"]
    dynamic_results[V] = simulate_dynamic_surface(V)

# ============================================================
# 11. TARGET CURVES AND DYNAMIC SURFACES
# ============================================================
target_curves = {}
for case in cases:
    for target in case["targets"]:
        key = (case["V"], target)
        target_curves[key] = calculate_target_curve(
            case["V"], target, case["only_counterphase"]
        )

K_grid, H_grid, delta_veh_grid, xP_grid, yP_grid, R_grid = (
    kinematic_quantities(delta_F_grid, delta_R_grid)
)
signed_R, side_slip = radius_and_delta(
    delta_F_grid, delta_R_grid, a, b
)
deg_F_grid = np.degrees(delta_F_grid)
deg_R_grid = np.degrees(delta_R_grid)
R_dynamic = R_grid

result_50 = dynamic_results[50.0]
ay_dynamic_50 = np.copy(result_50["max_abs_ay"])
ay_dynamic_50[(delta_R_grid < 0.0) | (xP_grid > 0.0)] = np.nan

result_90 = dynamic_results[90.0]
ay_dynamic_90 = np.copy(result_90["max_abs_ay"])
ay_dynamic_90[xP_grid > 0.0] = np.nan

result_130 = dynamic_results[130.0]
ay_dynamic_130 = np.copy(result_130["max_abs_ay"])
ay_dynamic_130[xP_grid > 0.0] = np.nan

# ============================================================
# 12. EREDMÉNYEK KIÍRÁSA
# ============================================================
print("\n1. ESET EREDMÉNYE (V = 10 km/h, Cél SWA = -30°):")
curve_10 = target_curves[(10.0, -2.0)]
valid_10 = curve_10["valid"] & np.isfinite(curve_10["R"])
if valid_10.any():
    indices = np.flatnonzero(valid_10)
    idx = indices[np.argmin(curve_10["R"][indices])]
    print(f"  Minimális kanyarodási sugár (R_min): {curve_10['R'][idx]:.3f} m")
    print(f"  Optimális d_F: {curve_10['d_F'][idx]:.2f}°")
    print(f"  Optimális d_R: {curve_10['d_R'][idx]:.2f}°")
    delta_actual = curve_10["delta"][idx]
    print(
        f"  Elért delta: {delta_actual:.3f}°"
        f" (SWA = {delta_actual * 15:.2f}°)"
    )
    print(f"  Sebességpólus x_P pozíciója: {curve_10['xP'][idx]:.3f} m (súlypont mögött)")
    delta_check = kinematic_quantities(np.radians(-2.0), np.radians(-2.0))[2]
    print(
        "  Azonos kormányzás ellenőrzése: d_F = d_R = -2.00°"
        f" -> delta = {np.degrees(delta_check):.3f}°"
        f" (SWA = {np.degrees(delta_check) * 15:.2f}°; R = ∞)"
    )
else:
    print("  Nem található érvényes megoldás!")

print("\n2. ESET EREDMÉNYE (V = 50 km/h, Cél SWA = -5° és -10°):")
for target in cases[1]["targets"]:
    curve = target_curves[(50.0, target)]
    valid = curve["valid"] & np.isfinite(curve["ay"])
    if valid.any():
        indices = np.flatnonzero(valid)
        idx = indices[np.argmin(curve["ay"][indices])]
        print(
            f"  SWA = {target * 15:.0f}° -> Min ay (sofőr): "
            f"{curve['ay'][idx]:.3f} m/s² | d_F: "
            f"{curve['d_F'][idx]:.2f}°, d_R: {curve['d_R'][idx]:.2f}°"
        )
    else:
        print(f"  SWA = {target * 15:.0f}° -> Nem található érvényes megoldás!")
print(
    "  Kompromisszumos megoldás: d_R megközelítőleg 0° "
    "(elsőkerék-kormányzás dominanciája adja a legkisebb oldalgyorsulást)."
)

print("\n3. ESET EREDMÉNYE (V = 90 km/h, Cél SWA = -1° és -5°):")
for target in cases[2]["targets"]:
    curve = target_curves[(90.0, target)]
    valid = curve["valid"] & np.isfinite(curve["ay"])
    if valid.any():
        indices = np.flatnonzero(valid)
        idx = indices[np.argmin(curve["ay"][indices])]
        print(
            f"  SWA = {target * 15:.0f}° -> Min ay (sofőr): "
            f"{curve['ay'][idx]:.3f} m/s² | d_F: "
            f"{curve['d_F'][idx]:.2f}°, d_R: {curve['d_R'][idx]:.2f}°"
        )
    else:
        print(f"  SWA = {target * 15:.0f}° -> Nem található érvényes megoldás!")
print(
    "  Azonos fázisú kormányzásnál omega_z = 0 rad/s; a dinamikus "
    "oldalgyorsulás a kormányzás felépülési tranziensét is tartalmazza."
)

print("\n4. ESET EREDMÉNYE (V = 130 km/h, Cél SWA = -1°):")
curve_130 = target_curves[(130.0, -1.0 / 15.0)]
valid_130 = curve_130["valid"] & np.isfinite(curve_130["ay"])
if valid_130.any():
    indices = np.flatnonzero(valid_130)
    idx = indices[np.argmin(curve_130["ay"][indices])]
    print(
        f"  SWA = -1° -> Min ay (sofőr): {curve_130['ay'][idx]:.3f} m/s² | "
        f"d_F: {curve_130['d_F'][idx]:.2f}°, d_R: {curve_130['d_R'][idx]:.2f}°"
    )
else:
    print("  SWA = -1° -> Nem található érvényes megoldás!")

# ============================================================
# 13. FIGURE 1: DYNAMIC RADIUS SURFACE (10 KM/H)
# ============================================================
r_plot_max = 15.0
fig1 = plt.figure(figsize=(6, 4.5))
ax1 = fig1.add_subplot(111, projection="3d")
ax1.view_init(elev=25, azim=120)
ax1.plot_surface(
    deg_F_grid,
    deg_R_grid,
    np.minimum(R_dynamic, r_plot_max),
    cmap="viridis_r",
    alpha=0.75,
    rcount=50,
    ccount=50,
    vmin=0,
    vmax=r_plot_max,
    rasterized=True,
)

curve = target_curves[(10.0, -2.0)]
ax1.plot(
    np.where(curve["valid"], curve["d_F"], np.nan),
    np.where(curve["valid"], curve["d_R"], np.nan),
    np.where(curve["valid"], curve["R"], np.nan),
    "r-",
    linewidth=3.5,
    label=r"Cél SWA = -30° ($\delta=-2^\circ$)",
)
ax1.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
ax1.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
ax1.set_zlabel("R [m]", labelpad=8)
ax1.set_ylim(0, 25)
ax1.set_zlim(0, r_plot_max)
format_axes(ax1)
ax1.legend(         loc="upper left",   bbox_to_anchor=(1.05, 1.0),
        fontsize=10)
plt.tight_layout()

def get_target_mask(
    delta_veh_grid,
    xP_grid,
    delta_R_grid,
    target_delta_deg,
    only_counterphase=False,
    tolerance_deg=0.2,
):
    """A cél jármű-kormányszöghöz tartozó érvényes rácspontok maszkja."""

    # A delta_veh_grid radiánban van, a célérték fokban.
    mask = (
        np.abs(np.degrees(delta_veh_grid) - target_delta_deg)
        < tolerance_deg
    )

    # Csak az érvényes sebességpólusú tartomány.
    mask &= xP_grid <= 0.0

    # Ha csak ellenfázisú hátsókerék-kormányzás engedélyezett.
    if only_counterphase:
        mask &= delta_R_grid >= 0.0

    return mask

# ============================================================
# 18. 2. ÁBRA  50  km/h - ay
# ============================================================
fig2 = plt.figure(figsize=(6, 4.5))
ax2 = fig2.add_subplot(111,projection="3d")
ax2.plot_surface(
    deg_F_grid,
    deg_R_grid,
    ay_dynamic_50,
    cmap="plasma",
    alpha=0.75,
    rcount=50,
    ccount=50,    
    rasterized=True,
)

for target in [-5.0/15.0, -10.0/15.0]:
     mask = get_target_mask(
    delta_veh_grid,
    xP_grid,
    delta_R_grid,
    target,
    only_counterphase=True,
)
     ax2.plot(
        deg_F_grid[mask],
        deg_R_grid[mask],
        ay_dynamic_50[mask],
        linewidth=3.5,
        label=rf"SWA = {target * 15.0:.0f}° ($\delta={target:.3f}°$)" 
    )
ax2.set_xlabel(r"$\delta_F$ [°]")
ax2.set_ylabel(r"$\delta_R$ [°]")
ax2.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]")
ax2.legend(          loc="upper left",  bbox_to_anchor=(1.05, 1.0),
        fontsize=10)
ax2.set_xlim(-20, 0)
ax2.set_ylim(-20, 10)
format_axes(ax2)
plt.tight_layout()


# ============================================================
# 19. 3. ÁBRA: 90 km/h - oldalgyorsulás
# ============================================================

fig3 = plt.figure(figsize=(6, 4.5))
ax3 = fig3.add_subplot(111, projection="3d")

ax3.plot_surface(
    deg_F_grid,
    deg_R_grid,
    ay_dynamic_90,
    cmap="magma",
    alpha=0.75,
    rcount=50,
    ccount=50,
    rasterized=True
)

for target in [-1.0 / 15.0, -5.0 / 15.0]:
    mask = get_target_mask(
        delta_veh_grid,
        xP_grid,
        delta_R_grid,
        target,
        only_counterphase=False,
    )

    ax3.plot(
        deg_F_grid[mask],
        deg_R_grid[mask],
        ay_dynamic_90[mask],
        linewidth=3.5,
        label=rf"SWA = {target * 15.0:.0f}° ($\delta={target:.3f}°$)",
    )

ax3.set_xlabel(r"$\delta_F$ [°]")
ax3.set_ylabel(r"$\delta_R$ [°]")
ax3.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]")
ax3.legend(          loc="upper left",  bbox_to_anchor=(1.05, 1.0),
        fontsize=10)
ax3.set_xlim(-20, 0)
ax3.set_ylim(-10, 10)
format_axes(ax3)
plt.tight_layout()

# ============================================================
# 19. 4. ÁBRA: 130 km/h - oldalgyorsulás
# ============================================================

fig4 = plt.figure(figsize=(6, 4.5))
ax4 = fig4.add_subplot(111, projection="3d")

ax4.plot_surface(
    deg_F_grid,
    deg_R_grid,
    ay_dynamic_130,
    cmap="magma",
    alpha=0.75,
    rcount=50,
    ccount=50,
    rasterized=True
)

for target in [-1.0 / 15.0]:
    mask = get_target_mask(
        delta_veh_grid,
        xP_grid,
        delta_R_grid,
        target,
        only_counterphase=False,
    )

    ax4.plot(
        deg_F_grid[mask],
        deg_R_grid[mask],
        ay_dynamic_130[mask],
        linewidth=3.5,
        label=rf"SWA = {target * 15.0:.0f}° ($\delta={target:.3f}°$)",
    )

ax4.set_xlabel(r"$\delta_F$ [°]")
ax4.set_ylabel(r"$\delta_R$ [°]")
ax4.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]")
ax4.legend(          loc="upper left",  bbox_to_anchor=(1.05, 1.0),
        fontsize=10)
ax4.set_xlim(-20, 0)
ax4.set_ylim(-10, 10)
format_axes(ax4)
plt.tight_layout()

fig1.savefig(os.path.join(mappa, "Figure_1_din.pdf"), format="pdf",     bbox_inches="tight",
    pad_inches=0.2)
fig2.savefig(os.path.join(mappa, "Figure_2_din.pdf"), format="pdf",     bbox_inches="tight")
fig3.savefig(os.path.join(mappa, "Figure_3_din.pdf"), format="pdf",     bbox_inches="tight")
fig4.savefig(os.path.join(mappa, "Figure_4_din.pdf"), format="pdf",     bbox_inches="tight")
plt.show()

# ============================================================
# 14. FIGURES 2-4: DYNAMIC LATERAL-ACCELERATION SURFACES
# ============================================================

figure_cases = [
    (50.0, ay_dynamic_50, "plasma", cases[1]["targets"]),
    (90.0, ay_dynamic_90, "magma", cases[2]["targets"]),
    (130.0, ay_dynamic_130, "magma", cases[3]["targets"]),
]

for sorszam, (speed, surface, cmap, targets) in enumerate(figure_cases, start=2):
    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(
        deg_F_grid,
        deg_R_grid,
        surface,
        color="yellow",
        alpha=0.45,
        rcount=50,
        ccount=50,
        rasterized=True
    )

    swa_colors = {}

    for target in targets:
        curve = target_curves[(speed, target)]
        valid = curve["valid"]

        line, = ax.plot(
            np.where(valid, curve["d_F"], np.nan),
            np.where(valid, curve["d_R"], np.nan),
            np.where(valid, curve["ay"], np.nan),
            linewidth=3.5,
            label=rf"SWA = {target * 15.0:.0f}° ($\delta={target:.3f}°$)",
        )

        swa_colors[target] = line.get_color()

    comfort_handles = overlay_comfort_surfaces(
        ax,
        surface,
        speed,
        signed_R,
        side_slip,
        target_curves,
        targets,
        swa_colors,
    )

    ax.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
    ax.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
    ax.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]", labelpad=8)
    format_axes(ax)
    handles, labels = ax.get_legend_handles_labels()

    ax.legend(
        handles + comfort_handles,
        labels + [handle.get_label() for handle in comfort_handles],
        loc="upper left",
        bbox_to_anchor=(1.20, 1.0),
        fontsize=10
    )

    ax.set_xlim(-5, 0)
    ax.set_ylim(-2.5, 2.5)

    plt.tight_layout()

    fig.savefig(
        os.path.join(mappa, f"Figure_{sorszam}_din_kom.pdf"),
        format="pdf",
    bbox_inches="tight",
    pad_inches=0.2
    )

    plt.show()

## ============================================================
# 15. DINAMIKUS KORMÁNYÁTTÉTEL-ÖSSZEHASONLÍTÁSOK
# Sebességenként egy oldalgyorsulás- és egy sugárábra
# ============================================================

for sorszam, case in enumerate(cases, start=1):
    V = case["V"]

    # --------------------------------------------------------
    # Oldalgyorsulás: az adott sebesség összes célértéke
    # --------------------------------------------------------
    fig_ay, ax_ay = plt.subplots(figsize=(6, 4.5))

    # --------------------------------------------------------
    # Kanyarodási sugár: az adott sebesség összes célértéke
    # --------------------------------------------------------
    fig_R, ax_R = plt.subplots(figsize=(6, 4.5))

    for target in case["targets"]:
        curve = target_curves[(V, target)]
        label = f"SWA = {target * 15:.0f}°"

        ay = np.where(
            curve["valid"],
            curve["ay"],
            np.nan,
        )

        ax_ay.plot(
            curve["ratio"],
            ay,
            linewidth=2.0,
            label=label,
        )

        radius = np.where(
            curve["valid"] & np.isfinite(curve["R"]),
            curve["R"],
            np.nan,
        )

        ax_R.plot(
            curve["ratio"],
            radius,
            linewidth=2.0,
            label=label,
        )

    # Oldalgyorsulás-ábra formázása
    if V ==10.0:
        ax_ay.set_xlim(-5.0, 0.0)
        ax_ay.set_ylim(0.0, 20.0)
    elif V == 50.0:
        ax_ay.set_xlim(-5.0, 0.0)
        ax_ay.set_ylim(0.0, 60.0)
    elif V == 90.0:
        ax_ay.set_xlim(0.0, 5.0)
        ax_ay.set_ylim(0.0, 1.5)
    elif V == 130.0:
        ax_ay.set_xlim(0.0, 5.0)
        ax_ay.set_ylim(0.0, 0.8)
    ax_ay.set_xlabel(r"$\delta_F / \delta_R$ [-]")
    ax_ay.set_ylabel(
        r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]"
    )
    ax_ay.grid(True)
    ax_ay.legend()
    fig_ay.tight_layout()

    # Oldalgyorsulás-ábra mentése
    fig_ay.savefig(
        os.path.join(mappa, f"Figure_{sorszam}_din_a.pdf"),
        format="pdf",
    )

    # Kanyarodásisugár-ábra formázása
    # Tengelybeállítások sebességenként
    if V in (10.0, 50.0):
        ax_R.set_xlim(-2.0, 0.0)
        ax_R.set_ylim(0.0, 20.0)

    elif V == 90.0:
        ax_R.set_xlim(0.0, 5.0)
        ax_R.set_ylim(400.0, 4000.0)

    elif V == 130.0:
        ax_R.set_xlim(0.0, 5.0)
        ax_R.set_ylim(2000.0, 4000.0)
    ax_R.set_xlabel(r"$\delta_F / \delta_R$ [-]")
    ax_R.set_ylabel(r"$R$ [m]")
    ax_R.grid(True)
    ax_R.legend()
    fig_R.tight_layout()
    format_axes(ax_R)
    # Kanyarodásisugár-ábra mentése
    fig_R.savefig(
        os.path.join(mappa, f"Figure_{sorszam}_din_R.pdf"),
        format="pdf",
    )

plt.show()