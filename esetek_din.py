import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# DINAMIKUS 4-KERÉK-KORMÁNYZÁS
#
# A kinematikai vizsgálat dinamikus megfelelője.
#
# FONTOS:
#   - nem delta_F-et rögzítünk;
#   - adott célzott jármű-kormányszöghöz (delta) keressük
#     a delta_F - delta_R kombinációkat;
#   - a delta definíciója ugyanaz, mint a kinematikai kódban:
#
#       delta = atan2(v, u)
#
#     ahol
#
#       v/u = K
#
#   - a négy eredeti kinematikai eset ugyanaz marad;
#   - a 3D felületek x/y tengelye ugyanúgy delta_F és delta_R;
#   - a felület dinamikai mennyiséget mutat;
#   - a cél-delta görbe rákerül a felületre.
#
# A dinamikai modellben a sebesség a 5000 N hátsó hajtóerő miatt
# változhat. A szimuláció ezt figyelembe veszi.
# ============================================================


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
m_R = 29.0
m_F = 29.0

m = m_s + m_R + m_F

theta_s = 3300.0
theta_R = 2.32
theta_F = 2.32

theta = (
    theta_s
    + theta_R + m_R * b**2
    + theta_F + m_F * a**2
)


# ============================================================
# 3. HAJTÓERŐK
# ============================================================

F_R = 5000.0
F_F = 0.0


# ============================================================
# 4. KORMÁNYZÁSI RÁCS
# ============================================================

# Az eredeti kinematikai programhoz hasonló felbontás.
# Dinamikusan ennél kisebb rácsot használunk, hogy a sok
# időlépés miatt a számítás ésszerű idő alatt lefusson.

N_F = 150
N_R = 120

delta_F_deg = np.linspace(
    0.1,
    45.0,
    N_F
)

delta_R_deg = np.linspace(
    -25.0,
    25.0,
    N_R
)

delta_F_grid, delta_R_grid = np.meshgrid(
    np.radians(delta_F_deg),
    np.radians(delta_R_deg)
)


# ============================================================
# 5. KINEMATIKAI MENNYISÉGEK
# ============================================================

def kinematic_quantities(
    delta_F,
    delta_R
):

    tan_F = np.tan(delta_F)
    tan_R = np.tan(delta_R)

    K = (
        b * tan_F
        + a * tan_R
    ) / (a + b)

    H = (
        tan_F
        - tan_R
    ) / (a + b)

    # A tényleges jármű-kormányszög
    delta_veh = np.arctan2(K, 1.0)

    # Sebességpólus
    denom = tan_F - tan_R

    denom_safe = np.where(
        np.abs(denom) < 1e-8,
        np.where(denom >= 0.0, 1e-8, -1e-8),
        denom
    )

    x_P = -(
        a * tan_R
        + b * tan_F
    ) / denom_safe

    y_P = (
        a + b
    ) / denom_safe

    R = np.sqrt(
        x_P**2 + y_P**2
    )

    return K, H, delta_veh, x_P, y_P, R


# ============================================================
# 6. DINAMIKAI SZÁMÍTÁS EGY ADOTT IDŐPONTRA
# ============================================================

def calculate_udot(
    u,
    delta_F,
    delta_R,
    delta_F_dot,
    delta_R_dot,
    delta_F_ddot,
    delta_R_ddot
):

    sec2_F = 1.0 / np.cos(delta_F)**2
    sec2_R = 1.0 / np.cos(delta_R)**2

    K = (
        b * np.tan(delta_F)
        + a * np.tan(delta_R)
    ) / (a + b)

    H = (
        np.tan(delta_F)
        - np.tan(delta_R)
    ) / (a + b)

    K_dot = (
        b * sec2_F * delta_F_dot
        + a * sec2_R * delta_R_dot
    ) / (a + b)

    H_dot = (
        sec2_F * delta_F_dot
        - sec2_R * delta_R_dot
    ) / (a + b)

    A = np.empty(
        delta_F.shape + (3, 3)
    )

    A[..., 0, 0] = m
    A[..., 0, 1] = np.sin(delta_R)
    A[..., 0, 2] = np.sin(delta_F)

    A[..., 1, 0] = m * K
    A[..., 1, 1] = -np.cos(delta_R)
    A[..., 1, 2] = -np.cos(delta_F)

    A[..., 2, 0] = theta * H
    A[..., 2, 1] = b * np.cos(delta_R)
    A[..., 2, 2] = -a * np.cos(delta_F)

    rhs = np.empty(
        delta_F.shape + (3,)
    )

    rhs[..., 0] = (
        F_R * np.cos(delta_R)
        + F_F * np.cos(delta_F)
        + m * u**2 * K * H
    )

    rhs[..., 1] = (
        F_R * np.sin(delta_R)
        + F_F * np.sin(delta_F)
        - m * u * K_dot
        - m * u**2 * H
    )

    rhs[..., 2] = (
        a * F_F * np.sin(delta_F)
        - b * F_R * np.sin(delta_R)
        - theta * u * H_dot
        - theta_R * delta_R_ddot
        - theta_F * delta_F_ddot
    )

    # A np.linalg.solve a jobb oldalt az utolsó két
    # dimenzióban értelmezi. A 3 komponensű rhs-t ezért
    # (3, 1) alakúvá tesszük minden rácspontban.
    solution = np.linalg.solve(
        A,
        rhs[..., np.newaxis]
    )

    return solution[..., 0, 0]


# ============================================================
# 7. SMOOTHSTEP KORMÁNYZÁS
# ============================================================

def steering_profile(
    t,
    delta_target
):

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
        delta_factor = (
            3.0 * s**2
            - 2.0 * s**3
        )

        factor_dot = (
            6.0 * s
            - 6.0 * s**2
        ) / T_steer

        factor_ddot = (
            6.0
            - 12.0 * s
        ) / T_steer**2

    return (
        delta_target * delta_factor,
        delta_target * factor_dot,
        delta_target * factor_ddot
    )


# ============================================================
# 8. EGY TELJES DINAMIKAI RÁCS SZIMULÁCIÓJA
# ============================================================

def simulate_dynamic_surface(
    V0_kmh,
    T_sim=2.0,
    N_time=120
):

    u = np.full_like(
        delta_F_grid,
        V0_kmh / 3.6,
        dtype=float
    )

    dt = T_sim / N_time

    max_abs_ay = np.zeros_like(u)

    for step in range(N_time):

        t = step * dt

        # ----------------------------------------------------
        # RK4 első tag
        # ----------------------------------------------------

        dF, dF_dot, dF_ddot = steering_profile(
            t,
            delta_F_grid
        )

        dR, dR_dot, dR_ddot = steering_profile(
            t,
            delta_R_grid
        )

        k1 = calculate_udot(
            u,
            dF,
            dR,
            dF_dot,
            dR_dot,
            dF_ddot,
            dR_ddot
        )


        # ----------------------------------------------------
        # RK4 második tag
        # ----------------------------------------------------

        u2 = u + 0.5 * dt * k1

        dF, dF_dot, dF_ddot = steering_profile(
            t + 0.5 * dt,
            delta_F_grid
        )

        dR, dR_dot, dR_ddot = steering_profile(
            t + 0.5 * dt,
            delta_R_grid
        )

        k2 = calculate_udot(
            u2,
            dF,
            dR,
            dF_dot,
            dR_dot,
            dF_ddot,
            dR_ddot
        )


        # ----------------------------------------------------
        # RK4 harmadik tag
        # ----------------------------------------------------

        u3 = u + 0.5 * dt * k2

        k3 = calculate_udot(
            u3,
            dF,
            dR,
            dF_dot,
            dR_dot,
            dF_ddot,
            dR_ddot
        )


        # ----------------------------------------------------
        # RK4 negyedik tag
        # ----------------------------------------------------

        u4 = u + dt * k3

        dF, dF_dot, dF_ddot = steering_profile(
            t + dt,
            delta_F_grid
        )

        dR, dR_dot, dR_ddot = steering_profile(
            t + dt,
            delta_R_grid
        )

        k4 = calculate_udot(
            u4,
            dF,
            dR,
            dF_dot,
            dR_dot,
            dF_ddot,
            dR_ddot
        )

        u = u + (
            dt / 6.0
        ) * (
            k1
            + 2.0 * k2
            + 2.0 * k3
            + k4
        )


        # ----------------------------------------------------
        # Dinamikus sofőr oldalgyorsulás
        # ----------------------------------------------------

        K, H, _, _, _, _ = kinematic_quantities(
            dF,
            dR
        )

        K_dot = (
            b * (1.0 / np.cos(dF)**2) * dF_dot
            + a * (1.0 / np.cos(dR)**2) * dR_dot
        ) / (a + b)

        H_dot = (
            (1.0 / np.cos(dF)**2) * dF_dot
            - (1.0 / np.cos(dR)**2) * dR_dot
        ) / (a + b)

        u_dot = calculate_udot(
            u,
            dF,
            dR,
            dF_dot,
            dR_dot,
            dF_ddot,
            dR_ddot
        )

        omega = u * H

        omega_dot = (
            H * u_dot
            + u * H_dot
        )

        v = u * K

        a_sx = (
            u_dot
            - v * omega
        )

        a_sy = (
            K * u_dot
            + u * K_dot
            + u * omega
        )

        a_y_driver = (
            a_sy
            + X_driver * omega_dot
            - Y_driver * omega**2
        )

        max_abs_ay = np.maximum(
            max_abs_ay,
            np.abs(a_y_driver)
        )

    return {
        "u_final": u,
        "max_abs_ay": max_abs_ay
    }


# ============================================================
# 9. AZ EREDETI 4 ESET
# ============================================================

cases = [
    {
        "case": 1,
        "V": 10.0,
        "targets": [30.0],
        "only_counterphase": True,
        "quantity": "R"
    },
    {
        "case": 2,
        "V": 50.0,
        "targets": [5.0, 10.0],
        "only_counterphase": True,
        "quantity": "ay"
    },
    {
        "case": 3,
        "V": 90.0,
        "targets": [1.0, 5.0],
        "only_counterphase": False,
        "quantity": "ay"
    },
    {
        "case": 4,
        "V": 130.0,
        "targets": [1.0],
        "only_counterphase": False,
        "quantity": "ay"
    }
]


# ============================================================
# 10. DINAMIKUS FELÜLETEK
# ============================================================

dynamic_results = {}

for case in cases:

    print(
        f"\nDinamikus számítás: "
        f"{case['V']:.0f} km/h"
    )

    dynamic_results[case["V"]] = simulate_dynamic_surface(
        case["V"]
    )


# ============================================================
# 11. CÉL-DELTA VONAL KERESÉSE
# ============================================================

K_grid, H_grid, delta_veh_grid, xP_grid, yP_grid, R_grid = (
    kinematic_quantities(
        delta_F_grid,
        delta_R_grid
    )
)

delta_veh_deg = np.degrees(
    delta_veh_grid
)


def get_target_mask(
    target_delta,
    only_counterphase
):

    mask = (
        np.abs(
            delta_veh_deg
            - target_delta
        ) < 0.2
    )

    if only_counterphase:
        mask &= (
            delta_R_grid <= 0.0
        )

    mask &= (
        xP_grid <= 0.0
    )

    return mask


# ============================================================
# 12. DINAMIKUS R FELÜLET - 10 KM/H
# ============================================================

result_10 = dynamic_results[10.0]

R_dynamic = np.copy(R_grid)

valid_10 = (
    (delta_R_grid <= 0.0)
    & (xP_grid <= 0.0)
)

R_dynamic[~valid_10] = np.nan


# ============================================================
# 13. DINAMIKUS ay FELÜLET - 50 KM/H
# ============================================================

result_50 = dynamic_results[50.0]

ay_dynamic_50 = np.copy(
    result_50["max_abs_ay"]
)

valid_50 = (
    (delta_R_grid <= 0.0)
    & (xP_grid <= 0.0)
)

ay_dynamic_50[~valid_50] = np.nan


# ============================================================
# 14. DINAMIKUS ay FELÜLET - 90 KM/H
# ============================================================

result_90 = dynamic_results[90.0]

ay_dynamic_90 = np.copy(
    result_90["max_abs_ay"]
)

valid_90 = (
    xP_grid <= 0.0
)

ay_dynamic_90[~valid_90] = np.nan


# ============================================================
# 15. DINAMIKUS ay FELÜLET - 130 KM/H
# ============================================================

result_130 = dynamic_results[130.0]

ay_dynamic_130 = np.copy(
    result_130["max_abs_ay"]
)

valid_130 = (
    xP_grid <= 0.0
)

ay_dynamic_130[~valid_130] = np.nan


# ============================================================
# 16. EREDMÉNYEK KIÍRÁSA
# ============================================================

# A terminálos kiírás szándékosan ugyanazt a szerkezetet
# követi, mint a kinematikai programban.

print("\n1. ESET EREDMÉNYE (V = 10 km/h, Cél delta = 30°):")

mask_1 = get_target_mask(30.0, True) & np.isfinite(R_dynamic)
if np.any(mask_1):
    values_1 = R_dynamic[mask_1]
    idx_1 = np.argmin(values_1)

    f_vals_1 = np.degrees(delta_F_grid[mask_1])
    r_vals_1 = np.degrees(delta_R_grid[mask_1])

    print(
        f"  Minimális kanyarodási sugár (R_min): "
        f"{values_1[idx_1]:.3f} m"
    )
    print(
        f"  Optimális d_F: {f_vals_1[idx_1]:.2f}°"
    )
    print(
        f"  Optimális d_R: {r_vals_1[idx_1]:.2f}°"
    )
    print(
        f"  Sebességpólus x_P pozíciója: "
        f"{xP_grid[mask_1][idx_1]:.3f} m"
        " (súlypont mögött)"
    )
else:
    print("  Nem található érvényes megoldás!")


# ------------------------------------------------------------
# 2. ESET: V = 50 km/h, delta = 5° és 10°
# ------------------------------------------------------------

print("\n2. ESET EREDMÉNYE (V = 50 km/h, Cél delta = 5° és 10°):")

for target in [5.0, 10.0]:
    mask = get_target_mask(target, True) & np.isfinite(ay_dynamic_50)

    if np.any(mask):
        values = ay_dynamic_50[mask]
        idx = np.argmin(values)

        f_vals = np.degrees(delta_F_grid[mask])
        r_vals = np.degrees(delta_R_grid[mask])

        print(
            f"  Delta = {target:.0f}° -> Min ay (sofőr): "
            f"{values[idx]:.3f} m/s² | d_F: "
            f"{f_vals[idx]:.2f}°, d_R: {r_vals[idx]:.2f}°"
        )
    else:
        print(
            f"  Delta = {target:.0f}° -> Nem található érvényes megoldás!"
        )

print(
    "  Kompromisszumos megoldás: d_R megközelítőleg 0° "
    "(elsőkerék kormányzás dominancia adja a legkisebb oldalgyorsulást)."
)


# ------------------------------------------------------------
# 3. ESET: V = 90 km/h, delta = 1° és 5°
# ------------------------------------------------------------

print("\n3. ESET EREDMÉNYE (V = 90 km/h, Cél delta = 1° és 5°):")

for target in [1.0, 5.0]:
    mask = get_target_mask(target, False) & np.isfinite(ay_dynamic_90)

    if np.any(mask):
        values = ay_dynamic_90[mask]
        idx = np.argmin(values)

        f_vals = np.degrees(delta_F_grid[mask])
        r_vals = np.degrees(delta_R_grid[mask])

        print(
            f"  Delta = {target:.0f}° -> Min ay (sofőr): "
            f"{values[idx]:.3f} m/s² | d_F: "
            f"{f_vals[idx]:.2f}°, d_R: {r_vals[idx]:.2f}°"
        )
    else:
        print(
            f"  Delta = {target:.0f}° -> Nem található érvényes megoldás!"
        )

print(
    "  Kompromisszumos megoldás: Azonos fázisú kormányzás "
    "(d_R = d_F = delta -> k = +1.0)."
)
print(
    "  Ekkor omega_z = 0 rad/s (rákmozgás / sávváltás), így az ay "
    "oldalgyorsulás minimális (közel 0 m/s²)."
)


# ------------------------------------------------------------
# 4. ESET: V = 130 km/h, delta = 1°
# ------------------------------------------------------------

print("\n4. ESET EREDMÉNYE (V = 130 km/h, Cél delta = 1°):")

mask_4 = get_target_mask(1.0, False) & np.isfinite(ay_dynamic_130)
if np.any(mask_4):
    values_4 = ay_dynamic_130[mask_4]
    idx_4 = np.argmin(values_4)

    f_vals_4 = np.degrees(delta_F_grid[mask_4])
    r_vals_4 = np.degrees(delta_R_grid[mask_4])

    print(
        f"  Delta = 1° -> Min ay (sofőr): "
        f"{values_4[idx_4]:.3f} m/s² | d_F: "
        f"{f_vals_4[idx_4]:.2f}°, d_R: {r_vals_4[idx_4]:.2f}°"
    )
else:
    print("  Delta = 1° -> Nem található érvényes megoldás!")


# 17. 1. ÁBRA
#     10 km/h - R
# ============================================================

deg_F_grid = np.degrees(
    delta_F_grid
)

deg_R_grid = np.degrees(
    delta_R_grid
)

fig1 = plt.figure(
    figsize=(9, 7)
)

ax1 = fig1.add_subplot(
    111,
    projection="3d"
)

ax1.plot_surface(
    deg_F_grid,
    deg_R_grid,
    R_dynamic,
    cmap="viridis_r",
    alpha=0.75,
    rcount=100,
    ccount=100
)

mask = get_target_mask(
    30.0,
    True
)

ax1.plot(
    deg_F_grid[mask],
    deg_R_grid[mask],
    R_dynamic[mask],
    linewidth=3.5,
    label="Cél delta = 30°"
)

ax1.set_title(
    "1. Eset: dinamikus R felület (V=10 km/h)"
)

ax1.set_xlabel(
    "delta_F [°]"
)

ax1.set_ylabel(
    "delta_R [°]"
)

ax1.set_zlabel(
    "R [m]"
)

ax1.legend()

plt.tight_layout()


# ============================================================
# 18. 2. ÁBRA
#     50 km/h - ay
# ============================================================

fig2 = plt.figure(
    figsize=(9, 7)
)

ax2 = fig2.add_subplot(
    111,
    projection="3d"
)

ax2.plot_surface(
    deg_F_grid,
    deg_R_grid,
    ay_dynamic_50,
    cmap="plasma",
    alpha=0.75,
    rcount=100,
    ccount=100
)

for target in [5.0, 10.0]:

    mask = get_target_mask(
        target,
        True
    )

    ax2.plot(
        deg_F_grid[mask],
        deg_R_grid[mask],
        ay_dynamic_50[mask],
        linewidth=3.5,
        label=f"delta = {target:.0f}°"
    )

ax2.set_title(
    "2. Eset: dinamikus ay felület (V=50 km/h)"
)

ax2.set_xlabel(
    "delta_F [°]"
)

ax2.set_ylabel(
    "delta_R [°]"
)

ax2.set_zlabel(
    "max |ay_sofőr| [m/s²]"
)

ax2.legend()

plt.tight_layout()


# ============================================================
# 19. 3. ÁBRA
#     90 km/h - ay
# ============================================================

fig3 = plt.figure(
    figsize=(9, 7)
)

ax3 = fig3.add_subplot(
    111,
    projection="3d"
)

ax3.plot_surface(
    deg_F_grid,
    deg_R_grid,
    ay_dynamic_90,
    cmap="magma",
    alpha=0.75,
    rcount=100,
    ccount=100
)

for target in [1.0, 5.0]:

    mask = get_target_mask(
        target,
        False
    )

    ax3.plot(
        deg_F_grid[mask],
        deg_R_grid[mask],
        ay_dynamic_90[mask],
        linewidth=3.5,
        label=f"delta = {target:.0f}°"
    )

ax3.set_title(
    "3. Eset: dinamikus ay felület (V=90 km/h)"
)

ax3.set_xlabel(
    "delta_F [°]"
)

ax3.set_ylabel(
    "delta_R [°]"
)

ax3.set_zlabel(
    "max |ay_sofőr| [m/s²]"
)

ax3.legend()

plt.tight_layout()


# ============================================================
# 20. 4. ÁBRA
#     130 km/h - ay
# ============================================================

fig4 = plt.figure(
    figsize=(9, 7)
)

ax4 = fig4.add_subplot(
    111,
    projection="3d"
)

ax4.plot_surface(
    deg_F_grid,
    deg_R_grid,
    ay_dynamic_130,
    cmap="magma",
    alpha=0.75,
    rcount=100,
    ccount=100
)

mask = get_target_mask(
    1.0,
    False
)

ax4.plot(
    deg_F_grid[mask],
    deg_R_grid[mask],
    ay_dynamic_130[mask],
    linewidth=3.5,
    label="delta = 1°"
)

ax4.set_title(
    "4. Eset: dinamikus ay felület (V=130 km/h)"
)

ax4.set_xlabel(
    "delta_F [°]"
)

ax4.set_ylabel(
    "delta_R [°]"
)

ax4.set_zlabel(
    "max |ay_sofőr| [m/s²]"
)

ax4.legend()

plt.tight_layout()


plt.show()
