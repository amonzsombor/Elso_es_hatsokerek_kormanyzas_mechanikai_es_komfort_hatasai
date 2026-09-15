import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve

# ==========================================
# 1. Geometriai és üzemi paraméterek
# ==========================================
L = 3.0  # body-length [m]
w = 1.8  # body-width [m]
a = 1.2  # Súlypont - első tengely távolsága [m]
b = L - a  # Súlypont - hátsó tengely távolsága [m] (1.8 m)

u_fixed = 12.0  # Előremeneti sebesség [m/s]
v_fixed = 0.5  # Oldalsebesség [m/s]
psi_fixed = 0.0  # Globális orientációs szög [rad]

# Megadott szögsebesség célértékek [rad/s]
psi_dot_targets = [0.1, 0.5, 1.0]

# 10 db mintavételi pont az első kormányszögből (delta_F)
df_deg_samples = np.linspace(5.0, 40.0, 10)

# 100x100-as rács az alvázon (S súlyponti origóval)
grid_x = np.linspace(-b, a, 100)
grid_y = np.linspace(-w / 2, w / 2, 100)
X, Y = np.meshgrid(grid_x, grid_y)

# Színskála a 10 mintavételi pont megkülönböztetésére
colors = plt.cm.tab10(np.linspace(0, 1, len(df_deg_samples)))


# ==========================================
# 2. Egyenlet (eq:13) felírása
# ==========================================
def eq13_residual(delta_R, delta_F, psi_dot, a, b, u, v, psi):
    term_left = (u + v * np.cos(psi)) * np.sin(delta_F - delta_R)
    denom_factor = np.sin(psi) + (np.cos(psi) ** 2)
    geom_factor = a * np.cos(delta_F) * np.sin(psi + delta_R) + b * np.cos(
        delta_R
    ) * np.sin(psi + delta_F)

    term_right = psi_dot * denom_factor * geom_factor
    return term_left - term_right


# ==========================================
# 3. Számítás és Ábrázolás a szögsebességekre
# ==========================================
for psi_dot in psi_dot_targets:
    fig, ax = plt.subplots(figsize=(10, 7))

    # Alváz kontúrja
    car_x = [-b, a, a, -b, -b]
    car_y = [-w / 2, -w / 2, w / 2, w / 2, -w / 2]
    ax.plot(car_x, car_y, "k-", lw=2, label="Alváz kontúrja")

    # Tengelyvonalak (Súlypont)
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.7)

    for idx, df_deg in enumerate(df_deg_samples):
        delta_f = np.radians(df_deg)

        # 1. LÉPÉS: delta_r visssafejtése az eq13 egyenletből az adott psi_dot-hoz
        delta_r_guess = delta_f - 0.1
        delta_r = fsolve(
            eq13_residual,
            delta_r_guess,
            args=(
                delta_f,
                psi_dot,
                a,
                b,
                u_fixed,
                v_fixed,
                psi_fixed,
            ),
        )[0]
        dr_deg = np.degrees(delta_r)

        diff = delta_f - delta_r

        if np.abs(np.sin(diff)) > 1e-4:
            # 2. LÉPÉS: u és v visszaszámítása a kiválasztott (delta_f, delta_r) párból
            u_calc = (
                psi_dot
                * (a + b)
                * (np.cos(delta_f) * np.cos(delta_r))
                / np.sin(diff)
            )
            v_calc = (
                psi_dot
                * (
                    b * np.cos(delta_r) * np.sin(delta_f)
                    - a * np.cos(delta_f) * np.sin(delta_r)
                )
                / np.sin(diff)
            )

            # 3. LÉPÉS: Súlyponti és rácsponti gyorsulások számítása
            ax_s = -v_calc * psi_dot
            ay_s = u_calc * psi_dot

            ax_p = ax_s - (psi_dot**2) * X
            ay_p = ay_s - (psi_dot**2) * Y
            a_total = np.sqrt(ax_p**2 + ay_p**2)

            # 4. LÉPÉS: Min és Max gyorsulású pontok az alvázon
            min_idx = np.unravel_index(np.argmin(a_total), a_total.shape)
            max_idx = np.unravel_index(np.argmax(a_total), a_total.shape)

            color = colors[idx]
            pair_label = f"Pár {idx+1}: $\\delta_f$={df_deg:.1f}°, $\\delta_r$={dr_deg:.1f}°"

            # Min pontok (O)
            ax.scatter(
                X[min_idx],
                Y[min_idx],
                color=color,
                marker="o",
                s=80,
                edgecolor="black",
                zorder=5,
                label=f"{pair_label} (Min: {a_total[min_idx]:.2f} m/s²)",
            )

            # Max pontok (X)
            ax.scatter(
                X[max_idx],
                Y[max_idx],
                color=color,
                marker="X",
                s=100,
                edgecolor="black",
                zorder=5,
                label=f"{pair_label} (Max: {a_total[max_idx]:.2f} m/s²)",
            )

    # Diagram beállításai
    ax.set_xlim(-b - 0.2, a + 0.2)
    ax.set_ylim(-w / 2 - 0.2, w / 2 + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel("X [m] (Súlyponti koord.)", fontsize=11)
    ax.set_ylabel("Y [m] (Súlyponti koord.)", fontsize=11)
    ax.set_title(
        f"Min/Max gyorsulási pontok az alvázon ($\\dot{{\\psi}} = {psi_dot}$ rad/s)",
        fontsize=12,
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.show()