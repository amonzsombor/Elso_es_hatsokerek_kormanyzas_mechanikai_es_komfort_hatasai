import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. Geometriai paraméterek
# ==========================================
L = 3.0  # alváz hossz [m]
w = 1.8  # alváz szélesség [m]
a = 1.2  # Súlypont - első tengely távolsága [m]
b = L - a  # Súlypont - hátsó tengely távolsága [m] (1.8 m)

# Megadott szögsebesség célértékek [rad/s]
psi_dot_targets = [0.1, 0.5, 1.0]

# 10 db független kormányszög-pár (delta_f, delta_r) fokban
# Különböző kormányzási módokat képviselnek (ellenkormányzás, párhuzamos, csak első)
steering_pairs_deg = [
    (10.0, -5.0),
    (15.0, -8.0),
    (20.0, -10.0),
    (25.0, -12.0),
    (30.0, -15.0),
    (10.0, 5.0),
    (15.0, 8.0),
    (20.0, 10.0),
    (15.0, 0.0),
    (25.0, 0.0),
]

# 100x100-as rács az alvázon (S súlyponti origóval)
grid_x = np.linspace(-b, a, 100)
grid_y = np.linspace(-w / 2, w / 2, 100)
X, Y = np.meshgrid(grid_x, grid_y)

colors = plt.cm.tab10(np.linspace(0, 1, len(steering_pairs_deg)))

# ==========================================
# 2. Számítás és Ábrázolás
# ==========================================
for psi_dot in psi_dot_targets:
    fig, ax = plt.subplots(figsize=(10, 7))

    # Alváz kontúrja
    car_x = [-b, a, a, -b, -b]
    car_y = [-w / 2, -w / 2, w / 2, w / 2, -w / 2]
    ax.plot(car_x, car_y, "k-", lw=2, label="Alváz kontúrja")

    # Tengelyvonalak (Súlypont)
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    for idx, (df_deg, dr_deg) in enumerate(steering_pairs_deg):
        delta_f = np.radians(df_deg)
        delta_r = np.radians(dr_deg)
        diff = delta_f - delta_r

        if np.abs(np.sin(diff)) > 1e-4:
            # Kinematikai u és v kiszámítása közvetlenül a kormányszögekből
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

            # Súlyponti gyorsulások
            ax_s = -v_calc * psi_dot
            ay_s = u_calc * psi_dot

            # Alváz pontjainak gyorsulása
            ax_p = ax_s - (psi_dot**2) * X
            ay_p = ay_s - (psi_dot**2) * Y
            a_total = np.sqrt(ax_p**2 + ay_p**2)

            # Min és Max gyorsulású pontok megkeresése
            min_idx = np.unravel_index(np.argmin(a_total), a_total.shape)
            max_idx = np.unravel_index(np.argmax(a_total), a_total.shape)

            color = colors[idx]
            pair_label = f"Pár {idx+1}: $\\delta_f$={df_deg:.0f}°, $\\delta_r$={dr_deg:.0f}°"

            # Min pontok (Kör)
            ax.scatter(
                X[min_idx],
                Y[min_idx],
                color=color,
                marker="o",
                s=70,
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
                s=90,
                edgecolor="black",
                zorder=5,
                label=f"{pair_label} (Max: {a_total[max_idx]:.2f} m/s²)",
            )

    ax.set_xlim(-b - 0.2, a + 0.2)
    ax.set_ylim(-w / 2 - 0.2, w / 2 + 0.2)
    ax.set_aspect("equal")
    ax.set_xlabel("X [m] (Súlyponti koordináta)", fontsize=11)
    ax.set_ylabel("Y [m] (Súlyponti koordináta)", fontsize=11)
    ax.set_title(
        f"Min/Max gyorsulási pontok az alvázon ($\\dot{{\\psi}} = {psi_dot}$ rad/s)",
        fontsize=12,
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.show()
