import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. Geometriai paraméterek (SI mértékegységekben)
# ==========================================
L = 3.0  # body-length [m]
w = 1.8  # body-width [m]
a = 1.2  # [m]
b = L - a  # [m] (1.8 m)
dt = 0.01

# Megadott szögsebesség célértékek
psi_dot_targets = [0.1, 0.5, 1.0]

# 10 db kiválasztott kormányszög-pár (delta_f, delta_r) fokban
steering_pairs_deg = [
    (5.0, -2.0),
    (10.0, -5.0),
    (15.0, -8.0),
    (20.0, -10.0),
    (25.0, -12.0),
    (30.0, -15.0),
    (35.0, -18.0),
    (15.0, 5.0),  # Párhuzamos kormányzás
    (20.0, 10.0),
    (25.0, 0.0),  # Csak elsőkerék kormányzás
]

# 100x100-as rács a test saját koordináta-rendszerében (S súlyponti origóval)
grid_x = np.linspace(-b, a, 100)
grid_y = np.linspace(-w / 2, w / 2, 100)
X, Y = np.meshgrid(grid_x, grid_y)

# Színskála a 10 pár megkülönböztetésére
colors = plt.cm.tab10(np.linspace(0, 1, len(steering_pairs_deg)))

# ==========================================
# 2. Számítás és Ábrázolás a 3 szögsebességre
# ==========================================
for psi_dot in psi_dot_targets:
    fig, ax = plt.subplots(figsize=(10, 7))

    # Alváz kontúrja
    car_x = [-b, a, a, -b, -b]
    car_y = [-w / 2, -w / 2, w / 2, w / 2, -w / 2]
    ax.plot(car_x, car_y, "k-", lw=2, label="Alváz kontúrja")

    # Tengelyvonalak (Súlyponti origó)
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.7)

    for idx, (df_deg, dr_deg) in enumerate(steering_pairs_deg):
        delta_f = np.radians(df_deg)
        delta_r = np.radians(dr_deg)

        diff = delta_f - delta_r

        if np.abs(np.sin(diff)) > 1e-4:
            # Kinematikai sebességek a modellből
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

            # Súlyponti gyorsuláskomponensek
            ax_s = -v_calc * psi_dot
            ay_s = u_calc * psi_dot

            # Rácspontok gyorsulásmezője az alvázon (psi_ddot = 0 feltételezéssel az adott ponthoz)
            ax_p = ax_s - (psi_dot**2) * X
            ay_p = ay_s - (psi_dot**2) * Y
            a_total = np.sqrt(ax_p**2 + ay_p**2)

            # Min és Max helyek megkeresése AZ ALVÁZON BELÜLI 100x100-AS RÁCSOS TERÜLETEN
            min_idx = np.unravel_index(np.argmin(a_total), a_total.shape)
            max_idx = np.unravel_index(np.argmax(a_total), a_total.shape)

            color = colors[idx]
            pair_label = f"Pár {idx+1}: $\\delta_f$={df_deg:.1f}°, $\\delta_r$={dr_deg:.1f}°"

            # Min pontok kirajzolása (O)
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

            # Max pontok kirajzolása (X)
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

    # Tengely beállítások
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

    # Jelmagyarázat elhelyezése az ábrán kívül
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.show()