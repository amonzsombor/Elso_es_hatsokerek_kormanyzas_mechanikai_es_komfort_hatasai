import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve

# ==========================================
# 1. Geometriai és üzemi paraméterek (FIX)
# ==========================================
a = 1.4  # Súlypont - első tengely távolsága [m]
b = 1.4  # Súlypont - hátsó tengely távolsága [m]

u = 12.0  # Előremeneti sebesség [m/s]
v = 0.5  # Oldalsebesség [m/s]
psi = np.radians(0.0)  # Globális orientációs szög (psi) [rad]

# Első kormányszög-vektor (delta_F)
delta_F_deg_vec = np.linspace(2.0, 20.0, 100)
delta_F_rad_vec = np.radians(delta_F_deg_vec)

# Különböző konstans psi_dot (kanyarodási szögsebesség) értékek [rad/s]
psi_dot_targets = [0.25, 1, 5]

# ==========================================
# 2. Egyenlet felírása (eq:13)
# ==========================================
# eq:13 egyenlet átrendezve f(delta_R) = 0 alakra:
# psi_dot * (sin(psi) + cos^2(psi)) * [a*cos(delta_F)*sin(psi+delta_R) + b*cos(delta_R)*sin(psi+delta_F)]
# - (u + v*cos(psi)) * sin(delta_F - delta_R) = 0


def eq13_residual(delta_R, delta_F, psi_dot, a, b, u, v, psi):
    term_left = (u + v * np.cos(psi)) * np.sin(delta_F - delta_R)
    denom_factor = np.sin(psi) + (np.cos(psi) ** 2)
    geom_factor = a * np.cos(delta_F) * np.sin(psi + delta_R) + b * np.cos(
        delta_R
    ) * np.sin(psi + delta_F)

    term_right = psi_dot * denom_factor * geom_factor
    return term_left - term_right


# ==========================================
# 3. delta_R numerikus meghatározása
# ==========================================
plt.figure(figsize=(9, 6))

for psi_dot in psi_dot_targets:
    delta_R_deg_vec = []

    for delta_F in delta_F_rad_vec:
        # Kezdeti becslés fsolve-hoz
        delta_R_guess = delta_F - 0.1

        # delta_R gyökkeresése az eq:13 egyenlet alapján
        delta_R_sol = fsolve(
            eq13_residual,
            delta_R_guess,
            args=(delta_F, psi_dot, a, b, u, v, psi),
        )[0]
        delta_R_deg_vec.append(np.degrees(delta_R_sol))

    plt.plot(
        delta_F_deg_vec,
        delta_R_deg_vec,
        linewidth=2,
        label=f"$\\dot{{\\psi}} = {psi_dot}$ rad/s",
    )

# ==========================================
# 4. Grafikon kirajzolása (csak egy diagram)
# ==========================================
plt.axhline(0, color="black", linestyle=":", alpha=0.6)
plt.xlabel(r"Első kormányszög, $\delta_F$ [°]", fontsize=11)
plt.ylabel(r"Hátsó kormányszög, $\delta_R$ [°]", fontsize=11)
plt.title(
    r"Összetartozó $(\delta_F, \delta_R)$ kormányszög-párok az (eq:13) egyenlet alapján",
    fontsize=12,
)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(title="Kívánt szögsebesség", fontsize=10)
plt.tight_layout()
plt.show()