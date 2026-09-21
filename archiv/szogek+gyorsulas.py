import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as opt
from matplotlib.patches import Rectangle

# ==========================================
# 1. Geometriai Paraméterek 
# ==========================================
L = 3.0   # Alváz hossz [m]
w = 1.8   # Alváz szélesség [m]
a = 1.2   # Súlypont - első tengely távolsága [m]
b = L - a # Súlypont - hátsó tengely távolsága [m] (1.8 m)

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m

# Megadott delta szögek célértékek [fok]
delta = [5, 15, 45]

# 5 kiválasztott (u, v) sebességkombináció [m/s]
uv_pairs = [
    (8.33, 0.2),   # 30 km/h
    (13.89, 0.4),  # 50 km/h
    (25.0, 1.2),   # 90 km/h
    (36.11, 1.8),  # 130 km/h
]


def compute_kinematics(delta_F, delta_R, u, v, psi=0.0):
    diff = delta_F - delta_R
    eps = 1e-4
    
    sin_diff = np.sin(diff)
    if np.abs(sin_diff) < eps:
        sin_diff = np.sign(sin_diff) * eps if sin_diff != 0 else eps

    denom_geom = a * np.cos(delta_F) * np.sin(psi + delta_R) + b * np.cos(delta_R) * np.sin(psi + delta_F)
    if np.abs(denom_geom) < eps:
        denom_geom = np.sign(denom_geom) * eps if denom_geom != 0 else eps

    denom_psi = (np.sin(psi) + np.cos(psi)**2) * denom_geom
    if np.abs(denom_psi) < eps:
        denom_psi = np.sign(denom_psi) * eps if denom_psi != 0 else eps

    psi_dot_calc = ((u + v * np.cos(psi)) * sin_diff) / denom_psi
    
    num_xS = b * np.cos(delta_R) * np.cos(psi + delta_F) + a * np.cos(delta_F) * np.cos(psi + delta_R)
    dot_xS = psi_dot_calc * (num_xS / sin_diff)

    num_yS = b * np.cos(delta_R) * np.sin(psi + delta_F) + a * np.cos(delta_F) * np.sin(psi + delta_R)
    dot_yS = psi_dot_calc * (num_yS / sin_diff)

    delta = np.arctan((b*np.tan(delta_F) + a*np.tan(delta_R)) / (a + b))

    return psi_dot_calc, dot_xS, dot_yS, delta




# ==========================================
# 3. Számítás és Optimalizáció
# ==========================================
print("=" * 90)
print(f"{'u [m/s]':<8} | {'v [m/s]':<8} | {'psi_dot [rad/s]':<16} | {'Opt. d_F [deg]':<14} | {'Opt. d_R [deg]':<14} | {'a_sofőr [m/s²]':<14}")
print("-" * 90)

results = []
v_threshold_ms = 60.0 / 3.6  # ~16.67 m/s

for u, v in uv_pairs:
    if u < v_threshold_ms:
        delta_F_bounds = (np.radians(0.1), np.radians(45.0))
        delta_R_bounds = (np.radians(-25.0), np.radians(-0.1))
    else:
        delta_F_bounds = (np.radians(0.0), np.radians(45.0))
        delta_R_bounds = (np.radians(0.0), np.radians(25.0))

    bounds = [delta_F_bounds, delta_R_bounds]

# ==========================================
# 5. Kormányszögek és metszéspontok kirajzolása (Grafikon 2)
# ==========================================
fig2, ax2 = plt.subplots(figsize=(10, 8))

body1 = Rectangle((-b - 0.5, -0.3), 1.0, 0.6, fill=False, ec="black", lw=1, linestyle="-")
body2 = Rectangle((a - 0.5, -0.3), 1.0, 0.6, fill=False, ec="black", lw=1, linestyle="-")
ax2.add_patch(body1)
ax2.add_patch(body2)

ax2.plot([-b, a], [0, 0], color="black", linestyle="-", linewidth=2, label="Alváz")

colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
wheel_len = 0.8
MAX_DISTANCE = 50.0  # Maximális távolság a metszéspont kirajzolásához [m]

for idx, res in enumerate(results):
    dF_rad = np.radians(res['dF_deg'])
    dR_rad = np.radians(res['dR_deg'])
    c = colors[idx]
    
    xF_end = a + wheel_len * np.cos(dF_rad)
    yF_end = 0 + wheel_len * np.sin(dF_rad)
    ax2.plot([a, xF_end], [0, yF_end], color=c, linewidth=2, 
             label=fr"$\delta_F$={res['dF_deg']:.1f}°, $\delta_R$={res['dR_deg']:.1f}° ({res['u']:.0f}m/s)")

    xR_end = -b + wheel_len * np.cos(dR_rad)
    yR_end = 0 + wheel_len * np.sin(dR_rad)
    ax2.plot([-b, xR_end], [0, yR_end], color=c, linewidth=2)

    nF_x = -np.sin(dF_rad)
    nF_y = np.cos(dF_rad)
    
    nR_x = -np.sin(dR_rad)
    nR_y = np.cos(dR_rad)

    if nF_y < 0:
        nF_x, nF_y = -nF_x, -nF_y
    if nR_y < 0:
        nR_x, nR_y = -nR_x, -nR_y

    A = np.array([[nF_x, -nR_x], [nF_y, -nR_y]])
    b_vec = np.array([-b - a, 0])

    if np.abs(np.linalg.det(A)) > 1e-5:
        t = np.linalg.solve(A, b_vec)
        t1 = t[0]
        t2 = t[1]

        P_int_x = a + t1 * nF_x
        P_int_y = 0 + t1 * nF_y

        dist = np.sqrt(P_int_x**2 + P_int_y**2)

        if dist <= MAX_DISTANCE and t1 > 0 and t2 > 0:
            ax2.plot([a, P_int_x], [0, P_int_y], color=c, linestyle="--", alpha=0.6, linewidth=1.2)
            ax2.plot([-b, P_int_x], [0, P_int_y], color=c, linestyle="--", alpha=0.6, linewidth=1.2)
            ax2.scatter(P_int_x, P_int_y, color=c, s=50, zorder=5)
        else:
            far_len = 15.0
            ax2.plot([a, a + far_len * nF_x], [0, 0 + far_len * nF_y], color=c, linestyle="--", alpha=0.3, linewidth=1.0)
            ax2.plot([-b, -b + far_len * nR_x], [0, 0 + far_len * nR_y], color=c, linestyle="--", alpha=0.3, linewidth=1.0)

ax2.set_aspect("equal")
ax2.set_xlabel("X pozíció [m]", fontsize=11)
ax2.set_ylabel("Y pozíció [m]", fontsize=11)
ax2.set_title(r"Optimalizált kormányszögek ($\delta_F, \delta_R$) az első és hátsó tengelyen", fontsize=12)
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, title="Kormányszög párok")

plt.tight_layout()
plt.show()
