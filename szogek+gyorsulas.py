import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as opt

# ==========================================
# 1. Geometriai Paraméterek 
# ==========================================
L = 3.0  # Alváz hossz [m]
w = 1.8  # Alváz szélesség [m]
a = 1.2  # Súlypont - első tengely távolsága [m]
b = L - a  # Súlypont - hátsó tengely távolsága [m] (1.8 m)

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m

# Megadott szögsebesség célértékek [rad/s]
psi_dot_targets = [0.1, 0.5, 1.0]

# 5 kiválasztott (u, v) sebességkombináció [m/s]
uv_pairs = [
    (5.0, 0.0),   # 18 km/h
    (10.0, 0.2),  # 36 km/h
    (15.0, 0.5),  # 54 km/h
    (20.0, 0.8),  # 72 km/h
    (25.0, 1.2),  # 90 km/h
]


def compute_kinematics(delta_F, delta_R, u, v, psi=0.0):
    diff = delta_F - delta_R
    if np.abs(np.sin(diff)) < 1e-4:
        return None, None, None

    #psi dot nevezőjének egy része - így könyebb kezelni
    denom_geom = a * np.cos(delta_F) * np.sin(psi + delta_R) + b * np.cos(delta_R) * np.sin(psi + delta_F)
    if np.abs(denom_geom) < 1e-4:
        return None, None, None

    #psi dot nevezője
    denom_psi = (np.sin(psi) + np.cos(psi)**2) * denom_geom
    # psi_dot kiszámítása
    psi_dot_calc = ((u + v * np.cos(psi)) * np.sin(diff)) / denom_psi

    # dot_xS számlálója
    num_xS = b * np.cos(delta_R) * np.cos(psi + delta_F) + a * np.cos(delta_F) * np.cos(psi + delta_R)
    # dot_xs kiszámítása
    dot_xS = psi_dot_calc * (num_xS / np.sin(diff))

    # dot_yS számlálója
    num_yS = b * np.cos(delta_R) * np.sin(psi + delta_F) + a * np.cos(delta_F) * np.sin(psi + delta_R)
    # dot_ys kiszámítása
    dot_yS = psi_dot_calc * (num_yS / np.sin(diff))

    return psi_dot_calc, dot_xS, dot_yS


def driver_accel_cost(angles, u, v, target_psi_dot):

    delta_F, delta_R = angles

    psi_dot_calc, dot_xS, dot_yS = compute_kinematics(delta_F, delta_R, u, v, psi=0.0)

    if psi_dot_calc is None:
        return 999.0

    # Büntetés, ha a kiszámított szögsebesség eltér a célul kitűzött psi_dot értéktől
    psi_dot_error = (psi_dot_calc - target_psi_dot)**2

    # Súlyponti gyorsulások a levezetett sebességek és psi_dot alapján (dot u és dot v =0)
    a_sx = -v * psi_dot_calc
    a_sy = u * psi_dot_calc

    # Sofőr pozíciójára átszámított gyorsulás
    a_xp = a_sx - (psi_dot_calc**2) * X_driver
    a_yp = a_sy - (psi_dot_calc**2) * Y_driver

    a_driver = np.sqrt(a_xp**2 + a_yp**2)

    # A sofőr gyorsulása + a szögsebesség-illesztés hibájának súlyozása
    return a_driver + 1000.0 * psi_dot_error


# ==========================================
# 3. Számítás és Optimalizáció
# ==========================================
print("=" * 90)
print("=" * 90)
print(f"{'u [m/s]':<8} | {'v [m/s]':<8} | {'psi_dot [rad/s]':<16} | {'Opt. d_F [deg]':<14} | {'Opt. d_R [deg]':<14} | {'a_sofőr [m/s²]':<14}")
print("-" * 90)

# Kormányzási határok: d_R szigorúan +-5 fokra korlátozva!
bounds = [
    (np.radians(-45), np.radians(45)),  # Első kerék (delta_F)
    (np.radians(-10), np.radians(10)),    # Hátsó kerék (delta_R: +-10 fok)
]

results = []

for u, v in uv_pairs:
    for psi_dot in psi_dot_targets:
        initial_guess = [np.radians(10), np.radians(-2)]

        res = opt.minimize(
            driver_accel_cost,
            initial_guess,
            args=(u, v, psi_dot),
            bounds=bounds,
            method="L-BFGS-B"
        )

        dF_opt_deg = np.degrees(res.x[0])
        dR_opt_deg = np.degrees(res.x[1])
        a_driver_min = res.fun

        print(f"{u:<8.1f} | {v:<8.1f} | {psi_dot:<16.1f} | {dF_opt_deg:<14.2f} | {dR_opt_deg:<14.2f} | {a_driver_min:<14.4f}")

        results.append({
            'u': u, 'v': v, 'psi_dot': psi_dot,
            'dF_deg': dF_opt_deg, 'dR_deg': dR_opt_deg,
            'a_driver': a_driver_min
        })

print("=" * 90)

# ==========================================
# 4. Vizualizáció
# ==========================================
fig, ax = plt.subplots(figsize=(10, 6))

colors = plt.cm.viridis(np.linspace(0, 0.9, len(uv_pairs)))

for idx, (u, v) in enumerate(uv_pairs):
    sub_res = [r for r in results if r['u'] == u and r['v'] == v]
    psi_vals = [r['psi_dot'] for r in sub_res]
    acc_vals = [r['a_driver'] for r in sub_res]
    
    ax.plot(psi_vals, acc_vals, marker='o', linewidth=2, color=colors[idx], label=f"u={u:.0f} m/s, v={v:.1f} m/s")

ax.set_xlabel("Szögsebesség $\\dot{\\psi}$ [rad/s]", fontsize=11)
ax.set_ylabel("Minimális sofőr gyorsulás $a_{\\text{sofőr}}$ [m/s²]", fontsize=11)
ax.set_title("A sofőrre ható minimális gyorsulás", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(title="Sebességállapotok", fontsize=9)

plt.tight_layout()
plt.show()