import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as opt

# ==========================================
# 1. Geometriai és Üzemi Paraméterek
# ==========================================
L = 3.0  # Alváz hossz [m]
w = 1.8  # Alváz szélesség [m]
a = 1.2  # Súlypont - első tengely távolsága [m]
b = L - a  # Súlypont - hátsó tengely távolsága [m] (1.8 m)

# Sofőr pozíciója a súlyponti koordináta-rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m

# Megadott szögsebesség célértékek [rad/s]
psi_dot_targets = [0.1, 0.5, 1.0]

# 5 kiválasztott (u, v) sebességkombináció [m/s]
# u: előremeneti sebesség, v: oldalsebesség
uv_pairs = [
    (5.0, 0.0),  # 18 km/h, lassú tiszta kanyarodás
    (10.0, 0.2),  # 36 km/h, kis oldalcsúszás
    (15.0, 0.5),  # 54 km/h, közepes tempó és oldalcsúszás
    (20.0, 0.8),  # 72 km/h, dinamikus haladás
    (25.0, 1.2),  # 90 km/h, nagy sebességű manőver
]


# ==========================================
# 2. Célfüggvény az optimalizációhoz
# ==========================================
def driver_accel_cost(angles, u, v, psi_dot):
    """Kiszámítja a sofőr helyén fellépő gyorsulást adott delta_f és delta_r mellett."""
    df, dr = angles

    diff = df - dr
    if np.abs(np.sin(diff)) < 1e-4:
        return 999.0  # Büntetés szingularitás esetén

    # Súlyponti gyorsulások
    ax_s = -v * psi_dot
    ay_s = u * psi_dot

    # Sofőr pozíciójában mérhető gyorsuláskomponensek
    ax_p = ax_s - (psi_dot**2) * X_driver
    ay_p = ay_s - (psi_dot**2) * Y_driver

    return np.sqrt(ax_p**2 + ay_p**2)


# ==========================================
# 3. Számítás és Optimalizáció
# ==========================================
print("=" * 90)
print("SOFŐRRE OPTIMALIZÁLT KORMÁNYSZÖGEK 5 (u, v) PÁR ÉS 3 psi_dot ESETÉN")
print("=" * 90)
print(
    f"{'u [m/s]':<8} | {'v [m/s]':<8} | {'psi_dot [rad/s]':<16} | {'Opt. df [deg]':<14} | {'Opt. dr [deg]':<14} | {'a_sofőr [m/s²]':<14}"
)
print("-" * 90)

results = []

for u, v in uv_pairs:
    for psi_dot in psi_dot_targets:

        # Első kormányszög korlátok: [-30°, 30°], Hátsó: [-20°, 20°]
        bounds = [
            (np.radians(-30), np.radians(30)),
            (np.radians(-20), np.radians(20)),
        ]
        initial_guess = [np.radians(10), np.radians(-5)]

        res = opt.minimize(
            driver_accel_cost,
            initial_guess,
            args=(u, v, psi_dot),
            bounds=bounds,
            method="L-BFGS-B",
        )

        df_opt_deg = np.degrees(res.x[0])
        dr_opt_deg = np.degrees(res.x[1])
        a_driver_min = res.fun

        print(
            f"{u:<8.1f} | {v:<8.1f} | {psi_dot:<16.1f} | {df_opt_deg:<14.2f} | {dr_opt_deg:<14.2f} | {a_driver_min:<14.4f}"
        )

        results.append({
            "u": u,
            "v": v,
            "psi_dot": psi_dot,
            "df_deg": df_opt_deg,
            "dr_deg": dr_opt_deg,
            "a_driver": a_driver_min,
        })

print("=" * 90)

# ==========================================
# 4. Vizualizáció: 5 sebességállapot összehasonlítása
# ==========================================
fig, ax = plt.subplots(figsize=(11, 6))

colors = plt.cm.viridis(np.linspace(0, 0.9, len(uv_pairs)))

for idx, (u, v) in enumerate(uv_pairs):
    sub_res = [r for r in results if r["u"] == u and r["v"] == v]
    psi_vals = [r["psi_dot"] for r in sub_res]
    acc_vals = [r["a_driver"] for r in sub_res]

    ax.plot(
        psi_vals,
        acc_vals,
        marker="o",
        linewidth=2,
        color=colors[idx],
        label=f"u={u:.0f} m/s, v={v:.1f} m/s",
    )

ax.set_xlabel("Szögsebesség $\\dot{\\psi}$ [rad/s]", fontsize=11)
ax.set_ylabel("Minimális sofőr gyorsulás $a_{\\text{sofőr}}$ [m/s²]", fontsize=11)
ax.set_title(
    "A sofőrre ható minimális gyorsulás az 5 kiválasztott sebességállapotban",
    fontsize=12,
)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(title="Sebességkombinációk", fontsize=9)

plt.tight_layout()
plt.show()