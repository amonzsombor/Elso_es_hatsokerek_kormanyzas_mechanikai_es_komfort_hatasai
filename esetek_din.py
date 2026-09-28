import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# Geometriai paraméterek
# ==========================================
L = 3.0
w = 1.8
a = 1.2
b = L - a

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0
Y_driver = w / 4.0

# ==========================================
# Tömeg és tehetetlenségi nyomaték
# ==========================================
m_s = 1900.0
m_F = 29.0
m_R = 29.0
m = m_s + m_F + m_R
theta_s = 3300.0
theta_F = 2.32
theta_R = 2.32

theta = (theta_s+ (theta_R + m_R * b**2)+ (theta_F + m_F * a**2))

# ==========================================
# FELHASZNÁLÓI BEMENETEK
# ==========================================
F_F = 0.0
F_R = 5000.0

# ==========================================
# Időintegrálás
# ==========================================
dt = 0.01
t_max = 1.0
t = np.arange(0.0, t_max + dt, dt)

#Kormányszög 
delta_F_deg = np.linspace(0.1, 45.0, 500)
delta_R_deg = np.linspace(-25.0, 25.0, 500)
meshgrid_F, meshgrid_R = np.meshgrid(np.radians(delta_F_deg),np.radians(delta_R_deg),)

deg_F_grid = np.degrees(meshgrid_F)
deg_R_grid = np.degrees(meshgrid_R)

# ==========================================
# DINAMIKAI MOZGÁSEGYENLETEK
# ==========================================
def dinamika_derivalt(allapot, delta_F, delta_R, F_F, F_R):
    u, v, omega, psi = allapot

    F_x = F_R * np.cos(delta_R) + F_F * np.cos(delta_F)
    F_y = F_R * np.sin(delta_R) + F_F * np.sin(delta_F)

    epsilon_z = (F_F * a * np.sin(delta_F)- F_R * b * np.sin(delta_R)) / theta
    u_dot = F_x / m + v * omega
    v_dot = F_y / m - u * omega
    omega_dot = epsilon_z
    psi_dot = omega

    return np.array([u_dot, v_dot, omega_dot, psi_dot])

# ==========================================
# RK4 EGYETLEN PONTRA
# ==========================================
def rk4_lepes(allapot, dt, delta_F, delta_R, F_F, F_R):
    k1 = dinamika_derivalt(allapot, delta_F, delta_R, F_F, F_R)
    k2 = dinamika_derivalt(allapot + 0.5 * dt * k1,delta_F,delta_R,F_F,F_R,)
    k3 = dinamika_derivalt(allapot + 0.5 * dt * k2,delta_F,delta_R,F_F,F_R,)
    k4 = dinamika_derivalt(allapot + dt * k3,delta_F,delta_R,F_F,F_R,)

    return allapot + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

# ==========================================
# VEKTORIZÁLT RK4 A TELJES RÁCSRA
# ==========================================
def dinamikus_racs(V_kmh, delta_F, delta_R, F_F, F_R):
    """
    A teljes 500x500-as kormányszög-rács nem-stacioner
    szimulációja. Minden rácspont saját állapotot kap,
    de a számítás NumPy-tömbökkel történik.
    """
    u = np.full_like(delta_F, V_kmh / 3.6, dtype=float)
    v = np.zeros_like(delta_F, dtype=float)
    omega = np.zeros_like(delta_F, dtype=float)
    psi = np.zeros_like(delta_F, dtype=float)

    sin_F = np.sin(delta_F)
    cos_F = np.cos(delta_F)
    sin_R = np.sin(delta_R)
    cos_R = np.cos(delta_R)

    F_x = F_R * cos_R + F_F * cos_F
    F_y = F_R * sin_R + F_F * sin_F
    epsilon_z = (F_F * a * sin_F- F_R * b * sin_R) / theta

    # Az erők és a szöggyorsulás állandók,
    # csak az állapotváltozók időfüggők.
    for _ in range(1, len(t)):
        k1_u = F_x / m + v * omega
        k1_v = F_y / m - u * omega
        k1_o = epsilon_z
        k1_p = omega

        u2 = u + 0.5 * dt * k1_u
        v2 = v + 0.5 * dt * k1_v
        o2 = omega + 0.5 * dt * k1_o

        k2_u = F_x / m + v2 * o2
        k2_v = F_y / m - u2 * o2
        k2_o = epsilon_z
        k2_p = o2

        u3 = u + 0.5 * dt * k2_u
        v3 = v + 0.5 * dt * k2_v
        o3 = omega + 0.5 * dt * k2_o

        k3_u = F_x / m + v3 * o3
        k3_v = F_y / m - u3 * o3
        k3_o = epsilon_z
        k3_p = o3

        u4 = u + dt * k3_u
        v4 = v + dt * k3_v
        o4 = omega + dt * k3_o

        k4_u = F_x / m + v4 * o4
        k4_v = F_y / m - u4 * o4
        k4_o = epsilon_z
        k4_p = o4

        u += (dt / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u) 
        v += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        omega += (dt / 6.0) * (k1_o + 2.0 * k2_o + 2.0 * k3_o + k4_o)
        psi += (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)

    a_sx = F_x / m
    a_sy = F_y / m

    # Sofőr pontjának gyorsulása:
    # a_P = a_S + eps x r + omega x (omega x r)
    ax_driver = (a_sx- X_driver * omega**2- Y_driver * epsilon_z)
    ay_driver = (a_sy- Y_driver * omega**2+ X_driver * epsilon_z)
    a_total_driver = np.sqrt(ax_driver**2 + ay_driver**2)

    # Pillanatnyi sebességpólus csak omega != 0 esetén.
    omega_safe = np.where(
        np.abs(omega) > 1e-10,
        omega,
        np.nan,
    )
    x_P = -v / omega_safe
    y_P = u / omega_safe
    R = np.sqrt(x_P**2 + y_P**2)

    # A kinematikai jelölés analógiájára a jármű sebességirányának
    # szöge. A célillesztésnél ennek nagyságát használjuk,
    # mert a hátsó erő önálló előjelével a fordulási irány megfordulhat.
    delta_veh_signed = np.arctan2(v, u)
    delta_veh_abs = np.abs(delta_veh_signed)

    return {
        'u': u,
        'v': v,
        'omega': omega,
        'psi': psi,
        'epsilon_z': epsilon_z,
        'a_sx': a_sx,
        'a_sy': a_sy,
        'ax_driver': ax_driver,
        'ay_driver': ay_driver,
        'a_total_driver': a_total_driver,
        'delta_veh_signed': delta_veh_signed,
        'delta_veh_abs': delta_veh_abs,
        'x_P': x_P,
        'y_P': y_P,
        'R': R,
    }


# ==========================================
# ESET VIZSGÁLATA
# ==========================================
def vizsgal_eset(V_kmh, cel_deltak_deg, csak_ellenfazis=True):
    V_ms = V_kmh / 3.6

    print("\n==================================================================")
    print(f"VIZSGÁLAT: V = {V_kmh} km/h ({V_ms:.2f} m/s)")
    if csak_ellenfazis:
        print("Kormányzás: csak ellenfázis (delta_R <= 0)")
    else:
        print("Kormányzás: minden delta_R")

    data = dinamikus_racs(
        V_kmh,
        meshgrid_F,
        meshgrid_R,
        F_F,
        F_R,
    )

    if csak_ellenfazis:
        valid_mask = meshgrid_R <= 0.0
    else:
        valid_mask = np.ones_like(meshgrid_R, dtype=bool)

    valid_mask &= np.isfinite(data['R'])

    eredmenyek = {}

    for cel_d in cel_deltak_deg:
        delta_mask = valid_mask & (
            np.abs(
                np.degrees(data['delta_veh_abs']) - cel_d
            ) < 0.2
        )

        if not np.any(delta_mask):
            print(
                f"  -> Cél |delta_veh| = {cel_d}°: "
                "Nem található érvényes dinamikus megoldás!"
            )
            continue

        idx = np.where(delta_mask)

        eredmenyek[cel_d] = {
            'd_F': np.degrees(meshgrid_F[idx]),
            'd_R': np.degrees(meshgrid_R[idx]),
            'delta_veh_signed': np.degrees(
                data['delta_veh_signed'][idx]
            ),
            'ay': np.abs(data['ay_driver'][idx]),
            'R': data['R'][idx],
            'xP': data['x_P'][idx],
            'a_sy': data['a_sy'][idx],
        }

        print(
            f"  -> Cél |delta_veh| = {cel_d}°: "
            f"{len(idx[0])} érvényes rácspont"
        )

    return eredmenyek, data


# ==========================================
# FŐPROGRAM
# ==========================================
if __name__ == '__main__':

    # ----------------------------------------------------
    # 1. ESET: V = 10 km/h, |delta| = 30°, minimális R
    # ----------------------------------------------------
    res1, data1 = vizsgal_eset(
        V_kmh=10,
        cel_deltak_deg=[30],
        csak_ellenfazis=True,
    )

    if 30 in res1:
        data = res1[30]
        min_R_idx = np.argmin(data['R'])

        print("\n1. ESET EREDMÉNYE (V = 10 km/h, |delta| = 30°):")
        print(
            f"  Minimális kanyarodási sugár (R_min): "
            f"{data['R'][min_R_idx]:.3f} m"
        )
        print(
            f"  Optimális d_F: {data['d_F'][min_R_idx]:.2f}°"
        )
        print(
            f"  Optimális d_R: {data['d_R'][min_R_idx]:.2f}°"
        )
        print(
            f"  Tényleges delta előjellel: "
            f"{data['delta_veh_signed'][min_R_idx]:.3f}°"
        )
        print(
            f"  Sebességpólus x_P: "
            f"{data['xP'][min_R_idx]:.3f} m"
        )

    # ----------------------------------------------------
    # 2. ESET: V = 50 km/h, |delta| = 5° és 10°
    # ----------------------------------------------------
    res2, data2 = vizsgal_eset(
        V_kmh=50,
        cel_deltak_deg=[5, 10],
        csak_ellenfazis=True,
    )

    if 5 in res2 and 10 in res2:
        idx5 = np.argmin(res2[5]['ay'])
        idx10 = np.argmin(res2[10]['ay'])

        print("\n2. ESET EREDMÉNYE (V = 50 km/h, |delta| = 5° és 10°):")
        print(
            f"  |Delta| = 5° -> Min ay: "
            f"{res2[5]['ay'][idx5]:.3f} m/s² | "
            f"d_F: {res2[5]['d_F'][idx5]:.2f}° | "
            f"d_R: {res2[5]['d_R'][idx5]:.2f}°"
        )
        print(
            f"  |Delta| = 10° -> Min ay: "
            f"{res2[10]['ay'][idx10]:.3f} m/s² | "
            f"d_F: {res2[10]['d_F'][idx10]:.2f}° | "
            f"d_R: {res2[10]['d_R'][idx10]:.2f}°"
        )

    # ----------------------------------------------------
    # 3. ESET: V = 90 km/h, |delta| = 1° és 5°
    # ----------------------------------------------------
    res3, data3 = vizsgal_eset(
        V_kmh=90,
        cel_deltak_deg=[1, 5],
        csak_ellenfazis=False,
    )

    if 1 in res3 and 5 in res3:
        idx1 = np.argmin(res3[1]['ay'])
        idx5 = np.argmin(res3[5]['ay'])

        print("\n3. ESET EREDMÉNYE (V = 90 km/h, |delta| = 1° és 5°):")
        print(
            f"  |Delta| = 1° -> Min ay: "
            f"{res3[1]['ay'][idx1]:.3f} m/s² | "
            f"d_F: {res3[1]['d_F'][idx1]:.2f}° | "
            f"d_R: {res3[1]['d_R'][idx1]:.2f}°"
        )
        print(
            f"  |Delta| = 5° -> Min ay: "
            f"{res3[5]['ay'][idx5]:.3f} m/s² | "
            f"d_F: {res3[5]['d_F'][idx5]:.2f}° | "
            f"d_R: {res3[5]['d_R'][idx5]:.2f}°"
        )

    # ----------------------------------------------------
    # 4. ESET: V = 130 km/h, |delta| = 1°
    # ----------------------------------------------------
    res4, data4 = vizsgal_eset(
        V_kmh=130,
        cel_deltak_deg=[1],
        csak_ellenfazis=False,
    )

    if 1 in res4:
        idx1 = np.argmin(res4[1]['ay'])

        print("\n4. ESET EREDMÉNYE (V = 130 km/h, |delta| = 1°):")
        print(
            f"  |Delta| = 1° -> Min ay: "
            f"{res4[1]['ay'][idx1]:.3f} m/s² | "
            f"d_F: {res4[1]['d_F'][idx1]:.2f}° | "
            f"d_R: {res4[1]['d_R'][idx1]:.2f}°"
        )

    # ====================================================
    # ÁBRÁK - az eredeti kinematikus kód 4 ábrás felépítése
    # megmarad, de a Z-adatok már a dinamikai modellből jönnek.
    # ====================================================

    # 1. GRAFIKON: R felület, V = 10 km/h
    Z1 = data1['R'].copy()
    Z1[~np.isfinite(Z1)] = np.nan

    fig1 = plt.figure(figsize=(9, 7))
    ax1 = fig1.add_subplot(111, projection='3d')
    ax1.plot_surface(
        deg_F_grid,
        deg_R_grid,
        Z1,
        cmap='viridis_r',
        alpha=0.75,
        rcount=100,
        ccount=100,
    )

    if 30 in res1:
        ax1.plot(
            res1[30]['d_F'],
            res1[30]['d_R'],
            res1[30]['R'],
            'r-',
            linewidth=3.5,
            label='|delta| = 30°',
        )
    ax1.set_title('1. Eset: R felület (V=10 km/h)', pad=12)
    ax1.set_xlabel('delta_F [°]', labelpad=8)
    ax1.set_ylabel('delta_R [°]', labelpad=8)
    ax1.set_zlabel('R [m]', labelpad=8)
    if 30 in res1:
        ax1.legend()
    plt.tight_layout()

    # 2. GRAFIKON: ay felület, V = 50 km/h
    Z2 = np.abs(data2['ay_driver']).copy()
    Z2[meshgrid_R > 0] = np.nan

    fig2 = plt.figure(figsize=(9, 7))
    ax2 = fig2.add_subplot(111, projection='3d')
    ax2.plot_surface(
        deg_F_grid,
        deg_R_grid,
        Z2,
        cmap='plasma',
        alpha=0.75,
        rcount=100,
        ccount=100,
    )

    if 5 in res2:
        ax2.plot(
            res2[5]['d_F'],
            res2[5]['d_R'],
            res2[5]['ay'],
            'c-',
            linewidth=3.5,
            label='|delta| = 5°',
        )
    if 10 in res2:
        ax2.plot(
            res2[10]['d_F'],
            res2[10]['d_R'],
            res2[10]['ay'],
            'g-',
            linewidth=3.5,
            label='|delta| = 10°',
        )
    ax2.set_title('2. Eset: ay felület (V=50 km/h)', pad=12)
    ax2.set_xlabel('delta_F [°]', labelpad=8)
    ax2.set_ylabel('delta_R [°]', labelpad=8)
    ax2.set_zlabel('ay_sofőr [m/s²]', labelpad=8)
    if 5 in res2 or 10 in res2:
        ax2.legend()
    plt.tight_layout()

    # 3. GRAFIKON: ay felület, V = 90 km/h
    Z3 = np.abs(data3['ay_driver']).copy()
    Z3[np.abs(meshgrid_R) > np.radians(25.0)] = np.nan

    fig3 = plt.figure(figsize=(9, 7))
    ax3 = fig3.add_subplot(111, projection='3d')
    ax3.plot_surface(
        deg_F_grid,
        deg_R_grid,
        Z3,
        cmap='magma',
        alpha=0.75,
        rcount=100,
        ccount=100,
    )

    if 1 in res3:
        ax3.plot(
            res3[1]['d_F'],
            res3[1]['d_R'],
            res3[1]['ay'],
            'c-',
            linewidth=3.5,
            label='|delta| = 1°',
        )
    if 5 in res3:
        ax3.plot(
            res3[5]['d_F'],
            res3[5]['d_R'],
            res3[5]['ay'],
            'g-',
            linewidth=3.5,
            label='|delta| = 5°',
        )
    ax3.set_title('3. Eset: ay felület (V=90 km/h)', pad=12)
    ax3.set_xlabel('delta_F [°]', labelpad=8)
    ax3.set_ylabel('delta_R [°]', labelpad=8)
    ax3.set_zlabel('ay_sofőr [m/s²]', labelpad=8)
    if 1 in res3 or 5 in res3:
        ax3.legend()
    plt.tight_layout()

    # 4. GRAFIKON: ay felület, V = 130 km/h
    Z4 = np.abs(data4['ay_driver']).copy()

    fig4 = plt.figure(figsize=(9, 7))
    ax4 = fig4.add_subplot(111, projection='3d')
    ax4.plot_surface(
        deg_F_grid,
        deg_R_grid,
        Z4,
        cmap='magma',
        alpha=0.75,
        rcount=100,
        ccount=100,
    )

    if 1 in res4:
        ax4.plot(
            res4[1]['d_F'],
            res4[1]['d_R'],
            res4[1]['ay'],
            'm-',
            linewidth=3.5,
            label='|delta| = 1°',
        )
    ax4.set_title('4. Eset: ay felület (V=130 km/h)', pad=12)
    ax4.set_xlabel('delta_F [°]', labelpad=8)
    ax4.set_ylabel('delta_R [°]', labelpad=8)
    ax4.set_zlabel('ay_sofőr [m/s²]', labelpad=8)
    if 1 in res4:
        ax4.legend()
    plt.tight_layout()

    plt.show()
