import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# geometriai paraméterek
L = 3.0   # Alváz hossz [m]
w = 1.8   # Alváz szélesség [m]
a = 1.2   # Súlypont - első tengely távolsága [m]
b = L - a # Súlypont - hátsó tengely távolsága [m] (1.8 m)

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m

V = np.array([50/3.6, 90/3.6, 130/3.6]) # m/s
delta = np.array([5, 15, 45])            # fok

# Feltétel
v_threshold_ms = 60.0 / 3.6  # ~16.67 m/s


# Zárt alakú kinematikai modell (szánkó/korcsolya kényszerek, előírt V sebesség)
def kinematika(V, delta_F, delta_R):
    delta = np.arctan((b*np.tan(delta_F) + a*np.tan(delta_R)) / (a + b))  # eredő kormányszög
    u = V * np.cos(delta)                                                 # hosszirányú sebesség
    v = V * np.sin(delta)                                                 # keresztirányú sebesség
    psi_dot = u * (np.tan(delta_F) - np.tan(delta_R)) / (a + b)           # legyezési szögsebesség
    return delta, u, v, psi_dot


# Gyorsulás a test (X, Y) pontjában, állandósult állapotban (u_dot = v_dot = psi_ddot = 0)
def gyorsulas(u, v, psi_dot, X, Y):
    ax_p = -v*psi_dot - X*psi_dot**2
    ay_p =  u*psi_dot - Y*psi_dot**2
    return ax_p, ay_p, np.sqrt(ax_p**2 + ay_p**2)


if __name__ == "__main__":
    for V_elem in V:
        for delta_elem in delta:
            # Kis sebességnél ellenfázisú, nagy sebességnél azonos fázisú hátsókerék-kormányzás
            if V_elem < v_threshold_ms:
                delta_f_bounds = (0.1, 45.0)
                delta_r_bounds = (-25.0, -0.1)
            else:
                delta_f_bounds = (0.0, 45.0)
                delta_r_bounds = (0.0, 25.0)

            # rács generálása és átváltása radiánba
            delta_F_vec = np.radians(np.linspace(delta_f_bounds[0], delta_f_bounds[1], 101))
            delta_R_vec = np.radians(np.linspace(delta_r_bounds[0], delta_r_bounds[1], 101))
            meshgrid_delta_F, meshgrid_delta_R = np.meshgrid(delta_F_vec, delta_R_vec)

            # Eredő delta, sebességkomponensek és szögsebesség minden kormányszög-párra
            calculated_delta_rad, u, v, psi_dot = kinematika(V_elem, meshgrid_delta_F, meshgrid_delta_R)
            calculated_delta_deg = np.degrees(calculated_delta_rad)

            #sofőrre ható gyorsulás
            asx_driver, asy_driver, as_driver = gyorsulas(u, v, psi_dot, X_driver, Y_driver)

            # kiírás
            print(f"\n==================================================================")
            print(f"Eredmények: V = {V_elem * 3.6:.2f} km/h, cél delta = {delta_elem}°")

            # azok a kombinációk, amelyek az adott delta_elem-hez közel esnek
            tolerance = 0.5
            matching_indices = np.argwhere(np.abs(calculated_delta_deg - delta_elem) <= tolerance)

            print(f"\n--- Talált kombinációk a cél delta = {delta_elem}° megközelítésére: ---")
            if len(matching_indices) > 0:
                for idx in matching_indices[:5]: # Az első 5 illeszkedő pár kiírása
                    r, c = idx
                    df_val = np.degrees(meshgrid_delta_F[r, c])
                    dr_val = np.degrees(meshgrid_delta_R[r, c])
                    calc_val = calculated_delta_deg[r, c]
                    print(f"delta_F: {df_val:6.2f}° | delta_R: {dr_val:6.2f}° => Eredő: {calc_val:6.2f}°, "
                          f"u = {u[r, c]:.2f} m/s, v = {v[r, c]:.2f} m/s, psi_dot = {psi_dot[r, c]:.3f} rad/s, "
                          f"Gyorsulás: {as_driver[r, c]:.2f} m/s²")
            else:
                print("A megadott tartományban nem található ilyen eredő kormányszög.")


            #Felület a sofőrre ható gyorsulásról
            deg_F = np.degrees(meshgrid_delta_F)
            deg_R = np.degrees(meshgrid_delta_R)

            fig = plt.figure(figsize=(10, 7))
            ax = fig.add_subplot(111, projection='3d')

            # Felület kirajzolása
            surf = ax.plot_surface(deg_F, deg_R, as_driver, cmap=cm.viridis, edgecolor='none', alpha=0.85)

            # Címkék és tengelyek beállítása
            ax.set_title(f"Vezetői gyorsulás (V = {V_elem*3.6:.0f} km/h, cél delta = {delta_elem}°)")
            ax.set_xlabel('delta_F [°]')
            ax.set_ylabel('delta_R [°]')
            ax.set_zlabel('as_driver [m/s²]')

            # Színskála (Colorbar) hozzáadása
            fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Gyorsulás [m/s²]')

            z_max = min(10 * 9.81, np.nanmax(as_driver))
            ax.set_zlim(0, z_max)

            plt.tight_layout()
            plt.show()
