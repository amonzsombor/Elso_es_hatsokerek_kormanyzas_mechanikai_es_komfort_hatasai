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

for V_elem in V:
    for delta_elem in delta:
        u = V_elem * np.cos(np.radians(delta_elem))
        v = V_elem * np.sin(np.radians(delta_elem))

        if V_elem < v_threshold_ms:
            delta_f_bounds = (0.1, 45.0)
            delta_r_bounds = (-25.0, -0.1)
        else:
            delta_f_bounds = (0.0, 45.0)
            delta_r_bounds = (0.0, 25.0)

        bounds = [delta_f_bounds, delta_r_bounds]

        # rács generálása és átváltása radiánba
        delta_F_vec = np.radians(np.linspace(delta_f_bounds[0], delta_f_bounds[1], 101))  
        delta_R_vec = np.radians(np.linspace(delta_r_bounds[0], delta_r_bounds[1], 101))
        meshgrid_delta_F, meshgrid_delta_R = np.meshgrid(delta_F_vec, delta_R_vec)

        # Származtatott eredő delta kiszámítása 
        calculated_delta_rad = np.atan((b*np.tan(meshgrid_delta_F) + a*np.tan(meshgrid_delta_R)) / (a + b))
        calculated_delta_deg = np.degrees(calculated_delta_rad)

        #sofőrre ható gyorsulás
        psi=0.0
        psi_dot = ((v * np.cos(psi) + u * np.sin(psi)) * np.sin(meshgrid_delta_F - meshgrid_delta_R)) / (    b * np.cos(meshgrid_delta_R) * np.sin(psi + meshgrid_delta_F)    + a * np.cos(meshgrid_delta_F) * np.sin(psi + meshgrid_delta_R))
        asx_driver = -v*psi_dot- X_driver*psi_dot**2
        asy_driver = u*psi_dot- Y_driver*psi_dot**2
        as_driver = np.sqrt(asx_driver**2 + asy_driver**2)

        # kiírás
        print(f"\n==================================================================")
        print(f"Eredmények a következő (u, v) sebességkombinációra: u = {u:.2f} m/s, v = {v:.2f} m/s, vagyis V={V_elem * 3.6:.2f} km/h")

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
                print(f"delta_F: {df_val:6.2f}° | delta_R: {dr_val:6.2f}° => Eredő: {calc_val:6.2f}°, Gyorsulás: {as_driver[r, c]:.2f} m/s²")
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

        plt.tight_layout()
        plt.show()
