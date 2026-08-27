import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk

# ==================================================
# Paraméterek (SI mértékegységekben: méter, másodperc)
# ==================================================
L = 3.0  # body-length [m]
w = 1.8  # body-width [m]
a = 1.2  # [m]
b = L - a  # [m]
dt = 0.01

# ==================================================
# Kezdeti állapot és mentett előző értékek
# ==================================================
xs, ys, psi = b, w / 2.0, 0.0
xs_dot, ys_dot, psi_dot = 0.0, 0.0, 0.0

# Az u_dot, v_dot és psi_ddot kiszámításához szükséges előző értékek
u_old = 10.0
v_old = 0.0
psi_dot_old = 0.0

# ==================================================
# Matematikai modell (Doksi szerint + nullával osztás védelem)
# ==================================================
def lagrange(q, q_dot, delta_f, delta_r, v, u):
    xs_val, ys_val, psi_val = q
    
    diff = delta_f - delta_r
    
    # Nullával való osztás elleni védelem egyenes haladásnál vagy azonos kormányszögeknél
    if np.abs(np.sin(diff)) < 1e-6:
        psi_dot_new = 0.0
        xs_dot_new = u * np.cos(psi_val) - v * np.sin(psi_val)
        ys_dot_new = u * np.sin(psi_val) + v * np.cos(psi_val)
    else:
        den = (np.sin(psi_val) + np.cos(psi_val)**2) * (
            a * np.cos(delta_f) * np.sin(psi_val + delta_r) + 
            b * np.cos(delta_r) * np.sin(psi_val + delta_f)
        )
        
        if np.abs(den) < 1e-6:
            psi_dot_new = 0.0
        else:
            psi_dot_new = (u + v * np.cos(psi_val)) * np.sin(diff) / den
            
        xs_dot_new = psi_dot_new * (
            (b * np.cos(delta_r) * np.cos(psi_val + delta_f) + 
             a * np.cos(delta_f) * np.cos(psi_val + delta_r)) / 
            np.sin(diff)
        )
        
        ys_dot_new = psi_dot_new * (
            (b * np.cos(delta_r) * np.sin(psi_val + delta_f) + 
             a * np.cos(delta_f) * np.sin(psi_val + delta_r)) / 
            np.sin(diff)
        )

    return np.array([xs_dot_new, ys_dot_new, psi_dot_new])

# ==================================================
# GUI és Grafika
# ==================================================
root = tk.Tk()
root.title("Jármű gyorsulásmező hőtérkép")

# Ábra létrehozása
fig, ax = plt.subplots(figsize=(8, 6))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

# Slider panel
control_frame = tk.Frame(root)
control_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)

slider_u = tk.Scale(control_frame, from_=-50, to=50, orient=tk.HORIZONTAL, label="u (hossz. sebesség [m/s])", resolution=0.1, command=lambda x: update_plot())
slider_u.set(10.0)
slider_u.pack(side=tk.LEFT, expand=True, fill=tk.X)

slider_v = tk.Scale(control_frame, from_=-50, to=50, orient=tk.HORIZONTAL, label="v (kereszt. sebesség [m/s])", resolution=0.1, command=lambda x: update_plot())
slider_v.set(0.0)
slider_v.pack(side=tk.LEFT, expand=True, fill=tk.X)

slider_df = tk.Scale(control_frame, from_=-30, to=30, orient=tk.HORIZONTAL, label="delta_f (fok)", resolution=0.5, command=lambda x: update_plot())
slider_df.set(5.0)
slider_df.pack(side=tk.LEFT, expand=True, fill=tk.X)

slider_dr = tk.Scale(control_frame, from_=-30, to=30, orient=tk.HORIZONTAL, label="delta_r (fok)", resolution=0.5, command=lambda x: update_plot())
slider_dr.set(0.0)
slider_dr.pack(side=tk.LEFT, expand=True, fill=tk.X)

# 100x100-as rács a test saját koordináta-rendszerében (S súlyponti origóval)
grid_x = np.linspace(-b, a, 100)
grid_y = np.linspace(-w/2, w/2, 100)
X, Y = np.meshgrid(grid_x, grid_y)

# Kezdeti kirajzolás a színskálához
accel_grid = np.zeros((100, 100))
im = ax.imshow(accel_grid, extent=[-b, a, -w/2, w/2], origin='lower', cmap='jet', aspect='equal')
cbar = fig.colorbar(im, ax=ax, label="Gyorsulás nagysága [m/s²]")

# Autó körvonala 
body = Rectangle((-b, -w/2), L, w, fill=False, ec="black", lw=2)
ax.add_patch(body)

# Súlypont által felosztott részek jelölése fekete vonallal 
ax.axhline(0, color='black', linewidth=1)
ax.axvline(0, color='black', linewidth=1)

# Tengely határok és feliratok SI-ben
ax.set_xlim(-b, a)
ax.set_ylim(-w/2, w/2)
ax.set_xlabel("X [m]")
ax.set_ylabel("Y [m]")
ax.grid(True, linestyle='--', alpha=0.5)

# ==================================================
# Frissítési függvény 
# ==================================================
def update_plot():
    global xs_dot, ys_dot, psi_dot, xs, ys, psi
    global u_old, v_old, psi_dot_old

    # Slider értékek lekérése
    u_new = slider_u.get()
    v_new = slider_v.get()
    delta_f = np.radians(slider_df.get())
    delta_r = np.radians(slider_dr.get())

    # Jelenlegi állapot
    q = np.array([xs, ys, psi])
    q_dot_curr = np.array([xs_dot, ys_dot, psi_dot])
    
    try:
        # Modell futtatása
        q_dot_new = lagrange(q, q_dot_curr, delta_f, delta_r, v_new, u_new)

        # 1. Az alváz elfordulási szögsebessége és szöggyorsulása
        psi_dot_val = q_dot_new[2]
        psi_ddot = (psi_dot_val - psi_dot_old) / dt

        # 2. Lokális sebességváltozások véges különbséggel
        u_dot = (u_new - u_old) / dt
        v_dot = (v_new - v_old) / dt

        # 3. Súlypont gyorsulása a szakdolgozat (8)-(9) egyenletei alapján:
        ax_s = u_dot - v_new * psi_dot_val
        ay_s = v_dot + u_new * psi_dot_val

        # Globális sebességállapot frissítése
        xs_dot, ys_dot, psi_dot = q_dot_new

        # 4. Rácspontok gyorsulásmezője a merev test dinamikája alapján:
        ax_p = ax_s - psi_ddot * Y - (psi_dot_val**2) * X
        ay_p = ay_s + psi_ddot * X - (psi_dot_val**2) * Y
        a_ossz = np.sqrt(ax_p**2 + ay_p**2)

        # Állapotok elmentése a következő időlépésre
        u_old = u_new
        v_old = v_new
        psi_dot_old = psi_dot_val

        # Hőtérkép adatainak frissítése
        im.set_data(a_ossz)
        im.set_clim(vmin=np.min(a_ossz), vmax=np.max(a_ossz))

        # Ábra újrarajzolása
        canvas.draw_idle()
        
    except ZeroDivisionError:
        print("Hiba: Nullával való osztás a modellben. Ellenőrizze a kormányszögeket.")

# Kezdeti számítás és kirajzolás
update_plot()

root.mainloop()