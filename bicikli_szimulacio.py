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
# update_interval már nem kell, mert eseményvezérelt

# ==================================================
# Kezdeti állapot
# ==================================================
xs, ys, psi = b, w / 2.0, 0.0
xs_dot, ys_dot, psi_dot = 0.0, 0.0, 0.0

# ==================================================
# Matematikai modell 
# ==================================================
def lagrange(q, q_dot, delta_f, delta_r, v, u):
    xs_val, ys_val, psi_val = q
    xs_dot_val, ys_dot_val, psi_dot_val = q_dot
    
    psi_dot_new = (u + v * np.cos(psi_val)) * np.sin(delta_f - delta_r) / (
        (np.sin(psi_val) + np.cos(psi_val)**2) * (
            a * np.cos(delta_f) * np.sin(psi_val + delta_r) + 
            b * np.cos(delta_r) * np.sin(psi_val + delta_f)
        )
    )
    
    xs_dot_new = psi_dot_new * (
        (b * np.cos(delta_r) * np.cos(psi_val + delta_f) + 
         a * np.cos(delta_f) * np.cos(psi_val + delta_r)) / 
        np.sin(delta_f - delta_r)
    )
    
    ys_dot_new = psi_dot_new * (
        (b * np.cos(delta_r) * np.sin(psi_val + delta_f) + 
         a * np.cos(delta_f) * np.sin(psi_val + delta_r)) / 
        np.sin(delta_f - delta_r)
    )

    xs_new = xs_val + xs_dot_new * dt
    ys_new = ys_val + ys_dot_new * dt
    psi_new = psi_val + psi_dot_new * dt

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
# Színskála felirat 
cbar = fig.colorbar(im, ax=ax, label="Gyorsulás nagysága [m/s²]")

# Autó körvonala 
body = Rectangle((-b, -w/2), L, w, fill=False, ec="black", lw=2)
ax.add_patch(body)

# Súlypont által felosztott részek jelölése fekete vonallal 
ax.axhline(0, color='black', linewidth=1) # Vízszintes vonal (X tengely)
ax.axvline(0, color='black', linewidth=1) # Függőleges vonal (Y tengely)

# Tengely határok és feliratok SI-ben
ax.set_xlim(-b , a)
ax.set_ylim(-w/2, w/2)
ax.set_xlabel("X [m]")
ax.set_ylabel("Y [m]")
ax.grid(True, linestyle='--', alpha=0.5)

# ==================================================
# Frissítési függvény 
# ==================================================
def update_plot():
    global xs_dot, ys_dot, psi_dot, xs, ys, psi

    # Slider értékek lekérése
    u = slider_u.get()
    v = slider_v.get()
    delta_f = np.radians(slider_df.get())
    delta_r = np.radians(slider_dr.get())

    # Jelenlegi állapot (pozíciót nem frissítjük, de kell a modellnek)
    q = np.array([xs, ys, psi])
    # Jelenlegi sebességek (amik az előző lépés 'new' értékei voltak)
    q_dot_curr = np.array([xs_dot, ys_dot, psi_dot])
    
    try:
        # Modell futtatása az eredeti egyenletekkel
        q_dot_new = lagrange(q, q_dot_curr, delta_f, delta_r, v, u)

        # Növekményes származtatás a gyorsulásokhoz (deriválás dt-vel)
        # Gyorsulás = (Új_sebesség - Régi_sebesség) / dt
        ax_s = (q_dot_new[0] - xs_dot) / dt
        ay_s = (q_dot_new[1] - ys_dot) / dt
        alpha = (q_dot_new[2] - psi_dot) / dt # szöggyorsulás
        omega = q_dot_new[2] # szögsebesség

        # Globális sebességállapot frissítése a következő számításhoz
        xs_dot, ys_dot, psi_dot = q_dot_new

        # Rácspontok gyorsulásmezőjének számítása a merev test dinamikája alapján:
        # a_x' = ax_s - alpha * Y - omega^2 * X
        # a_y' = ay_s + alpha * X - omega^2 * Y
        Acc_X = ax_s - alpha * Y - (omega**2) * X
        Acc_Y = ay_s + alpha * X - (omega**2) * Y
        Acc_mag = np.sqrt(Acc_X**2 + Acc_Y**2)

        # Hőtérkép adatainak frissítése
        im.set_data(Acc_mag)
        # Színskála határainak automatikus igazítása
        im.set_clim(vmin=np.min(Acc_mag), vmax=np.max(Acc_mag))

        # Ábra újrarajzolása
        canvas.draw_idle()
        
    except ZeroDivisionError:
        # Kezeljük az esetleges nullával való osztást (pl. ha a nevező 0)
        print("Hiba: Nullával való osztás a modellben. Ellenőrizze a kormányszögeket.")

# Kezdeti számítás és kirajzolás
update_plot()

root.mainloop()