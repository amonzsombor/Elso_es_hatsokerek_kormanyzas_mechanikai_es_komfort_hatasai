import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk

# Paraméterek (SI mértékegységekben: méter, másodperc)
L = 3.0  # body-length [m]
w = 1.8  # body-width [m]
a = 1.2  # [m]
b = L - a  # [m]

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m


# Zárt alakú kinematikai modell (szánkó/korcsolya kényszerek, előírt V sebesség)
def kinematika(V, delta_f, delta_r):
    delta = np.arctan((b*np.tan(delta_f) + a*np.tan(delta_r)) / (a + b))  # eredő kormányszög
    u = V * np.cos(delta)                                                 # hosszirányú sebesség
    v = V * np.sin(delta)                                                 # keresztirányú sebesség
    psi_dot = u * (np.tan(delta_f) - np.tan(delta_r)) / (a + b)           # legyezési szögsebesség
    return delta, u, v, psi_dot


# Mozgásegyenletek: q = [xs, ys, psi] -> q_dot (nincs szingularitás delta_f = delta_r esetén sem)
def mozgasegyenlet(q, V, delta_f, delta_r):
    xs_val, ys_val, psi_val = q
    delta, u, v, psi_dot = kinematika(V, delta_f, delta_r)
    xs_dot = V * np.cos(psi_val + delta)
    ys_dot = V * np.sin(psi_val + delta)
    return np.array([xs_dot, ys_dot, psi_dot])


# Sebességpólus a lokális rendszerben: a kerekek sebességére merőleges egyenesek metszéspontja
# (tan(delta_f) = tan(delta_r) esetén párhuzamosak, a pólus a végtelenben van: transzláció)
def polus(delta_f, delta_r):
    diff = np.tan(delta_f) - np.tan(delta_r)
    if np.abs(diff) < 1e-12:
        return np.inf, np.inf
    return -(b*np.tan(delta_f) + a*np.tan(delta_r)) / diff, (a + b) / diff


# Gyorsulás a test (X, Y) pontjaiban, állandósult állapotban (u_dot = v_dot = psi_ddot = 0)
def gyorsulas(u, v, psi_dot, X, Y):
    ax_p = -v*psi_dot - X*psi_dot**2
    ay_p =  u*psi_dot - Y*psi_dot**2
    return ax_p, ay_p, np.sqrt(ax_p**2 + ay_p**2)


if __name__ == "__main__":
    # GUI és Grafika
    root = tk.Tk()
    root.title("Jármű gyorsulásmező hőtérkép")

    # Ábra létrehozása
    fig, ax = plt.subplots(figsize=(8, 6))
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

    # Slider panel
    control_frame = tk.Frame(root)
    control_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)

    slider_V = tk.Scale(control_frame, from_=-50, to=50, orient=tk.HORIZONTAL, label="V (súlyponti sebesség [m/s])", resolution=0.1, command=lambda x: update_plot())
    slider_V.set(10.0)
    slider_V.pack(side=tk.LEFT, expand=True, fill=tk.X)

    slider_df = tk.Scale(control_frame, from_=-45, to=45, orient=tk.HORIZONTAL, label="delta_f (fok)", resolution=0.5, command=lambda x: update_plot())
    slider_df.set(5.0)
    slider_df.pack(side=tk.LEFT, expand=True, fill=tk.X)

    slider_dr = tk.Scale(control_frame, from_=-45, to=45, orient=tk.HORIZONTAL, label="delta_r (fok)", resolution=0.5, command=lambda x: update_plot())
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

    # Sofőr helyének jelölése
    ax.plot(X_driver, Y_driver, 'wo', markeredgecolor='black', markersize=9)

    # Tengely határok és feliratok SI-ben
    ax.set_xlim(-b, a)
    ax.set_ylim(-w/2, w/2)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True, linestyle='--', alpha=0.5)

    # Frissítési függvény
    def update_plot():
        # Slider értékek lekérése
        V_new = slider_V.get()
        delta_f = np.radians(slider_df.get())
        delta_r = np.radians(slider_dr.get())

        # Modell: eredő kormányszög, sebességkomponensek, szögsebesség, pólus
        delta, u, v, psi_dot = kinematika(V_new, delta_f, delta_r)
        x_P, y_P = polus(delta_f, delta_r)

        # Gyorsulásmező a rácson és a sofőr helyén
        a_ossz = gyorsulas(u, v, psi_dot, X, Y)[2]
        a_driver = gyorsulas(u, v, psi_dot, X_driver, Y_driver)[2]

        # Hőtérkép adatainak frissítése
        im.set_data(a_ossz)
        im.set_clim(vmin=np.min(a_ossz), vmax=max(np.max(a_ossz), np.min(a_ossz) + 1e-6))

        ax.set_title(f"delta = {np.degrees(delta):.2f}°, u = {u:.2f} m/s, v = {v:.2f} m/s, "
                     f"psi_dot = {psi_dot:.3f} rad/s\n"
                     f"sofőr gyorsulása = {a_driver:.2f} m/s², pólus: "
                     + (f"({x_P:.2f}, {y_P:.2f}) m" if np.isfinite(x_P) else "végtelen (transzláció)"),
                     fontsize=9)

        # Ábra újrarajzolása
        canvas.draw_idle()

    # Kezdeti számítás és kirajzolás
    update_plot()

    root.mainloop()
