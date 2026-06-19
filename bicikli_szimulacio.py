#nlsn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk

# ==================================================
# Paraméterek
# ==================================================
L = 8.0
dt = 0.01
update_interval = int(dt * 1000)

wheel_length = 4.0
wheel_width = 1.5
body_width = 0.6

SWITCH_SPEED = 20.0
MAX_REAR_ANGLE = np.radians(3.5)

m = 500.0
I = 1500.0

# ==================================================
# Kezdeti állapot
# ==================================================
x, y, theta = 0.0, 0.0, 0.0
x_dot, y_dot, theta_dot = 0.0, 0.0, 0.0
states = []

# ==================================================
# Tkinter ablak
# ==================================================
root = tk.Tk()
root.title("4WS Lagrange szimuláció csúszási tényezőkkel")

fig, ax = plt.subplots(figsize=(12, 12))
ax.set_xlim(-40, 40)
ax.set_ylim(-40, 40)
ax.set_aspect("equal")
ax.grid(True)

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(side=tk.LEFT)

# ==================================================
# Vezérlő panel
# ==================================================
control = tk.Frame(root)
control.pack(side=tk.RIGHT, fill=tk.Y, padx=10)

main_angle_slider = tk.Scale(control, from_=-45, to=45, orient=tk.HORIZONTAL, label="Kormányzási szög δ [°]")
main_angle_slider.set(0)
main_angle_slider.pack(pady=5)

ratio_slider = tk.Scale(control, from_=0, to=100, orient=tk.HORIZONTAL, label="Első kerék arány [%]")
ratio_slider.set(50)
ratio_slider.pack(pady=5)

speed_slider = tk.Scale(control, from_=0, to=60, resolution=1, orient=tk.HORIZONTAL, label="Sebesség v")
speed_slider.set(10.0)
speed_slider.pack(pady=5)

# Új csúszkák a tapadási tényezőhöz
mu_front_slider = tk.Scale(control, from_=0, to=1, resolution=0.01, orient=tk.HORIZONTAL, label="Első kerék tapadás μ")
mu_front_slider.set(1.0)
mu_front_slider.pack(pady=5)

mu_rear_slider = tk.Scale(control, from_=0, to=1, resolution=0.01, orient=tk.HORIZONTAL, label="Hátsó kerék tapadás μ")
mu_rear_slider.set(1.0)
mu_rear_slider.pack(pady=5)

# ==================================================
# Grafikus elemek
# ==================================================
body = Rectangle((-L/2, -body_width/2), L, body_width, fc="lightgray", ec="black")
front_wheel = Rectangle((-wheel_length/2, -wheel_width/2), wheel_length, wheel_width, fc="blue")
rear_wheel = Rectangle((-wheel_length/2, -wheel_width/2), wheel_length, wheel_width, fc="red")

ax.add_patch(body)
ax.add_patch(front_wheel)
ax.add_patch(rear_wheel)

cg_marker, = ax.plot([], [], "go", markersize=12)
cg_path, = ax.plot([], [], "g--", lw=2)
front_path, = ax.plot([], [], "b--", lw=1.5)
rear_path, = ax.plot([], [], "r--", lw=1.5)

# ==================================================
# Transzformáció
# ==================================================
def transform(rect, x, y, angle):
    trans = Affine2D().rotate(angle).translate(x, y) + ax.transData
    rect.set_transform(trans)

# ==================================================
# Teljes Lagrange update csúszással
# ==================================================
def lagrange_update_full(q, q_dot, delta_f, delta_r, v, mu_f=1.0, mu_r=1.0):
    x, y, theta = q
    x_dot, y_dot, theta_dot = q_dot

    # Effektív keréksebességek csúszási tényező figyelembevételével
    v_f_eff = v * mu_f
    v_r_eff = v * mu_r

    # Euler integrálás
    theta_dot_new = (v_f_eff / L) * np.tan(delta_f) - (v_r_eff / L) * np.tan(delta_r)
    x_dot_new = v * np.cos(theta)
    y_dot_new = v * np.sin(theta)

    x_new = x + x_dot_new * dt
    y_new = y + y_dot_new * dt
    theta_new = theta + theta_dot_new * dt

    return np.array([x_new, y_new, theta_new]), np.array([x_dot_new, y_dot_new, theta_dot_new])

# ==================================================
# Fő ciklus
# ==================================================
def update_bike():
    global x, y, theta, x_dot, y_dot, theta_dot, states

    delta = np.radians(main_angle_slider.get())
    ratio = ratio_slider.get() / 100.0
    v = speed_slider.get()

    rear_sign = -1 if v < SWITCH_SPEED else 1
    delta_f = delta * ratio
    delta_r = rear_sign * delta * (1 - ratio)
    delta_r = np.clip(delta_r, -MAX_REAR_ANGLE, MAX_REAR_ANGLE)

    # Tapadási tényezők a csúszkáról
    mu_f = mu_front_slider.get()
    mu_r = mu_rear_slider.get()

    q, q_dot = lagrange_update_full(np.array([x, y, theta]), np.array([x_dot, y_dot, theta_dot]),
                                    delta_f, delta_r, v, mu_f, mu_r)
    x, y, theta = q
    x_dot, y_dot, theta_dot = q_dot

    rear_x = x - (L/2) * np.cos(theta)
    rear_y = y - (L/2) * np.sin(theta)
    front_x = x + (L/2) * np.cos(theta)
    front_y = y + (L/2) * np.sin(theta)

    states.append({"cg": (x, y), "front": (front_x, front_y), "rear": (rear_x, rear_y)})

    transform(body, x, y, theta)
    transform(front_wheel, front_x, front_y, theta + delta_f)
    transform(rear_wheel, rear_x, rear_y, theta + delta_r)

    cg_marker.set_data([x], [y])
    cg_path.set_data([s["cg"][0] for s in states], [s["cg"][1] for s in states])
    front_path.set_data([s["front"][0] for s in states], [s["front"][1] for s in states])
    rear_path.set_data([s["rear"][0] for s in states], [s["rear"][1] for s in states])

    canvas.draw()
    root.after(update_interval, update_bike)

# ==================================================
# Indítás
# ==================================================
update_bike()
root.mainloop()
