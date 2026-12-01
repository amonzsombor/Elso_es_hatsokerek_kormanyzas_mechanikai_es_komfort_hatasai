from matplotlib import cm
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

# geometriai paraméterek
L = 3.0  # Alváz hossz [m]
w = 1.8  # Alváz szélesség [m]
a = 1.2  # Súlypont - első tengely távolsága [m]
b = L - a  # Súlypont - hátsó tengely távolsága [m] (1.8 m)

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m

V = np.array([50 / 3.6, 90 / 3.6, 130 / 3.6])  # m/s
delta = np.array([5, 15, 30])  # fok

# Feltétel
v_threshold_ms = 60.0 / 3.6  # ~16.67 m/s


# Zárt alakú kinematikai modell
def kinematika(V, delta_F, delta_R):
  delta = np.arctan((b * np.tan(delta_F) + a * np.tan(delta_R)) / (a + b))
  u = V * np.cos(delta)
  v = V * np.sin(delta)
  psi_dot = (u * (np.tan(delta_F) - np.tan(delta_R))) / (a + b)
  return delta, u, v, psi_dot


# Gyorsulás a test (X, Y) pontjában
def gyorsulas(u, v, psi_dot, X, Y):
  ax_p = -v * psi_dot - X * psi_dot**2
  ay_p = u * psi_dot - Y * psi_dot**2
  return ax_p, ay_p, np.sqrt(ax_p**2 + ay_p**2)


if __name__ == "__main__":
  results = []

  for V_elem in V:
    for delta_elem in delta:
      if V_elem < v_threshold_ms:
        delta_f_bounds = (1e-3, 45.0)
        delta_r_bounds = (-25.0, 25)
      else:
        delta_f_bounds = (1e-3, 45.0)
        delta_r_bounds = (-25.0, 25.0)

      delta_F_vec = np.radians(
          np.linspace(delta_f_bounds[0], delta_f_bounds[1], 101)
      )
      delta_R_vec = np.radians(
          np.linspace(delta_r_bounds[0], delta_r_bounds[1], 101)
      )
      meshgrid_delta_F, meshgrid_delta_R = np.meshgrid(
          delta_F_vec, delta_R_vec
      )

      calculated_delta_rad, u, v, psi_dot = kinematika(
          V_elem, meshgrid_delta_F, meshgrid_delta_R
      )
      calculated_delta_deg = np.degrees(calculated_delta_rad)

      asx_driver, asy_driver, as_driver = gyorsulas(
          u, v, psi_dot, X_driver, Y_driver
      )

      print(
          "\n=================================================================="
      )
      print(f"Eredmények: V = {V_elem * 3.6:.2f} km/h, cél delta = {delta_elem}°")

      tolerance = 0.5
      matching_indices = np.argwhere(
          np.abs(calculated_delta_deg - delta_elem) <= tolerance
      )

      print(
          f"\n--- Talált kombinációk a cél delta = {delta_elem}° megközelítésére:"
          " ---"
      )
      if len(matching_indices) > 0:
        r_first, c_first = matching_indices[0]
        df_first = np.degrees(meshgrid_delta_F[r_first, c_first])
        dr_first = np.degrees(meshgrid_delta_R[r_first, c_first])
        results.append({
            "dF_deg": df_first,
            "dR_deg": dr_first,
            "u": u[r_first, c_first],
            "V_kmh": V_elem * 3.6,
            "delta_target": delta_elem,
        })

        for idx in matching_indices[:5]:
          r, c = idx
          df_val = np.degrees(meshgrid_delta_F[r, c])
          dr_val = np.degrees(meshgrid_delta_R[r, c])
          calc_val = calculated_delta_deg[r, c]
          print(
              f"delta_F: {df_val:6.2f}° | delta_R: {dr_val:6.2f}° => Eredő:"
              f" {calc_val:6.2f}°, u = {u[r, c]:.2f} m/s, v = {v[r, c]:.2f} m/s,"
              f" psi_dot = {psi_dot[r, c]:.3f} rad/s, Gyorsulás:"
              f" {as_driver[r, c]:.2f} m/s²"
          )
      else:
        print("A megadott tartományban nem található ilyen eredő kormányszög.")

      # 3D Felület kirajzolása
      deg_F = np.degrees(meshgrid_delta_F)
      deg_R = np.degrees(meshgrid_delta_R)

      fig = plt.figure(figsize=(10, 7))
      ax = fig.add_subplot(111, projection="3d")
      surf = ax.plot_surface(
          deg_F, deg_R, as_driver, cmap=cm.viridis, edgecolor="none", alpha=0.85
      )

      ax.set_title(
          f"Vezetői gyorsulás (V = {V_elem*3.6:.0f} km/h, cél delta ="
          f" {delta_elem}°)"
      )
      ax.set_xlabel("delta_F [°]")
      ax.set_ylabel("delta_R [°]")
      ax.set_zlabel("as_driver [m/s²]")

      fig.colorbar(
          surf, ax=ax, shrink=0.5, aspect=10, label="Gyorsulás [m/s²]"
      )
      z_max = min(10 * 9.81, np.nanmax(as_driver))
      ax.set_zlim(0, z_max)

      plt.tight_layout()
      plt.show()

  # ==========================================
  # 2D Kormányzás és Sebességpólusok Grafikon
  # ==========================================
  if len(results) > 0:
    fig2, ax2 = plt.subplots(figsize=(10, 10))

    chassis = Rectangle(
        (-b, -w / 2),
        L,
        w,
        fill=False,
        ec="black",
        lw=2.5,
        linestyle="-",
        label="Alváz",
    )
    ax2.add_patch(chassis)

    ax2.plot([a, a], [-w / 2, w / 2], "k--", alpha=0.5)
    ax2.plot([-b, -b], [-w / 2, w / 2], "k--", alpha=0.5)
    ax2.plot([-b, a], [0, 0], "k:", alpha=0.4)
    ax2.plot(0, 0, "ko", markersize=7, label="Súlypont (S)")

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    wheel_len = 0.8

    x_center = (a - b) / 2.0
    x_min, x_max = x_center - 6.0, x_center + 6.0
    y_min, y_max = -3.0, 15.0

    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(y_min, y_max)

    for idx, res in enumerate(results):
      dF_rad = np.radians(res["dF_deg"])
      dR_rad = np.radians(res["dR_deg"])
      c = colors[idx]
      lbl = (
          f"V={res['V_kmh']:.0f}km/h | δ_F={res['dF_deg']:.1f}°,"
          f" δ_R={res['dR_deg']:.1f}°"
      )

      # 1. Kerekek elfordulása
      xF_end = a + wheel_len * np.cos(dF_rad)
      yF_end = 0 + wheel_len * np.sin(dF_rad)
      ax2.plot([a, xF_end], [0, yF_end], color=c, linewidth=3.0, label=lbl)

      xR_end = -b + wheel_len * np.cos(dR_rad)
      yR_end = 0 + wheel_len * np.sin(dR_rad)
      ax2.plot([-b, xR_end], [0, yR_end], color=c, linewidth=3.0)

      # 2. Sebességpólus kiszámítása
      diff_tan = np.tan(dF_rad) - np.tan(dR_rad)

      if np.abs(diff_tan) > 1e-5:
        y_P = L / diff_tan
        x_P = a - y_P * np.tan(dF_rad)

        ax2.plot(
            [a, x_P],
            [0, y_P],
            color=c,
            linestyle="--",
            alpha=0.85,
            linewidth=1.8,
        )
        ax2.plot(
            [-b, x_P],
            [0, y_P],
            color=c,
            linestyle="--",
            alpha=0.85,
            linewidth=1.8,
        )

        if (x_min <= x_P <= x_max) and (y_min <= y_P <= y_max):
          ax2.scatter(
              x_P,
              y_P,
              color=c,
              s=80,
              zorder=5,
              edgecolors="black",
              linewidth=0.5,
          )

    ax2.set_aspect("equal")
    ax2.set_xlabel("X pozíció [m]", fontsize=11)
    ax2.set_ylabel("Y pozíció [m]", fontsize=11)
    ax2.set_title(
        r"Kormányszögek ($\delta_F, \delta_R$) és a sebességpólusok (ICR)",
        fontsize=12,
    )
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
        title="Beállítások",
    )

    plt.tight_layout()
    plt.show()
