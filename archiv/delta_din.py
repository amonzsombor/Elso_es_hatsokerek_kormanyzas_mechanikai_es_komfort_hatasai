from matplotlib import cm
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# Geometriai és tömeg paraméterek
# ==========================================
L = 3.0  # Alváz hossz [m]
w = 1.8  # Alváz szélesség [m]
a = 1.2  # Súlypont - első tengely távolsága [m]
b = L - a  # Súlypont - hátsó tengely távolsága [m] (1.8 m)

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m

# Tömeg paraméterek [kg]
m_s = 1900.0  # Alváz tömege
m_R =m_F= 2*29.0  # Kerekek tömege
m = m_s + m_R + m_F  # Teljes tömeg

# Tehetetlenségi nyomatékok [kg*m^2]
theta_sz = 3300.0  # Súlyponti tehetetlenségi nyomaték
theta_R = theta_F= 2*2.32  # Kerekek saját tehetetlenségi nyomatékai

# Steiner-tétel alkalmazása a z tengelyre
theta = theta_sz + (theta_R + m_R * b**2) + (theta_F + m_F * a**2)

# Példa abroncserők [N]
F_F = 0
F_R = 5000.0

# Vizsgált sebességek és kormányszög célok
V = np.array([50 / 3.6, 90 / 3.6, 130 / 3.6])  # m/s
delta = np.array([5, 15, 30])  # fok


# ==========================================
# Dinamikai függvények
# ==========================================
def dinamika(u, v, omega, F_F, F_R, delta_F, delta_R, m, theta, a, b):
  """A dinamikai modell mozgásegyenletei."""
  # Súlyponti gyorsulások
  a_sx = (F_R * np.cos(delta_R) + F_F * np.cos(delta_F)) / m
  a_sy = (F_R * np.sin(delta_R) + F_F * np.sin(delta_F)) / m

  # Szöggyorsulás (eps_z)
  eps_z = (F_F * a * np.sin(delta_F) - F_R * b * np.sin(delta_R)) / theta

  # Állapotváltozók deriváltjai
  u_dot = a_sx + v * omega
  v_dot = a_sy - u * omega

  return a_sx, a_sy, eps_z, u_dot, v_dot


def gyorsulas_dinamikai(a_sx, a_sy, omega, eps_z, X, Y):
  """Kiszámítja a jármű tetszőleges (X, Y) pontjának gyorsulásvektorát."""
  ax_p = a_sx - Y * eps_z - X * (omega**2)
  ay_p = a_sy + X * eps_z - Y * (omega**2)
  a_total = np.sqrt(ax_p**2 + ay_p**2)
  return ax_p, ay_p, a_total


# ==========================================
# Főprogram
# ==========================================
if __name__ == "__main__":
  results = []

  # Pillanatnyi állapot feltételezése a dinamikai elemzéshez
  v_act = 0.0  # Keresztirányú sebesség [m/s]
  omega_act = 0.1  # Szögsebesség [rad/s]

  for V_elem in V:
    u_act = V_elem  # Hosszirányú sebesség [m/s]

    for delta_elem in delta:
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

      # Dinamikai egyenletek kiszámítása
      a_sx, a_sy, eps_z, u_dot, v_dot = dinamika(
          u_act,
          v_act,
          omega_act,
          F_F,
          F_R,
          meshgrid_delta_F,
          meshgrid_delta_R,
          m,
          theta,
          a,
          b,
      )

      # Vezetői pozícióban mért gyorsulások
      asx_driver, asy_driver, as_driver = gyorsulas_dinamikai(
          a_sx, a_sy, omega_act, eps_z, X_driver, Y_driver
      )

      print(
          "\n=================================================================="
      )
      print(
          f"Dinamikai eredmények: V = {V_elem * 3.6:.2f} km/h, Cél delta ="
          f" {delta_elem}°"
      )
      print(
          f"Max vezetői gyorsulás a tartományban: {np.max(as_driver):.2f} m/s²"
      )

      # 3D Felület kirajzolása
      deg_F = np.degrees(meshgrid_delta_F)
      deg_R = np.degrees(meshgrid_delta_R)

      fig = plt.figure(figsize=(10, 7))
      ax = fig.add_subplot(111, projection="3d")
      surf = ax.plot_surface(
          deg_F, deg_R, as_driver, cmap=cm.viridis, edgecolor="none", alpha=0.85
      )

      ax.set_title(
          f"Vezetői gyorsulás - Dinamikai modell (V = {V_elem*3.6:.0f} km/h)"
      )
      ax.set_xlabel("delta_F [°]")
      ax.set_ylabel("delta_R [°]")
      ax.set_zlabel("as_driver [m/s²]")

      fig.colorbar(
          surf, ax=ax, shrink=0.5, aspect=10, label="Gyorsulás [m/s²]"
      )
      plt.tight_layout()
      plt.show()
