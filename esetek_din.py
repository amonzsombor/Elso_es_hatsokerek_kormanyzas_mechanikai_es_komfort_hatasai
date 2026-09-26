import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# Geometriai és dinamikai paraméterek (Szakdolgozat 6. fejezet)
# ==========================================
L = 3.0  # Alváz hossz [m]
w = 1.8  # Alváz szélesség [m]
a = 1.2  # Súlypont - első tengely távolság [m]
b = L - a  # Súlypont - hátsó tengely távolság [m] (1.8 m)

# Tömegek és tehetetlenségi nyomatékok (6. fejezet)
m_s = 1900.0  # Alváz tömege kerekek nélkül [kg]
m_F = 29.0  # Első kerék tömege [kg]
m_R = 29.0  # Hátsó kerék tömege [kg]
m = m_s + m_F + m_R  # Teljes tömeg [kg] (1958 kg)

theta_sz = 3300.0  # Alváz tehetetlenségi nyomatéka [kg*m^2]
theta_F = 2.32  # Első kerék tehetetlenségi nyomatéka [kg*m^2]
theta_R = 2.32  # Hátsó kerék tehetetlenségi nyomatéka [kg*m^2]

# Steiner-tétel szerinti teljes tehetetlenségi nyomaték a súlypontra
theta = theta_sz + (theta_R + m_R * (b**2)) + (theta_F + m_F * (a**2))

# Sofőr pozíciója a lokális (x, y) rendszerben (Dodge Challenger Hellcat)
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m


# ==========================================
# Dinamikai mozgásegyenletek 
# ==========================================
def szamol_kerekerok(delta_F, delta_R, F_F_alap=5000.0):
 # """Nyomatéki egyensúlyból  F_F * a * sin(delta_F) = F_R * b * sin(delta_R)) származtatott kerékerők."""
  sin_F = np.sin(delta_F)
  sin_R = np.sin(delta_R)
  sin_R_safe = np.where(np.abs(sin_R) < 1e-6, 1e-6, sin_R)

  F_F = F_F_alap
  F_R = F_F * (a * sin_F) / (b * sin_R_safe)
  return F_F, F_R


def dinamika_stacioner(u, delta_F, delta_R, F_F, F_R):
  """Stacioner kanyarodás dinamikai egyenletei:

  a_sx = (F_R*cos(delta_R) + F_F*cos(delta_F)) / m
  a_sy = (F_R*sin(delta_R) + F_F*sin(delta_F)) / m
  omega_z = a_sy / u
  v = -a_sx / omega_z  (u_dot = 0 feltételből)
  """
  sin_F = np.sin(delta_F)
  sin_R = np.sin(delta_R)
  cos_F = np.cos(delta_F)
  cos_R = np.cos(delta_R)

  # Erőkből származó gyorsulások
  a_sx = (F_R * cos_R + F_F * cos_F) / m
  a_sy = (F_R * sin_R + F_F * sin_F) / m

  # Stacioner szögsebesség
  omega_z = a_sy / u
  omega_z_safe = np.where(np.abs(omega_z) < 1e-6, 1e-6, omega_z)

  # Dinamikai laterális sebesség (u_dot = a_sx + v*omega_z = 0 -> v = -a_sx / omega_z)
  v = -a_sx / omega_z_safe

  # Tényleges jármű sodródási / kormányszög
  delta_veh = np.arctan2(v, u)

  # Sebességpólus (ICR) koordinátái és a kanyarodási sugár
  x_P = -v / omega_z_safe
  y_P = u / omega_z_safe
  R = np.sqrt(x_P**2 + y_P**2)

  return delta_veh, omega_z, v, a_sx, a_sy, x_P, y_P, R


def gyorsulas_sofor(a_sx, a_sy, omega_z, X_d, Y_d):
  """Gyorsulások a sofőr pozíciójában."""
  ax_driver = a_sx - X_d * (omega_z**2)
  ay_driver = a_sy - Y_d * (omega_z**2)
  a_total_driver = np.sqrt(ax_driver**2 + ay_driver**2)
  return ax_driver, ay_driver, a_total_driver


# ==========================================
# Rács a kormányszögekhez
# ==========================================
delta_F_deg = np.linspace(0.1, 45.0, 500)
delta_R_deg = np.linspace(-25.0, 25.0, 500)
meshgrid_F, meshgrid_R = np.meshgrid(
    np.radians(delta_F_deg), np.radians(delta_R_deg)
)


def vizsgal_eset(V_kmh, cel_deltak_deg, csak_ellenfazis=True):
  """Dinamikai vizsgálat adott sebességre és cél kormányszögekre."""
  V_ms = V_kmh / 3.6
  u_act = V_ms

  F_F, F_R = szamol_kerekerok(meshgrid_F, meshgrid_R)
  delta_veh, omega_z, v, a_sx, a_sy, x_P, y_P, R = dinamika_stacioner(
      u_act, meshgrid_F, meshgrid_R, F_F, F_R
  )
  ax_d, ay_d, a_tot_d = gyorsulas_sofor(a_sx, a_sy, omega_z, X_driver, Y_driver)

  if csak_ellenfazis:
    valid_mask = meshgrid_R <= 0
  else:
    valid_mask = np.ones_like(meshgrid_R, dtype=bool)

  valid_mask &= x_P <= 0.0

  eredmenyek = {}
  for cel_d in cel_deltak_deg:
    delta_mask = valid_mask & (np.abs(np.degrees(delta_veh) - cel_d) < 0.2)

    if not np.any(delta_mask):
      continue

    idx = np.where(delta_mask)
    eredmenyek[cel_d] = {
        'd_F': np.degrees(meshgrid_F[idx]),
        'd_R': np.degrees(meshgrid_R[idx]),
        'ay': np.abs(ay_d[idx]),
        'R': R[idx],
        'xP': x_P[idx],
        'a_sx': a_sx[idx],
        'a_sy': a_sy[idx],
        'F_F': np.full_like(idx[0], F_F),
        'F_R': F_R[idx],
    }

  return eredmenyek


if __name__ == '__main__':
  # ----------------------------------------------------
  # Kiíratások mind a 4 esetre
  # ----------------------------------------------------
  res1 = vizsgal_eset(V_kmh=10, cel_deltak_deg=[30], csak_ellenfazis=True)
  if 30 in res1:
    data = res1[30]
    min_R_idx = np.argmin(data['R'])
    print('1. ESET EREDMÉNYE (V = 10 km/h, Cél delta = 30°):')
    print(
        f"  Minimális kanyarodási sugár (R_min): {data['R'][min_R_idx]:.3f} m"
    )
    print(f"  Optimális d_F: {data['d_F'][min_R_idx]:.2f}°")
    print(f"  Optimális d_R: {data['d_R'][min_R_idx]:.2f}°")
    print(f"  a_sx gyorsulás: {data['a_sx'][min_R_idx]:.3f} m/s²")
    print(f"  a_sy gyorsulás: {data['a_sy'][min_R_idx]:.3f} m/s²\n")

  res2 = vizsgal_eset(V_kmh=50, cel_deltak_deg=[5, 10], csak_ellenfazis=True)
  if 5 in res2 and 10 in res2:
    idx5 = np.argmin(res2[5]['ay'])
    idx10 = np.argmin(res2[10]['ay'])
    print('2. ESET EREDMÉNYE (V = 50 km/h, Cél delta = 5° és 10°):')
    print(
        f"  Delta = 5°  -> Min ay (sofőr): {res2[5]['ay'][idx5]:.3f} m/s² | d_F:"
        f" {res2[5]['d_F'][idx5]:.2f}°, d_R: {res2[5]['d_R'][idx5]:.2f}°"
    )
    print(
        f"  Delta = 10° -> Min ay (sofőr): {res2[10]['ay'][idx10]:.3f} m/s² |"
        f" d_F: {res2[10]['d_F'][idx10]:.2f}°, d_R:"
        f" {res2[10]['d_R'][idx10]:.2f}°\n"
    )

  res3 = vizsgal_eset(V_kmh=90, cel_deltak_deg=[1, 5], csak_ellenfazis=False)
  if 1 in res3 and 5 in res3:
    idx1 = np.argmin(res3[1]['ay'])
    idx5 = np.argmin(res3[5]['ay'])
    print('3. ESET EREDMÉNYE (V = 90 km/h, Cél delta = 1° és 5°):')
    print(
        f"  Delta = 1° -> Min ay (sofőr): {res3[1]['ay'][idx1]:.3f} m/s² | d_F:"
        f" {res3[1]['d_F'][idx1]:.2f}°, d_R: {res3[1]['d_R'][idx1]:.2f}°"
    )
    print(
        f"  Delta = 5° -> Min ay (sofőr): {res3[5]['ay'][idx5]:.3f} m/s² | d_F:"
        f" {res3[5]['d_F'][idx5]:.2f}°, d_R: {res3[5]['d_R'][idx5]:.2f}°\n"
    )

  res4 = vizsgal_eset(V_kmh=130, cel_deltak_deg=[1], csak_ellenfazis=False)
  if 1 in res4:
    idx1 = np.argmin(res4[1]['ay'])
    print('4. ESET EREDMÉNYE (V = 130 km/h, Cél delta = 1°):')
    print(
        f"  Delta = 1° -> Min ay (sofőr): {res4[1]['ay'][idx1]:.3f} m/s² | d_F:"
        f" {res4[1]['d_F'][idx1]:.2f}°, d_R: {res4[1]['d_R'][idx1]:.2f}°\n"
    )

  # ----------------------------------------------------
  # ÁBRÁK KIRAJZOLÁSA (MINDEGYESIK ESETRE KÜLÖN GRAFIKON)
  # ----------------------------------------------------
  deg_F_grid = np.degrees(meshgrid_F)
  deg_R_grid = np.degrees(meshgrid_R)

  # 1. ÁBRA: V = 10 km/h - Sugár (R) felület
  u1 = 10 / 3.6
  FF1, FR1 = szamol_kerekerok(meshgrid_F, meshgrid_R)
  _, om1, v1, asx1, asy1, xP1, yP1, R1 = dinamika_stacioner(
      u1, meshgrid_F, meshgrid_R, FF1, FR1
  )
  Z1 = np.copy(R1)
  Z1[(meshgrid_R > 0) | (xP1 > 0)] = np.nan

  fig1 = plt.figure(figsize=(9, 7))
  ax1 = fig1.add_subplot(111, projection='3d')
  surf1 = ax1.plot_surface(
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
        label='Cél delta = 30°',
    )
  ax1.set_title('1. Eset: R felület (V=10 km/h - Dinamikai modell)', pad=12)
  ax1.set_xlabel('delta_F [°]', labelpad=8)
  ax1.set_ylabel('delta_R [°]', labelpad=8)
  ax1.set_zlabel('R [m]', labelpad=8)
  ax1.legend()
  plt.tight_layout()

  # 2. ÁBRA: V = 50 km/h - ay felület
  u2 = 50 / 3.6
  FF2, FR2 = szamol_kerekerok(meshgrid_F, meshgrid_R)
  _, om2, v2, asx2, asy2, xP2, yP2, R2 = dinamika_stacioner(
      u2, meshgrid_F, meshgrid_R, FF2, FR2
  )
  _, ay_d2, _ = gyorsulas_sofor(asx2, asy2, om2, X_driver, Y_driver)
  Z2 = np.abs(ay_d2)
  Z2[(meshgrid_R > 0) | (xP2 > 0)] = np.nan

  fig2 = plt.figure(figsize=(9, 7))
  ax2 = fig2.add_subplot(111, projection='3d')
  surf2 = ax2.plot_surface(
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
        label='delta = 5°',
    )
  if 10 in res2:
    ax2.plot(
        res2[10]['d_F'],
        res2[10]['d_R'],
        res2[10]['ay'],
        'g-',
        linewidth=3.5,
        label='delta = 10°',
    )
  ax2.set_title('2. Eset: ay felület (V=50 km/h - Dinamikai modell)', pad=12)
  ax2.set_xlabel('delta_F [°]', labelpad=8)
  ax2.set_ylabel('delta_R [°]', labelpad=8)
  ax2.set_zlabel('ay_sofőr [m/s²]', labelpad=8)
  ax2.legend()
  plt.tight_layout()

  # 3. ÁBRA: V = 90 km/h - ay felület
  u3 = 90 / 3.6
  FF3, FR3 = szamol_kerekerok(meshgrid_F, meshgrid_R)
  _, om3, v3, asx3, asy3, xP3, yP3, R3 = dinamika_stacioner(
      u3, meshgrid_F, meshgrid_R, FF3, FR3
  )
  _, ay_d3, _ = gyorsulas_sofor(asx3, asy3, om3, X_driver, Y_driver)
  Z3 = np.abs(ay_d3)
  Z3[xP3 > 0] = np.nan

  fig3 = plt.figure(figsize=(9, 7))
  ax3 = fig3.add_subplot(111, projection='3d')
  surf3 = ax3.plot_surface(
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
        label='delta = 1°',
    )
  if 5 in res3:
    ax3.plot(
        res3[5]['d_F'],
        res3[5]['d_R'],
        res3[5]['ay'],
        'g-',
        linewidth=3.5,
        label='delta = 5°',
    )
  ax3.set_title('3. Eset: ay felület (V=90 km/h - Dinamikai modell)', pad=12)
  ax3.set_xlabel('delta_F [°]', labelpad=8)
  ax3.set_ylabel('delta_R [°]', labelpad=8)
  ax3.set_zlabel('ay_sofőr [m/s²]', labelpad=8)
  ax3.legend()
  plt.tight_layout()

  # 4. ÁBRA: V = 130 km/h - ay felület
  u4 = 130 / 3.6
  FF4, FR4 = szamol_kerekerok(meshgrid_F, meshgrid_R)
  _, om4, v4, asx4, asy4, xP4, yP4, R4 = dinamika_stacioner(
      u4, meshgrid_F, meshgrid_R, FF4, FR4
  )
  _, ay_d4, _ = gyorsulas_sofor(asx4, asy4, om4, X_driver, Y_driver)
  Z4 = np.abs(ay_d4)
  Z4[xP4 > 0] = np.nan

  fig4 = plt.figure(figsize=(9, 7))
  ax4 = fig4.add_subplot(111, projection='3d')
  surf4 = ax4.plot_surface(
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
        label='delta = 1°',
    )
  ax4.set_title('4. Eset: ay felület (V=130 km/h - Dinamikai modell)', pad=12)
  ax4.set_xlabel('delta_F [°]', labelpad=8)
  ax4.set_ylabel('delta_R [°]', labelpad=8)
  ax4.set_zlabel('ay_sofőr [m/s²]', labelpad=8)
  ax4.legend()
  plt.tight_layout()

  plt.show()