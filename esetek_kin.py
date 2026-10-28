# Kinematikus bicikli modell összkerék kormányzásra
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# Geometriai paraméterek
# ==========================================
L = 3.0  # Alváz hossz [m]
w = 1.8  # Alváz szélesség [m]
a = 1.2  # Súlypont - első tengely távolság [m]
b = L - a  # Súlypont - hátsó tengely távolság [m] (1.8 m)

# Sofőr pozíciója a lokális (x, y) rendszerben
X_driver = a / 2.0  # 0.6 m
Y_driver = w / 4.0  # 0.45 m


# ==========================================
# Kinematikai függvények
# ==========================================
def kinematika(u, delta_F, delta_R, a, b):
  """A kinematikus bicikli modell mozgásegyenletei."""
  tan_F = np.tan(delta_F)
  tan_R = np.tan(delta_R)

  # Szögsebesség (omega_z = psi_dot)
  omega_z = u * (tan_F - tan_R) / (a + b)

  # Laterális sebesség
  v = u * (b * tan_F + a * tan_R) / (a + b)

  # Tényleges jármű kormányszög (SWA)
  delta_veh = np.arctan2(v, u) 
  SWA = delta_veh*15


  # Súlyponti gyorsulások stacioner kanyarodásnál
  a_sx = -v * omega_z
  a_sy = u * omega_z

  # Sebességpólus (ICR) koordinátái a súlyponthoz képest
  denom = tan_F - tan_R
  # Nullával való osztást tiszta egyenes haladásnál kerülése
  denom_safe = np.where(np.abs(denom) < 1e-6, 1e-6, denom)

  x_P = -(a * tan_R + b * tan_F) / denom_safe
  y_P = (a + b) / denom_safe

  # Kanyarodási sugár a súlyponthoz képest
  R = np.sqrt(x_P**2 + y_P**2)

  return delta_veh, omega_z, v, a_sx, a_sy, x_P, y_P, R


def gyorsulas_sofor(a_sx, a_sy, omega_z, X_d, Y_d):
  """Gyorsulások kiszámítása a sofőr pozíciójában."""
  ax_driver = a_sx - X_d * (omega_z**2)
  ay_driver = a_sy - Y_d * (omega_z**2)
  a_total_driver = np.sqrt(ax_driver**2 + ay_driver**2)
  return ax_driver, ay_driver, a_total_driver


# ==========================================
# Esetek vizsgálata
# ==========================================

# Rács a kormányszögek vizsgálatához
delta_F_deg = -np.linspace(0.1, 45.0, 500)
delta_R_deg = np.linspace(-25.0, 25.0, 500)
meshgrid_F, meshgrid_R = np.meshgrid(
    np.radians(delta_F_deg), np.radians(delta_R_deg)
)


def vizsgal_eset(V_kmh, cel_deltak_deg, csak_ellenfazis=True):
  """Adott sebességre és cél kormányszögekre elvégzi az optimálási vizsgálatot."""
  V_ms = V_kmh / 3.6
  print(
      f"\n=================================================================="
  )
  print(f"VIZSGÁLAT: V = {V_kmh} km/h ({V_ms:.2f} m/s)")
  print(
      "Megengedett kormányzási mód:"
      f" {'Kizárólag ellenfázis (delta_R >= 0)' if csak_ellenfazis else 'Azonos és ellenfázis is megengedett'}"
  )

  # Kinematika számítása a teljes rácsra
  u_act = V_ms
  delta_veh, omega_z, v, a_sx, a_sy, x_P, y_P, R = kinematika(
      u_act, meshgrid_F, meshgrid_R, a, b
  )
  ax_d, ay_d, a_tot_d = gyorsulas_sofor(a_sx, a_sy, omega_z, X_driver, Y_driver)

  # Szűrő az ellentétes / azonos irányú kormányzásra
  if csak_ellenfazis:
    valid_mask = meshgrid_R >= 0
  else:
    valid_mask = np.ones_like(meshgrid_R, dtype=bool)

  # Szűrő a sebességpólus feltételre: x_P <= 0 (súlypont vonalában vagy hátrébb)
  valid_mask &= x_P <= 0.0

  eredmenyek = {}

  for cel_d in cel_deltak_deg:
    cel_rad = np.radians(cel_d)

    # Azok a szögek, ahol delta_veh közel van a célhoz (+- 0.2 fok)
    delta_mask = valid_mask & (np.abs(np.degrees(delta_veh) - cel_d) < 0.2)

    if not np.any(delta_mask):
      print(f"  -> Cél delta = {cel_d}°: Nem található érvényes megoldás!")
      continue

    # A megfelelő indexek kiválasztása a rácsból
    idx = np.where(delta_mask)
    f_vals = np.degrees(meshgrid_F[idx])
    r_vals = np.degrees(meshgrid_R[idx])
    ay_vals = np.abs(ay_d[idx])
    R_vals = R[idx]
    xP_vals = x_P[idx]

    eredmenyek[cel_d] = {
        'd_F': f_vals,
        'd_R': r_vals,
        'ay': ay_vals,
        'R': R_vals,
        'xP': xP_vals,
        'a_sy': a_sy[idx],
    }

  return eredmenyek

if __name__ == '__main__':
  # ----------------------------------------------------
  # 1. ESET: V = 10 km/h, SWA = -30 deg, minimális R keresése
  # ----------------------------------------------------
  res1 = vizsgal_eset(V_kmh=10, cel_deltak_deg=[-30/15], csak_ellenfazis=True)
  if -30/15 in res1:
    data = res1[-30/15]
    min_R_idx = np.argmin(data['R'])
    print(f"\n1. ESET EREDMÉNYE (V = 10 km/h, Cél SWA = -30°):")
    print(f"  Minimális kanyarodási sugár (R_min): {data['R'][min_R_idx]:.3f} m")
    print(f"  Optimális d_F: {data['d_F'][min_R_idx]:.2f}°")
    print(f"  Optimális d_R: {data['d_R'][min_R_idx]:.2f}°")
    print(f"  Sebességpólus x_P pozíciója: {data['xP'][min_R_idx]:.3f} m" ' (súlypont mögött)')

  # ----------------------------------------------------
  # 2. ESET: V = 50 km/h, SWA = -5 deg és -10 deg, ay minimális
  # ----------------------------------------------------
  res2 = vizsgal_eset(V_kmh=50, cel_deltak_deg=[-5/15, -10/15], csak_ellenfazis=True)

  if -5/15 in res2 and -10/15 in res2:
    idx5 = np.argmin(res2[-5/15]['ay'])
    idx10 = np.argmin(res2[-10/15]['ay'])

    print(f"\n2. ESET EREDMÉNYE (V = 50 km/h, Cél SWA = -5° és -10°):")
    print(
        f"  SWA = -5°  -> Min ay (sofőr): {res2[-5/15]['ay'][idx5]:.3f} m/s² | d_F:"
        f" {res2[-5/15]['d_F'][idx5]:.2f}°, d_R: {res2[-5/15]['d_R'][idx5]:.2f}°"
    )
    print(
        f"  SWA = -10° -> Min ay (sofőr): {res2[-10/15]['ay'][idx10]:.3f} m/s² |"
        f" d_F: {res2[-10/15]['d_F'][idx10]:.2f}°, d_R: {res2[-10/15]['d_R'][idx10]:.2f}°"
    )

    print(
        '  Kompromisszumos megoldás: d_R megközelítőleg 0° (elsőkerék kormányzás'
        ' dominancia adja a legkisebb oldalgyorsulást).'
    )

  # ----------------------------------------------------
  # 3. ESET: V = 90 km/h, SWA = -1 deg és -5 deg, ay minimális
  # ----------------------------------------------------
  res3 = vizsgal_eset(V_kmh=90, cel_deltak_deg=[-1/15, -5/15], csak_ellenfazis=False)
  if -1/15 in res3 and -5/15 in res3:
    idx1 = np.argmin(res3[-1/15]['ay'])
    idx5 = np.argmin(res3[-5/15]['ay'])

    print(f"\n3. ESET EREDMÉNYE (V = 90 km/h, Cél SWA = -1° és -5°):")
    print(
        f"  SWA = -1° -> Min ay (sofőr): {res3[-1/15]['ay'][idx1]:.3f} m/s² | d_F:"
        f" {res3[-1/15]['d_F'][idx1]:.2f}°, d_R: {res3[-1/15]['d_R'][idx1]:.2f}°"
    )
    print(
        f"  SWA = -5° -> Min ay (sofőr): {res3[-5/15]['ay'][idx5]:.3f} m/s² | d_F:"
        f" {res3[-5/15]['d_F'][idx5]:.2f}°, d_R: {res3[-5/15]['d_R'][idx5]:.2f}°"
    )
    print(
        '  Kompromisszumos megoldás: Azonos fázisú kormányzás (d_R = d_F = delta'
        ' -> k = +1.0).'
    )
    print(
        'Az első és hátsó kormányszög közel azonos, ezért a szögsebesség'
        ' kicsi, és a sofőr oldalgyorsulása is alacsony.'
    )

  # ----------------------------------------------------
  # 4. ESET: V = 130 km/h, SWA = -1 deg, ay minimális
  # ----------------------------------------------------
  res4 = vizsgal_eset(V_kmh=130, cel_deltak_deg=[-1/15], csak_ellenfazis=False)
  if -1/15 in res4:
    idx1 = np.argmin(res4[-1/15]['ay'])
    print(f"\n4. ESET EREDMÉNYE (V = 130 km/h, Cél SWA = -1°):")
    print(
        f"  SWA = -1° -> Min ay (sofőr): {res4[-1/15]['ay'][idx1]:.3f} m/s² | d_F:"
        f" {res4[-1/15]['d_F'][idx1]:.2f}°, d_R: {res4[-1/15]['d_R'][idx1]:.2f}°"
    )

  # ----------------------------------------------------
  # ÖSSZEHASONLÍTÓ GRAFIKON KIRAJZOLÁSA (KÜLÖN 3D ABLAKOKBAN)
  # ----------------------------------------------------
  deg_F_grid = np.degrees(meshgrid_F)
  deg_R_grid = np.degrees(meshgrid_R)


# 1. Grafikon: Sugár R felület (10 km/h)
  u1 = 10 / 3.6

  d_v1, om1, v1, asx1, asy1, xP1, yP1, R1 = kinematika(
    u1, meshgrid_F, meshgrid_R, a, b
  )

  Z1 = np.copy(R1)

# Érvényes felülettartomány
  valid_surface = (meshgrid_R >= 0) & (xP1 <= 0)

# Kizárt tartomány az első grafikonon
  kizart_tartomany = (
    (deg_F_grid >= -5)
    & (deg_F_grid <= 0.0)
    & (deg_R_grid >= 0.0)
    & (deg_R_grid <= 5)
)

# Felület maszkolása
  Z1[~valid_surface | kizart_tartomany] = np.nan

# Ábra létrehozása
  fig1 = plt.figure(figsize=(9, 7))
  ax1 = fig1.add_subplot(111, projection="3d")
  ax1.view_init(elev=25, azim=120)

  surf1 = ax1.plot_surface(
    deg_F_grid,
    deg_R_grid,
    Z1,
    cmap="viridis_r",
    alpha=0.75,
    rcount=100,
    ccount=100,
  )

# Célértékhez tartozó piros vonal
  cel = -30 / 15

  if cel in res1:
    dF_line = np.asarray(res1[cel]["d_F"])
    dR_line = np.asarray(res1[cel]["d_R"])
    R_line = np.asarray(res1[cel]["R"])

    # A kinematika függvény radiánban várja a kormányszögeket
    _, _, _, _, _, xP_line, _, _ = kinematika(
        u1,
        np.deg2rad(dF_line),
        np.deg2rad(dR_line),
        a,
        b,
    )

    # A piros vonal érvényességi feltételei
    valid_line = (
        (dR_line >= 0)
        & (xP_line <= 0)
        & ~(
            (dF_line >= -5)
            & (dF_line <= 0.0)
            & (dR_line >= 0.0)
            & (dR_line <= 5)
        )
    )

    # Érvénytelen pontok megszakítják a vonalat
    dF_plot = np.where(valid_line, dF_line, np.nan)
    dR_plot = np.where(valid_line, dR_line, np.nan)
    R_plot = np.where(valid_line, R_line, np.nan)

    ax1.plot(
        dF_plot,
        dR_plot,
        R_plot,
        "r-",
        linewidth=3.5,
        label=r"Cél SWA = -30° ($\delta=-2^\circ$)",
    )

  ax1.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax1.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax1.set_zlabel("R [m]", labelpad=8)
  ax1.legend()

  plt.tight_layout()

  # 2. Grafikon: ay felület (50 km/h)
  u2 = 50 / 3.6
  d_v2, om2, v2, asx2, asy2, xP2, yP2, R2 = kinematika(
      u2, meshgrid_F, meshgrid_R, a, b
  )
  _, ay_d2, _ = gyorsulas_sofor(asx2, asy2, om2, X_driver, Y_driver)
  Z2 = np.abs(ay_d2)
  Z2[(meshgrid_R < 0) | (xP2 > 0)] = np.nan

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
  if -5/15 in res2:
    ax2.plot(
        res2[-5/15]['d_F'],
        res2[-5/15]['d_R'],
        res2[-5/15]['ay'],
        'c-',
        linewidth=3.5,
        label='SWA = -5° ($\delta$=-0,33°)',
    )
  if -10/15 in res2:
    ax2.plot(
        res2[-10/15]['d_F'],
        res2[-10/15]['d_R'],
        res2[-10/15]['ay'],
        'g-',
        linewidth=3.5,
        label='SWA = -10° ($\delta$=-0,67°)',
    )
    ax2.set_xlabel('$\delta_F [°]$', labelpad=8)
  ax2.set_ylabel('$\delta_R [°]$', labelpad=8)
  ax2.set_zlabel('$a_{y_sofőr} [m/s²]$', labelpad=8)
  ax2.legend()
  plt.tight_layout()

  # 3. Grafikon: ay felület (90 km/h)
  u3 = 90 / 3.6
  d_v3, om3, v3, asx3, asy3, xP3, yP3, R3 = kinematika(
      u3, meshgrid_F, meshgrid_R, a, b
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
  if -1/15 in res3:
    ax3.plot(
        res3[-1/15]['d_F'],
        res3[-1/15]['d_R'],
        res3[-1/15]['ay'],
        'c-',
        linewidth=3.5,
        label='SWA = -1° ($\delta$=-0,067°)',
    )
  if -5/15 in res3:
    ax3.plot(
        res3[-5/15]['d_F'],
        res3[-5/15]['d_R'],
        res3[-5/15]['ay'],
        'g-',
        linewidth=3.5,
        label='SWA = -5° ($\delta$=-0,33°)',
    )
  ax3.set_xlabel('$\delta_F [°]$', labelpad=8)
  ax3.set_ylabel('$\delta_R [°]$', labelpad=8)
  ax3.set_zlabel('$a_{y_sofőr} [m/s²]$', labelpad=8)
  ax3.legend()
  plt.tight_layout()

  # 4. Grafikon: ay felület (130 km/h)
  u4 = 130 / 3.6
  d_v4, om4, v4, asx4, asy4, xP4, yP4, R4 = kinematika(
      u4, meshgrid_F, meshgrid_R, a, b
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
  if -1/15 in res4:
    ax4.plot(
        res4[-1/15]['d_F'],
        res4[-1/15]['d_R'],
        res4[-1/15]['ay'],
        'm-',
        linewidth=3.5,
        label='SWA = -1° ($\delta$=-0,067°)',
    )
  ax4.set_xlabel('$\delta_F [°]$', labelpad=8)
  ax4.set_ylabel('$\delta_R [°]$', labelpad=8)
  ax4.set_zlabel('$a_{y_sofőr} [m/s²]$', labelpad=8)
  ax4.legend()
  plt.tight_layout()

  plt.show()

  # ----------------------------------------------------
  # PLUSZ 1. GRAFIKON: delta_F / delta_R arány - sofőr oldalgyorsulás
  # ----------------------------------------------------
  fig5 = plt.figure(figsize=(9, 7))
  ax5 = fig5.add_subplot(111)

  esetek_1 = [
      (10, -30/15, res1),
      (50, -5/15, res2),
      (50, -10/15, res2),
      (90, -1/15, res3),
      (90, -5/15, res3),
      (130, -1/15, res4),
  ]

  for V_kmh, cel_d, eredmenyek in esetek_1:
    if cel_d not in eredmenyek:
      continue

    data = eredmenyek[cel_d]
    d_F = data['d_F']
    d_R = data['d_R']
    ay = data['ay']

    # A 0°-hoz közeli hátsó kormányszögnél az arány
    ratio = np.divide(
        d_F,
        d_R,
        out=np.full_like(d_F, np.nan, dtype=float),
        where=np.abs(d_R) > 1e-12,
    )

    mask = np.isfinite(ratio) & np.isfinite(ay) & (ratio >= -5.0) & (ratio <= 5.0)
    if not np.any(mask):
      continue

    x = ratio[mask]
    y = ay[mask]
    order = np.argsort(x)

    ax5.plot(
        x[order],
        y[order],
        linewidth=2.0,
        label=f'{V_kmh} km/h, cél delta = {cel_d}°',
    )

  ax5.set_xlim(-5.0, 5.0)
  ax5.set_xlabel(r'$\delta_F / \delta_R$ [-]')
  ax5.set_ylabel(r'$a_{y,D}$ [m/s²]')
  ax5.set_title('Kormányzási arány és a sofőr oldalgyorsulása')
  ax5.grid(True)
  ax5.legend()
  plt.tight_layout()

  # ----------------------------------------------------
  # PLUSZ 2. GRAFIKON: delta_F / delta_R arány - kanyarodási sugár R <= 15 m feltétellel
  # ----------------------------------------------------
  fig6 = plt.figure(figsize=(9, 7))
  ax6 = fig6.add_subplot(111)

  esetek_2 = [
      (10, -30/15, res1),
      (50, -5/15, res2),
      (50, -10/15, res2),
      (90, -1/15, res3),
      (90, -5/15, res3),
      (130, -1/15, res4),
  ]

  for V_kmh, cel_d, eredmenyek in esetek_2:
    if cel_d not in eredmenyek:
      continue

    data = eredmenyek[cel_d]
    d_F = data['d_F']
    d_R = data['d_R']
    R_vals = data['R']

    ratio = np.divide(
        d_F,
        d_R,
        out=np.full_like(d_F, np.nan, dtype=float),
        where=np.abs(d_R) > 1e-12,
    )

    mask = (
        np.isfinite(ratio)
        & np.isfinite(R_vals)
        & (ratio >= -5.0)
        & (ratio <= 5.0)
        & (R_vals <= 15.0)
    )
    if not np.any(mask):
      continue

    x = ratio[mask]
    y = R_vals[mask]
    order = np.argsort(x)

    ax6.plot(
        x[order],
        y[order],
        linewidth=2.0,
        label=f'{V_kmh} km/h, cél delta = {cel_d}°',
    )

  ax6.set_xlim(-5.0, 5.0)
  ax6.set_ylim(bottom=0.0, top=15.0)
  ax6.set_xlabel(r'$\delta_F / \delta_R$ [-]')
  ax6.set_ylabel(r'$R$ [m]')
  ax6.set_title('Kormányzási arány és a kanyarodási sugár')
  ax6.grid(True)
  ax6.legend()
  plt.tight_layout()

  plt.show()