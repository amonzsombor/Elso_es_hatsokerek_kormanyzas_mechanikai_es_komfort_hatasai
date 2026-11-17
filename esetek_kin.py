# Kinematikus bicikli modell összkerék kormányzásra
import matplotlib.pyplot as plt
import numpy as np
from contourpy import contour_generator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from lateral_comfort_functions import an_optimal_NDRA, an_optimal_noNDRA, radius_and_delta

import os

mappa = r"C:\Users\User\Documents\egyetem\Szakdolgozat\képek"
os.makedirs(mappa, exist_ok=True)

import matplotlib as mpl

# PDF-export beállítások
mpl.rcParams["path.simplify"] = True
mpl.rcParams["path.simplify_threshold"] = 0.1

# Betűtípusok megfelelő beágyazása PDF-be
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["pdf.use14corefonts"] = False

# Alapértelmezett mentési formátum
mpl.rcParams["savefig.format"] = "pdf"

from matplotlib.ticker import MaxNLocator

# Központi ábraformázás
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

def format_axes(ax):
    ax.tick_params(axis="both", labelsize=10)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    if hasattr(ax, "zaxis"):
        ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="z", labelsize=10)
def felulnezet_abrak(
    nev, X, Y, Z, cmap=None, color=None, alpha=0.75,
    gorbek=None, xlim=None, ylim=None, zlabel=""
):
    fig_top = plt.figure(figsize=(6, 4.5))
    ax_top = fig_top.add_subplot(111, projection="3d")

    # Felület kirajzolása
    if cmap is not None:
        ax_top.plot_surface(
            X, Y, Z,
            cmap=cmap,
            alpha=alpha,
            rcount=50,
            ccount=50,
            rasterized=True
        )
    else:
        ax_top.plot_surface(
            X, Y, Z,
            color=color,
            alpha=alpha,
            rcount=50,
            ccount=50,
            rasterized=True
        )

    # Célgörbék kirajzolása
    if gorbek is not None:
        for x, y, z, stilus in gorbek:
            ax_top.plot(x, y, z, **stilus)

    ax_top.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
    ax_top.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
    ax_top.set_zlabel(zlabel, labelpad=8)

    if xlim is not None:
        ax_top.set_xlim(*xlim)

    if ylim is not None:
        ax_top.set_ylim(*ylim)

    # Felülnézeti kameraállás
    ax_top.view_init(elev=90, azim=-90)
    format_axes(ax_top)
    ax_top.set_zticks([])
 

    if gorbek is not None:
        ax_top.legend(
            loc="upper left",
            bbox_to_anchor=(1.20, 1.0),
            fontsize=10
        )

    fig_top.subplots_adjust(
        left=0.05, right=0.85, bottom=0.12, top=0.92
    )

    fig_top.savefig(
        os.path.join(mappa, nev),
        format="pdf",
        bbox_inches="tight"
    )

    return fig_top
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
  # Súlyponti gyorsulások stacioner kanyarodásnál
  a_sx = -v * omega_z
  a_sy = u * omega_z

  # Sebességpólus (ICR) koordinátái a súlyponthoz képest
  denom = tan_F - tan_R
  x_P = np.divide(
      -(a * tan_R + b * tan_F),
      denom,
      out=np.full_like(denom, np.nan, dtype=float),
      where=denom != 0,
  )
  y_P = np.divide(
      a + b,
      denom,
      out=np.full_like(denom, np.nan, dtype=float),
      where=denom != 0,
  )

  # Kanyarodási sugár a súlyponthoz képest
  R = np.divide(
      np.hypot(a * tan_R + b * tan_F, a + b),
      np.abs(denom),
      out=np.full_like(denom, np.inf, dtype=float),
      where=denom != 0,
  )

  return delta_veh, omega_z, v, a_sx, a_sy, x_P, y_P, R


def gyorsulas_sofor(a_sx, a_sy, omega_z, X_d, Y_d):
  """Gyorsulások kiszámítása a sofőr pozíciójában."""
  ax_driver = a_sx - X_d * (omega_z**2)
  ay_driver = a_sy - Y_d * (omega_z**2)
  a_total_driver = np.sqrt(ax_driver**2 + ay_driver**2)
  return ax_driver, ay_driver, a_total_driver


def ratio_grafikon_adatok(
    V_kmh, cel_d, csak_ellenfazis=False, csak_azonosfazis=False
):
  """Sűrű görbeadatokat számít a cél-delta és a kormányzási arány ábrázolásához."""
  d_R_deg = np.linspace(-25.0, 25.0, 20001)
  d_R = np.radians(d_R_deg)
  tan_F = (
      (a + b) * np.tan(np.radians(cel_d)) - a * np.tan(d_R)
  ) / b
  d_F = np.arctan(tan_F)
  d_F_deg = np.degrees(d_F)

  _, omega_z, _, a_sx, a_sy, x_P, _, R = kinematika(
      V_kmh / 3.6, d_F, d_R, a, b
  )
  _, ay_driver, _ = gyorsulas_sofor(
      a_sx, a_sy, omega_z, X_driver, Y_driver
  )
  ratio = np.divide(
      d_F_deg,
      d_R_deg,
      out=np.full_like(d_F_deg, np.nan),
      where=np.abs(d_R_deg) > 1e-12,
  )

  valid = (
        (d_F_deg >= -45.0)
        & (d_F_deg <= 0.0)
        & (x_P <= 0.0)
        & np.isfinite(ratio)
        & np.isfinite(ay_driver)
        & np.isfinite(R)
        & (ratio >= -5.0)
        & (ratio <= 5.0)
  )

  if csak_ellenfazis:
    valid &= d_R_deg >= 0.0
  elif csak_azonosfazis:
    valid &= d_R_deg <= 0.0

  return (
      np.where(valid, ratio, np.nan),
      np.where(valid, np.abs(ay_driver), np.nan),
      np.where(valid, R, np.nan),
  )


def overlay_comfort_surfaces(ax, calculated, V_kmh, signed_R, side_slip):
    models = (
        ("nem NDRA", an_optimal_noNDRA, "cyan"),
        ("NDRA", an_optimal_NDRA, "orange"),
    )

    x_grid = np.degrees(meshgrid_F)
    y_grid = np.degrees(meshgrid_R)

    handles = [
        Patch(
            facecolor="gray",
            alpha=0.6,
            label=r"Számolt $|a_{y,\mathrm{sofőr}}|$"
        )
    ]

    # A két komfortfelület kirajzolása
    for name, model, color in models:
        comfort_surface = model(
            V_kmh / 3.6,
            signed_R,
            side_slip
        ).a_opt

        valid = (
            np.isfinite(calculated)
            & np.isfinite(comfort_surface)
        )

        ax.plot_surface(
            x_grid,
            y_grid,
            np.where(valid, comfort_surface, np.nan),
            color="gray",
            alpha=0.3,
            linewidth=0,
            rasterized=True,
        )

    return models


def becsult_komfortmegoldas(d_F, d_R, ay, comfort):
    """
    Metszéspont hiányában megbecsüli a célgörbe legközelebbi
    komfortpontját. A becslés a d_R szerinti lokális másodfokú
    interpolációt használja, ha annak feltételei teljesülnek.
    """

    d_F = np.asarray(d_F, dtype=float)
    d_R = np.asarray(d_R, dtype=float)
    ay = np.asarray(ay, dtype=float)
    comfort = np.asarray(comfort, dtype=float)

    valid = (
        np.isfinite(d_F)
        & np.isfinite(d_R)
        & np.isfinite(ay)
        & np.isfinite(comfort)
    )

    d_F = d_F[valid]
    d_R = d_R[valid]
    ay = ay[valid]
    comfort = comfort[valid]

    if len(d_R) == 0:
        return None

    # Rendezés a hátsó kormányszög szerint
    order = np.argsort(d_R)

    d_F = d_F[order]
    d_R = d_R[order]
    ay = ay[order]
    comfort = comfort[order]

    difference = ay - comfort

    # A legkisebb abszolút eltérésű mintapont
    i = np.argmin(np.abs(difference))

    dR_est = d_R[i]

    # Másodfokú interpoláció, ha van két szomszédos pont
    if (
        0 < i < len(d_R) - 1
        and difference[i - 1] * difference[i + 1] > 0
    ):
        x_local = d_R[i - 1:i + 2]
        y_local = difference[i - 1:i + 2]

        coeff = np.polyfit(x_local, y_local, 2)
        A, B, C = coeff

        # Pozitív különbségnél lokális minimum,
        # negatív különbségnél lokális maximum szükséges.
        megfelelő_görbület = (
            (difference[i] > 0 and A > 0)
            or (difference[i] < 0 and A < 0)
        )

        if abs(A) > 1e-12 and megfelelő_görbület:
            vertex = -B / (2 * A)

            if x_local[0] <= vertex <= x_local[-1]:
                dR_est = vertex

    # A többi mennyiség lineáris interpolációja
    dF_est = np.interp(dR_est, d_R, d_F)
    ay_est = np.interp(dR_est, d_R, ay)
    comfort_est = np.interp(dR_est, d_R, comfort)

    difference_est = ay_est - comfort_est

    return {
        "d_F": dF_est,
        "d_R": dR_est,
        "ay": ay_est,
        "comfort": comfort_est,
        "difference": difference_est,
        "a_est": (ay_est + comfort_est) / 2.0,
    }


def add_comfort_intersections(
    ax, curve, V_kmh, target_swa, models, swa_color
):
    d_F = np.asarray(curve["d_F"])
    d_R = np.asarray(curve["d_R"])
    ay = np.asarray(curve["ay"])

    valid = (
        np.isfinite(d_F)
        & np.isfinite(d_R)
        & np.isfinite(ay)
    )

    # Csak érvényes pontok megtartása
    d_F = d_F[valid]
    d_R = d_R[valid]
    ay = ay[valid]

    # A pontok rendezése a hátsó kormányszög szerint.
    # Így a görbe mentén egymást követő pontokat vizsgáljuk.
    order = np.argsort(d_R)

    d_F = d_F[order]
    d_R = d_R[order]
    ay = ay[order]

    # Geometriai mennyiségek a célgörbe mentén
    signed_R_curve, side_slip_curve = radius_and_delta(
        np.radians(d_F),
        np.radians(d_R),
        a,
        b
    )

    handles = []

    for name, model, color in models:

        comfort = model(
            V_kmh / 3.6,
            signed_R_curve,
            side_slip_curve
        ).a_opt

        difference = ay - comfort

        valid_model = (
            np.isfinite(comfort)
            & np.isfinite(difference)
        )

        # Diagnosztika: a számított és komfortgyorsulás tartománya
        valid_diag = valid_model

        if np.any(valid_diag):

            ay_valid = ay[valid_diag]
            comfort_valid = comfort[valid_diag]
            diff_valid = difference[valid_diag]

            min_abs_idx = np.argmin(np.abs(diff_valid))

            print(
                f"\n--- DIAGNOSZTIKA | "
                f"V = {V_kmh:.0f} km/h | "
                f"SWA = {target_swa:.0f}° | {name} ---"
            )

            print(
                f"Számított |ay| tartománya: "
                f"{np.min(ay_valid):.3f} – "
                f"{np.max(ay_valid):.3f} m/s²"
            )

            print(
                f"Komfortérték tartománya: "
                f"{np.min(comfort_valid):.3f} – "
                f"{np.max(comfort_valid):.3f} m/s²"
            )

            print(
                f"Különbség tartománya (ay - komfort): "
                f"{np.min(diff_valid):.3f} – "
                f"{np.max(diff_valid):.3f} m/s²"
            )

            print(
                f"Legkisebb abszolút eltérés: "
                f"{abs(diff_valid[min_abs_idx]):.6f} m/s²"
            )

            print(
                f"Ehhez tartozó ay: "
                f"{ay_valid[min_abs_idx]:.3f} m/s²"
            )

            print(
                f"Ehhez tartozó komfortérték: "
                f"{comfort_valid[min_abs_idx]:.3f} m/s²"
            )

        # Az összes megtalált metszéspont tárolása
        intersections = []

        for i in range(len(difference) - 1):

            if not (valid_model[i] and valid_model[i + 1]):
                continue

            d0 = difference[i]
            d1 = difference[i + 1]

            # Metszéspont keresése előjelváltás alapján
            if d0 == 0:
                t = 0.0
            elif d0 * d1 < 0:
                t = d0 / (d0 - d1)
            else:
                continue

            # Interpoláció
            dF_int = d_F[i] + t * (d_F[i + 1] - d_F[i])
            dR_int = d_R[i] + t * (d_R[i + 1] - d_R[i])

            ay_int = ay[i] + t * (ay[i + 1] - ay[i])
            comfort_int = (
                comfort[i] + t * (comfort[i + 1] - comfort[i])
            )

            a_int = (ay_int + comfort_int) / 2.0

            intersections.append(
                (a_int, dF_int, dR_int)
            )

        if intersections:

            # A legkisebb komfortgyorsulású metszéspont kiválasztása
            best = min(intersections, key=lambda p: p[0])

            a_min, dF_min, dR_min = best

            marker = "o" if name == "nem NDRA" else "s"

            ax.scatter(
                dF_min,
                dR_min,
                a_min,
                color=swa_color,
                edgecolors="black",
                linewidths=1.5,
                s=160,
                marker=marker,
                depthshade=False,
                zorder=10,
            )

            label = (
                rf"$a_{{\mathrm{{komfort,\ {name}}}}}"
                rf"={a_min:.2f}\ \mathrm{{m/s^2}}$"
            )

            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=swa_color,
                    marker=marker,
                    markerfacecolor=swa_color,
                    markeredgecolor="black",
                    markeredgewidth=1.5,
                    linestyle="None",
                    label=label,
                )
            )

            print(
                f"V = {V_kmh:.0f} km/h | "
                f"SWA = {target_swa:.0f}° | "
                f"{name} | "
                f"Minimum metszéspont: {a_min:.3f} m/s² | "
                f"d_F = {dF_min:.3f}° | "
                f"d_R = {dR_min:.3f}° | "
                f"Összes talált metszés: {len(intersections)}"
            )


        else:

            print(
                f"V = {V_kmh:.0f} km/h | "
                f"SWA = {target_swa:.0f}° | "
                f"{name}: nincs valódi metszéspont."
            )

            estimate = becsult_komfortmegoldas(
                d_F,
                d_R,
                ay,
                comfort
            )

            if estimate is not None:

                dF_est = estimate["d_F"]
                dR_est = estimate["d_R"]
                a_est = estimate["a_est"]
                error = abs(estimate["difference"])

                marker = "o" if name == "nem NDRA" else "s"

                ax.scatter(
                    dF_est,
                    dR_est,
                    a_est,
                    color=swa_color,
                    edgecolors="black",
                    linewidths=1.5,
                    s=160,
                    marker=marker,
                    depthshade=False,
                    zorder=10,
                )

                label = (
                    rf"$a_{{\mathrm{{komfort,\ {name}}}}}"
                    rf"\approx {a_est:.2f}\ \mathrm{{m/s^2}}$"
                    "\n(interpolált becslés)"
                )

                handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=swa_color,
                        marker=marker,
                        markerfacecolor=swa_color,
                        markeredgecolor="black",
                        markeredgewidth=1.5,
                        linestyle="None",
                        label=label,
                    )
                )

                print(
                    f"  INTERPOLÁLT BECSLÉS | "
                    f"a = {a_est:.3f} m/s² | "
                    f"d_F = {dF_est:.3f}° | "
                    f"d_R = {dR_est:.3f}° | "
                    f"Eltérés = {error:.6f} m/s²"
                )

            else:
                print("  Nem áll rendelkezésre elegendő érvényes adat a becsléshez.")



    return handles


# ==========================================
# Esetek vizsgálata
# ==========================================

# Rács a kormányszögek vizsgálatához
delta_F_deg = -np.linspace(0.1, 45.0, 1000)
delta_R_deg = np.linspace(-25.0, 25.0, 1000)
DELTA_TOLERANCE_DEG = 0.005
meshgrid_F, meshgrid_R = np.meshgrid(
    np.radians(delta_F_deg), np.radians(delta_R_deg)
)


def vizsgal_eset(
    V_kmh, cel_deltak_deg, csak_ellenfazis=True, delta_tolerance_deg=0.01
):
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
    delta_mask = valid_mask & (
        np.abs(np.degrees(delta_veh) - cel_d) < delta_tolerance_deg
    )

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
    delta_vals = np.degrees(delta_veh[idx])

    # A görbepontok rendezése a hátsó kormányszög szerint
    order = np.argsort(r_vals)

    f_vals = f_vals[order]
    r_vals = r_vals[order]
    ay_vals = ay_vals[order]
    R_vals = R_vals[order]
    xP_vals = xP_vals[order]
    delta_vals = delta_vals[order]

    eredmenyek[cel_d] = {
        'd_F': f_vals,
        'd_R': r_vals,
        'ay': ay_vals,
        'R': R_vals,
        'xP': xP_vals,
        'delta': delta_vals,
        'a_sy': a_sy[idx],
    }

  return eredmenyek

def komfort_felulnezet(V_kmh, Z, eredmenyek, celok, fajlnev, ax_eredeti):
    fig_top = plt.figure(figsize=(6, 4.5))
    ax_top = fig_top.add_subplot(111, projection="3d")

    # Számított oldalgyorsulás felülete
    ax_top.plot_surface(
        deg_F_grid,
        deg_R_grid,
        Z,
        color="yellow",
        alpha=0.45,
        rcount=50,
        ccount=50,
        rasterized=True
    )
    # Tengelyhatárok átvétele a normál ábráról
    ax_top.set_xlim(ax_eredeti.get_xlim())
    ax_top.set_ylim(ax_eredeti.get_ylim())

    # Komfortfelületek
    models = overlay_comfort_surfaces(
        ax_top, Z, V_kmh, signed_R, side_slip
    )

    intersection_handles = []

    # Célgörbék és komfortmetszéspontok
    for target, color in celok:
        if target not in eredmenyek:
            continue

        curve = eredmenyek[target]

        ax_top.plot(
            curve["d_F"],
            curve["d_R"],
            curve["ay"],
            color=color,
            linewidth=3.5,
            label=rf"SWA = {target * 15:.0f}°"
        )

        intersection_handles.extend(
            add_comfort_intersections(
                ax_top,
                curve,
                V_kmh,
                target * 15,
                models,
                color
            )
        )

    # Tengelyek és jelmagyarázat
    ax_top.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
    ax_top.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
    ax_top.set_zlabel(
        r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]",
        labelpad=8
    )

    format_axes(ax_top)

    handles, labels = ax_top.get_legend_handles_labels()

    handles.append(
        Patch(
            facecolor="gray",
            alpha=0.6,
            label=r"Számolt $|a_{y,\mathrm{sofőr}}|$"
        )
    )
    labels.append(r"Számolt $|a_{y,\mathrm{sofőr}}|$")

    ax_top.legend(
        handles + intersection_handles,
        labels + [
            handle.get_label()
            for handle in intersection_handles
        ],
        loc="upper left",
        bbox_to_anchor=(1.20, 1.0),
        fontsize=9
    )

    ax_top.set_xlim(-2, 0)
    ax_top.set_ylim(-2, 2)

    # Felülnézeti kameraállás
    ax_top.view_init(elev=90, azim=-90)
    ax_top.set_zticks([])
    fig_top.subplots_adjust(
        left=0.05, right=0.85, bottom=0.12, top=0.92
    )

    fig_top.savefig(
        os.path.join(mappa, fajlnev),
        format="pdf",
        bbox_inches="tight"
    )

    return fig_top

if __name__ == '__main__':
  # ----------------------------------------------------
  # 1. ESET: V = 10 km/h, SWA = -30 deg, minimális R keresése
  # ----------------------------------------------------
  res1 = vizsgal_eset(
      V_kmh=10,
      cel_deltak_deg=[-30 / 15],
      csak_ellenfazis=True,
      delta_tolerance_deg=DELTA_TOLERANCE_DEG,
  )
  if -30/15 in res1:
    data = res1[-30/15]
    min_R_idx = np.argmin(data['R'])
    print(f"\n1. ESET EREDMÉNYE (V = 10 km/h, Cél SWA = -30°):")
    print(f"  Minimális kanyarodási sugár (R_min): {data['R'][min_R_idx]:.3f} m")
    print(f"  Optimális d_F: {data['d_F'][min_R_idx]:.2f}°")
    print(f"  Optimális d_R: {data['d_R'][min_R_idx]:.2f}°")
    delta_actual = data['delta'][min_R_idx]
    print(
        f"  Elért delta: {delta_actual:.3f}°"
        f" (SWA = {delta_actual * 15:.2f}°; célhiba <"
        f" {DELTA_TOLERANCE_DEG * 15:.3f}° SWA)"
    )
    print(f"  Sebességpólus x_P pozíciója: {data['xP'][min_R_idx]:.3f} m" ' (súlypont mögött)')
    delta_check = kinematika(
        10 / 3.6, np.radians(-2.0), np.radians(-2.0), a, b
    )[0]
    print(
        "  Azonos kormányzás ellenőrzése: d_F = d_R = -2.00°"
        f" -> delta = {np.degrees(delta_check):.3f}°"
        f" (SWA = {np.degrees(delta_check) * 15:.2f}°; R = ∞)"
    )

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
  # ÖSSZEHASONLÍTÓ GRAFIKON KIRAJZOLÁSA 
  # ----------------------------------------------------
  deg_F_grid = np.degrees(meshgrid_F)
  deg_R_grid = np.degrees(meshgrid_R)


  # 2. Grafikon: ay felület (50 km/h)
  u2 = 50 / 3.6
  d_v2, om2, v2, asx2, asy2, xP2, yP2, R2 = kinematika(
      u2, meshgrid_F, meshgrid_R, a, b
  )
  _, ay_d2, _ = gyorsulas_sofor(asx2, asy2, om2, X_driver, Y_driver)
  Z2 = np.abs(ay_d2)
  Z2[(meshgrid_R < 0) | (xP2 > 0)] = np.nan

  fig2 = plt.figure(figsize=(6, 4.5))
  ax2 = fig2.add_subplot(111, projection='3d')
  surf2 = ax2.plot_surface(
      deg_F_grid,
      deg_R_grid,
      Z2,
      color="yellow",
      alpha=0.45,
      rcount=50,
      ccount=50,    rasterized=True,
  )
  if -5/15 in res2:
    ax2.plot(
        res2[-5/15]['d_F'],
        res2[-5/15]['d_R'],
        res2[-5/15]['ay'],
        'c-',
        linewidth=3.5,
        label='SWA = -5° (' r"$\delta$=-0.33°)",
    )
  if -10/15 in res2:
    ax2.plot(
        res2[-10/15]['d_F'],
        res2[-10/15]['d_R'],
        res2[-10/15]['ay'],
        'g-',
        linewidth=3.5,
        label='SWA = -10° (' r"$\delta$=-0.67°)",
    )
  ax2.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax2.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax2.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]", labelpad=8)
  format_axes(ax2)
  ax2.legend(
      loc='upper left',
      bbox_to_anchor=(1.20, 1.0),
      fontsize=10
  )
  ax2.set_xlim(-2, 0)   # delta_F: -2° és 0° között
  ax2.set_ylim(-2, 2)  # delta_R: -2° és 2° között
  fig2.subplots_adjust(left=0.05, right=0.85, bottom=0.12, top=0.92)
  fig2.savefig(os.path.join(mappa, "Figure_2_kin.pdf"),
             format="pdf",     bbox_inches="tight")
  felulnezet_abrak(
          "Figure_2_kin_felulnezet.pdf",
          deg_F_grid,
          deg_R_grid,
          Z2,
          color="yellow",
          alpha=0.45,
          gorbek=[
              (res2[-5/15]["d_F"], res2[-5/15]["d_R"],
              res2[-5/15]["ay"],
              {"color": "c", "linewidth": 3.5, "label": "SWA = -5°"}),
              (res2[-10/15]["d_F"], res2[-10/15]["d_R"],
              res2[-10/15]["ay"],
              {"color": "g", "linewidth": 3.5, "label": "SWA = -10°"})
          ],
          xlim=(-2, 0),
          ylim=(-2, 2),
          zlabel=r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]"
  )
  # 3. Grafikon: ay felület (90 km/h)
  u3 = 90 / 3.6
  d_v3, om3, v3, asx3, asy3, xP3, yP3, R3 = kinematika(
      u3, meshgrid_F, meshgrid_R, a, b
  )
  _, ay_d3, _ = gyorsulas_sofor(asx3, asy3, om3, X_driver, Y_driver)
  Z3 = np.abs(ay_d3)
  Z3[xP3 > 0] = np.nan

  fig3 = plt.figure(figsize=(6, 4.5))
  ax3 = fig3.add_subplot(111, projection='3d')
  surf3 = ax3.plot_surface(
      deg_F_grid,
      deg_R_grid,
      Z3,
      color="yellow",
      alpha=0.45,
      rcount=50,
      ccount=50,
      rasterized=True
  )
  if -1/15 in res3:
    ax3.plot(
        res3[-1/15]['d_F'],
        res3[-1/15]['d_R'],
        res3[-1/15]['ay'],
        'c-',
        linewidth=3.5,
        label='SWA = -1° (' r"$\delta$=-0.067°)",
    )
  if -5/15 in res3:
    ax3.plot(
        res3[-5/15]['d_F'],
        res3[-5/15]['d_R'],
        res3[-5/15]['ay'],
        'g-',
        linewidth=3.5,
        label='SWA = -5° (' r"$\delta$=-0.33°)",
    )
  ax3.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax3.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax3.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]", labelpad=8)
  format_axes(ax3)
  ax3.legend(
      loc='upper left',
      bbox_to_anchor=(1.20, 1.0),
      fontsize=10
  )
  ax3.set_xlim(-2, 0)   # delta_F: -2° és 0° között
  ax3.set_ylim(-2, 2)  # delta_R: -2° és 2° között
  fig3.subplots_adjust(left=0.05, right=0.85, bottom=0.12, top=0.92)
  fig3.savefig(os.path.join(mappa, "Figure_3_kin.pdf"),
             format="pdf",     bbox_inches="tight")
  felulnezet_abrak(
    "Figure_3_kin_felulnezet.pdf",
    deg_F_grid,
    deg_R_grid,
    Z3,
      color="yellow",
      alpha=0.45,
    gorbek=[
        (res3[-1/15]["d_F"], res3[-1/15]["d_R"],
         res3[-1/15]["ay"],
         {"color": "c", "linewidth": 3.5, "label": "SWA = -1°"}),
        (res3[-5/15]["d_F"], res3[-5/15]["d_R"],
         res3[-5/15]["ay"],
         {"color": "g", "linewidth": 3.5, "label": "SWA = -5°"})
    ],
    xlim=(-2, 0),
    ylim=(-2, 2),
    zlabel=r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]"
  )

  # 4. Grafikon: ay felület (130 km/h)
  u4 = 130 / 3.6
  d_v4, om4, v4, asx4, asy4, xP4, yP4, R4 = kinematika(
      u4, meshgrid_F, meshgrid_R, a, b
  )
  _, ay_d4, _ = gyorsulas_sofor(asx4, asy4, om4, X_driver, Y_driver)
  Z4 = np.abs(ay_d4)
  Z4[xP4 > 0] = np.nan

  fig4 = plt.figure(figsize=(6, 4.5))
  ax4 = fig4.add_subplot(111, projection='3d')
  surf4 = ax4.plot_surface(
      deg_F_grid,
      deg_R_grid,
      Z4,
      color="yellow",
      alpha=0.45,
      rcount=50,
      ccount=50,
      rasterized=True
  )
  if -1/15 in res4:
    ax4.plot(
        res4[-1/15]['d_F'],
        res4[-1/15]['d_R'],
        res4[-1/15]['ay'],
        'm-',
        linewidth=3.5,
        label='SWA = -1° (' r"$\delta$=-0.067°)",
    )
  ax4.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax4.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax4.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]", labelpad=8)
  format_axes(ax4)
  ax4.legend(
      loc='upper left',
      bbox_to_anchor=(1.20, 1.0),
      fontsize=10
  )
  ax4.set_xlim(-2, 0)   # delta_F: -2° és 0° között
  ax4.set_ylim(-2, 2)  # delta_R: -2° és 2° között
  fig4.subplots_adjust(left=0.05, right=0.85, bottom=0.12, top=0.92)
  fig4.savefig(os.path.join(mappa, "Figure_4_kin.pdf"),
             format="pdf",     bbox_inches="tight")
  felulnezet_abrak(
    "Figure_4_kin_felulnezet.pdf",
    deg_F_grid,
    deg_R_grid,
    Z4,
    color="yellow",
    alpha=0.45,
    gorbek=[
        (res4[-1/15]["d_F"], res4[-1/15]["d_R"],
         res4[-1/15]["ay"],
         {"color": "m", "linewidth": 3.5, "label": "SWA = -1°"})
    ],
    xlim=(-2, 0),
    ylim=(-2, 2),
    zlabel=r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]"
  )
  plt.show()


  # ----------------------------------------------------
  # ÖSSZEHASONLÍTÓ GRAFIKON KIRAJZOLÁSA KOMFORTTAL
  # ----------------------------------------------------
  deg_F_grid = np.degrees(meshgrid_F)
  deg_R_grid = np.degrees(meshgrid_R)


# 1. Grafikon: Sugár R felület (10 km/h)
  u1 = 10 / 3.6
  r_plot_max = 15.0

  d_v1, om1, v1, asx1, asy1, xP1, yP1, R1 = kinematika(
    u1, meshgrid_F, meshgrid_R, a, b
  )

# Ábra létrehozása
  fig1 = plt.figure(figsize=(6, 4.5))
  ax1 = fig1.add_subplot(111, projection="3d")
  ax1.view_init(elev=25, azim=120)

  surf1 = ax1.plot_surface(
    deg_F_grid,
    deg_R_grid,
    np.minimum(R1, r_plot_max),
    cmap="viridis_r",
    alpha=0.75,
    rcount=50,
    ccount=50,
    vmin=0,
    vmax=r_plot_max,    
    rasterized=True,
  )

# Célértékhez tartozó piros vonal
  cel = -30 / 15

  if cel in res1:
    dF_line = np.asarray(res1[cel]["d_F"])
    dR_line = np.asarray(res1[cel]["d_R"])
    R_line = np.asarray(res1[cel]["R"])

    ax1.plot(
        dF_line,
        dR_line,
        R_line,
        "r-",
        linewidth=3.5,
        label=r"Cél SWA = -30° (" r"$\delta=-2^\circ$)",
    )

  ax1.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax1.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax1.set_zlabel("R [m]", labelpad=8)
  ax1.set_ylim(0, 25)
  ax1.set_zlim(0, r_plot_max)
  format_axes(ax1)
  ax1.legend(
    loc='upper left',
    bbox_to_anchor=(1.20, 1.0),
    fontsize=10
  )
  fig1.subplots_adjust(left=0.05, right=0.85, bottom=0.12, top=0.92)
  fig1.savefig(os.path.join(mappa, "Figure_1_kin.pdf"),
             format="pdf",     bbox_inches="tight")
  felulnezet_abrak(
    "Figure_1_kin_felulnezet.pdf",
    deg_F_grid,
    deg_R_grid,
    np.minimum(R1, r_plot_max),
    cmap="viridis_r",
    gorbek=[
        (
            res1[-30/15]["d_F"],
            res1[-30/15]["d_R"],
            res1[-30/15]["R"],
            {
                "color": "red",
                "linewidth": 3.5,
                "label": "SWA = -30°"
            }
        )
    ] if -30/15 in res1 else None,
    ylim=(0, 25),
    zlabel="R [m]"
)
  
  # 2. Grafikon: ay felület (50 km/h)
  u2 = 50 / 3.6
  d_v2, om2, v2, asx2, asy2, xP2, yP2, R2 = kinematika(
      u2, meshgrid_F, meshgrid_R, a, b
  )
  _, ay_d2, _ = gyorsulas_sofor(asx2, asy2, om2, X_driver, Y_driver)
  Z2 = np.abs(ay_d2)
  Z2[(meshgrid_R < 0) | (xP2 > 0)] = np.nan

  fig2 = plt.figure(figsize=(6, 4.5))
  ax2 = fig2.add_subplot(111, projection='3d')
  surf2 = ax2.plot_surface(
      deg_F_grid,
      deg_R_grid,
      Z2,
      color="yellow",
      alpha=0.45,
      rcount=50,
      ccount=50,
      rasterized=True
  )
  signed_R, side_slip = radius_and_delta(meshgrid_F, meshgrid_R, a, b)

  comfort_models2 = overlay_comfort_surfaces(
        ax2, Z2, 50, signed_R, side_slip
    )

  comfort_intersection_handles2 = []

  for target, color in [(-5/15, "c"), (-10/15, "g")]:

        if target in res2:
            curve = res2[target]

            ax2.plot(
                curve["d_F"],
                curve["d_R"],
                curve["ay"],
                color=color,
                linewidth=3.5,
                label=rf"SWA = {target * 15.0:.0f}° ($\delta={target:.3f}°$)",
            )

            comfort_intersection_handles2.extend(
                add_comfort_intersections(
                    ax2,
                    curve,
                    50,
                    target * 15,
                    comfort_models2,
                    color,
                )
            )

  ax2.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax2.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax2.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]", labelpad=8)
  handles, labels = ax2.get_legend_handles_labels()
  format_axes(ax2)
  handles, labels = ax2.get_legend_handles_labels()
  handles.append(
        Patch(
            facecolor="gray",
            alpha=0.6,
            label=r"Számolt $|a_{y,\mathrm{sofőr}}|$"
        )
  )
  labels.append(r"Számolt $|a_{y,\mathrm{sofőr}}|$")
  ax2.legend(
        handles + comfort_intersection_handles2,
        labels + [
            handle.get_label()
            for handle in comfort_intersection_handles2
        ],
        loc="upper left",
        bbox_to_anchor=(1.20, 1.0),
        fontsize=9
  )
  ax2.set_xlim(-2, 0)   
  ax2.set_ylim(-2, 2)  
  plt.tight_layout()
  fig2.savefig(os.path.join(mappa, "Figure_2_kin_kom.pdf"),
             format="pdf",     bbox_inches="tight")
  komfort_felulnezet(
    50, Z2, res2,
    [(-5/15, "c"), (-10/15, "g")],
    "Figure_2_kin_kom_felulnezet.pdf",
    ax2
)
 
  # 3. Grafikon: ay felület (90 km/h)
  u3 = 90 / 3.6
  d_v3, om3, v3, asx3, asy3, xP3, yP3, R3 = kinematika(
      u3, meshgrid_F, meshgrid_R, a, b
  )
  _, ay_d3, _ = gyorsulas_sofor(asx3, asy3, om3, X_driver, Y_driver)
  Z3 = np.abs(ay_d3)
  Z3[xP3 > 0] = np.nan

  fig3 = plt.figure(figsize=(6, 4.5))
  ax3 = fig3.add_subplot(111, projection='3d')
  surf3 = ax3.plot_surface(
      deg_F_grid,
      deg_R_grid,
      Z3,
      color="yellow",
      alpha=0.45,
      rcount=50,
      ccount=50,
      rasterized=True
  )
  comfort_models3 = overlay_comfort_surfaces(
        ax3, Z3, 90, signed_R, side_slip
  )

  comfort_intersection_handles3 = []

  for target, color in [(-1/15, "c"), (-5/15, "g")]:

        if target in res3:
            curve = res3[target]

            ax3.plot(
                curve["d_F"],
                curve["d_R"],
                curve["ay"],
                color=color,
                linewidth=3.5,
                label=rf"SWA = {target * 15.0:.0f}° ($\delta={target:.3f}°$)",
            )

            comfort_intersection_handles3.extend(
                add_comfort_intersections(
                    ax3,
                    curve,
                    90,
                    target * 15,
                    comfort_models3,
                    color,
                )
            )

  ax3.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax3.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax3.set_zlabel(r" $|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]", labelpad=8)
  handles, labels = ax3.get_legend_handles_labels()
  format_axes(ax3)
  handles, labels = ax3.get_legend_handles_labels()
  handles.append(
        Patch(
            facecolor="gray",
            alpha=0.6,
            label=r"Számolt $|a_{y,\mathrm{sofőr}}|$"
        )
  )
  labels.append(r"Számolt $|a_{y,\mathrm{sofőr}}|$")
  ax3.legend(
        handles + comfort_intersection_handles3,
        labels + [
            handle.get_label()
            for handle in comfort_intersection_handles3
        ],
        loc="upper left",
        bbox_to_anchor=(1.20, 1.0),
        fontsize=9
    )
  ax3.set_xlim(-2, 0)
  ax3.set_ylim(-2, 2)
  plt.tight_layout()
  fig3.savefig(os.path.join(mappa, "Figure_3_kin_kom.pdf"),
             format="pdf",     bbox_inches="tight")
  komfort_felulnezet(
    90, Z3, res3,
    [(-1/15, "c"), (-5/15, "g")],
    "Figure_3_kin_kom_felulnezet.pdf",
    ax3
)
  # 4. Grafikon: ay felület (130 km/h)
  u4 = 130 / 3.6
  d_v4, om4, v4, asx4, asy4, xP4, yP4, R4 = kinematika(
      u4, meshgrid_F, meshgrid_R, a, b
  )
  _, ay_d4, _ = gyorsulas_sofor(asx4, asy4, om4, X_driver, Y_driver)
  Z4 = np.abs(ay_d4)
  Z4[xP4 > 0] = np.nan

  fig4 = plt.figure(figsize=(6, 4.5))
  ax4 = fig4.add_subplot(111, projection='3d')
  surf4 = ax4.plot_surface(
      deg_F_grid,
      deg_R_grid,
      Z4,
      color="yellow",
      alpha=0.45,
      rcount=50,
      ccount=50,
      rasterized=True
  )
  comfort_models4 = overlay_comfort_surfaces(
        ax4, Z4, 130, signed_R, side_slip
    )

  comfort_intersection_handles4 = []

  target = -1/15

  if target in res4:
        curve = res4[target]

        ax4.plot(
            curve["d_F"],
            curve["d_R"],
            curve["ay"],
            color="m",
            linewidth=3.5,
            label=rf"SWA = {target * 15.0:.0f}° ($\delta={target:.3f}°$)",
        )

        comfort_intersection_handles4.extend(
            add_comfort_intersections(
                ax4,
                curve,
                130,
                target * 15,
                comfort_models4,
                "m",
            )
        )

  ax4.set_xlabel(r"$\delta_F$ [°]", labelpad=8)
  ax4.set_ylabel(r"$\delta_R$ [°]", labelpad=8)
  ax4.set_zlabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]", labelpad=8)
  handles, labels = ax4.get_legend_handles_labels()
  handles.append(
    Patch(
        facecolor="gray",
        alpha=0.6,
        label=r"Számolt $|a_{y,\mathrm{sofőr}}|$"
    )
  )
  labels.append(r"Számolt $|a_{y,\mathrm{sofőr}}|$")
  format_axes(ax4)
  ax4.legend(
      handles + comfort_intersection_handles4,
      labels + [handle.get_label() for handle in comfort_intersection_handles4],
      loc="upper left",
      bbox_to_anchor=(1.20, 1.0),
      fontsize=10
)
  ax4.set_xlim(-2, 0)
  ax4.set_ylim(-2, 2)
  plt.tight_layout()
  fig4.savefig(os.path.join(mappa, "Figure_4_kin_kom.pdf"),
             format="pdf",     bbox_inches="tight")
  komfort_felulnezet(
    130, Z4, res4,
    [(-1/15, "m")],
    "Figure_4_kin_kom_felulnezet.pdf",
    ax4
  )
  plt.show()


# ----------------------------------------------------
# PLUSZ 1. GRAFIKONOK: delta_F / delta_R arány - sofőr oldalgyorsulás
# Külön diagram sebességenként
# ----------------------------------------------------

esetek = [
    (10, -30/15, res1),
    (50, -5/15, res2),
    (50, -10/15, res2),
    (90, -1/15, res3),
    (90, -5/15, res3),
    (130, -1/15, res4),
]

for sorszam, V_kmh in enumerate((10, 50, 90, 130), start=1):
    fig5 = plt.figure(figsize=(6, 4.5))
    ax5 = fig5.add_subplot(111)

    for V, cel_d, eredmenyek in esetek:
        if V != V_kmh:
            continue

        if cel_d not in eredmenyek:
            continue

        ratio, ay, _ = ratio_grafikon_adatok(
            V,
            cel_d,
            csak_ellenfazis=V in (10, 50),
            csak_azonosfazis=V in (90, 130),
        )

        if not np.isfinite(ay).any():
            continue

        ax5.plot(
            ratio,
            ay,
            linewidth=2.0,
            label=f'SWA = {cel_d * 15:.0f}°',
        )

    # Tengelybeállítások sebességenként
    if V_kmh in (10, 50):
        ax5.set_xlim(-5.0, 0)
    elif V_kmh == 90:
        ax5.set_xlim(0, 5.0)
    elif V_kmh == 130:
        ax5.set_xlim(0, 5.0)
    ax5.set_xlabel(r'$\delta_F / \delta_R$ [-]')
    ax5.set_ylabel(r"$|a_{y,\mathrm{sofőr}}|$ [m/s$^2$]")
    format_axes(ax5)
    ax5.grid(True)
    ax5.legend()
    plt.tight_layout()
    fig5.savefig(
    os.path.join(mappa, f"Figure_{sorszam}_kin_a.pdf"),
    format="pdf",
    bbox_inches="tight"
    )

# ----------------------------------------------------
# PLUSZ 2. GRAFIKONOK: delta_F / delta_R arány - kanyarodási sugár
# Külön diagram sebességenként
# ----------------------------------------------------

for sorszam, V_kmh in enumerate((10, 50, 90, 130), start=1):
    fig6 = plt.figure(figsize=(6, 4.5))
    ax6 = fig6.add_subplot(111)

    for V, cel_d, eredmenyek in esetek:
        if V != V_kmh:
            continue

        if cel_d not in eredmenyek:
            continue

        ratio, _, R_vals = ratio_grafikon_adatok(
            V,
            cel_d,
            csak_ellenfazis=V in (10, 50),
            csak_azonosfazis=V in (90, 130),
        )

        R_vals = np.where(np.isfinite(R_vals), R_vals, np.nan)

        if not np.isfinite(R_vals).any():
            continue

        ax6.plot(
            ratio,
            R_vals,
            linewidth=2.0,
            label=f'SWA = {cel_d * 15:.0f}°',
        )
        ervenyes_R = np.isfinite(R_vals)

    # Tengelybeállítások sebességenként
    if V_kmh in (10, 50):
        ax6.set_xlim(-2.0, 0)
        ax6.set_ylim(0.0, 20.0)

    elif V_kmh == 90:
        ax6.set_xlim(0, 5.0)
        ax6.set_ylim(400.0, 4000.0)  

    elif V_kmh == 130:
        ax6.set_xlim(0, 5.0)
        ax6.set_ylim(2000.0, 4000.0) 

    ax6.set_xlabel(r'$\delta_F / \delta_R$ [-]')
    ax6.set_ylabel(r'$R$ [m]')
    ax6.grid(True)
    format_axes(ax6)
    ax6.legend()
    plt.tight_layout()
    fig6.savefig(
    os.path.join(mappa, f"Figure_{sorszam}_kin_R.pdf"),
    format="pdf",
    bbox_inches="tight"
)

# ----------------------------------------------------
# CSAK ELSŐKERÉK-KORMÁNYZÁS
# ----------------------------------------------------

esetek_2WS = [
    (10, -30),
    (50, -5),
    (50, -10),
    (90, -1),
    (90, -5),
    (130, -1),
]

print("\nCSAK ELSŐKERÉK-KORMÁNYZÁS")
print("=" * 90)

for V_kmh, SWA in esetek_2WS:

    u = V_kmh / 3.6
    delta_R = 0.0

    # Ekvivalens céljármű-kormányszög
    delta = np.radians(SWA / 15)

    # Első kerék tényleges kormányzási szöge
    delta_F = np.arctan(
        (a + b) / b * np.tan(delta)
    )

    # Kinematikai számítás
    _, omega_z, _, a_sx, a_sy, _, _, R = kinematika(
        u, delta_F, delta_R, a, b
    )

    # 10 km/h esetén csak a fordulási sugár kiírása
    if V_kmh == 10 and SWA == -30:
        print(
            f"V = {V_kmh:3d} km/h | "
            f"SWA = {SWA:6.1f}° | "
            f"R = {float(R):.4f} m | "
            f"delta_F = {np.degrees(delta_F):.4f}°"
        )
        continue

    # Többi esetben a sofőr oldalgyorsulása
    _, ay_driver, _ = gyorsulas_sofor(
        a_sx, a_sy, omega_z, X_driver, Y_driver
    )

    print(
        f"V = {V_kmh:3d} km/h | "
        f"SWA = {SWA:6.1f}° | "
        f"|ay_sofőr| = {abs(float(ay_driver)):.4f} m/s²"
    ) 
    
plt.show()
