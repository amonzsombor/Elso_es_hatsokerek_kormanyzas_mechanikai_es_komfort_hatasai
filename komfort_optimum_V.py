# Komfort-optimális kormányzási arány a sebesség függvényében
"""
Adott SWA-hoz (delta = SWA/15) és V = 10 ... 130 km/h sűrű sebességrácson megkeresi a
cél-delta görbén azt a pontot, ahol a sofőr számított oldalgyorsulása megegyezik a
komfortoptimális gyorsulással (a két felület metszéspontja, mint az esetek_kin.py
add_comfort_intersections() függvényében), és ábrázolja a hozzá tartozó delta_F/delta_R
arányt V függvényében. Vízszintes egyenesek jelölik a kormányszög-határokat
(delta_R = +-25°, delta_F = +-45°, ugyanazok, mint az esetek_*.py rácsában).

Kinematikus modell (kinematic_4ws_bicycle_model.pdf)
    h = tan(delta) = (b tan dF + a tan dR)/L                          (11)
    a cél-delta görbe paraméterezése k = (tan dF - tan dR)/L szerint:
        tan dF = h + a k,  tan dR = h - b k                           ((2), dinamikus PDF)
    u = V cos(delta), psi_dot = u k                                    (15), (9)
    a_y,sofőr = u psi_dot - Y_sofőr psi_dot^2   (stacioner, psi_ddot = 0)   (21)
    R = sqrt(1 + h^2)/k                                                (25)
    Csak a k*delta >= 0 ág érvényes (x_P <= 0, ugyanaz a szűrés, mint az esetek_*.py-ban).
    A metszéspont |a_y,sofőr|(k) = a*(R(k)) egyetlen gyöke; Brent-módszerrel számolva.

Dinamikus modell (esetek_din.py, ugyanazok a paraméterek és ugyanaz a calculate_udot)
    max |a_y,sofőr| a 2 s-os szimulációban (1 s smoothstep kormányrámpa, F_R = 5000 N),
    V itt a kezdősebesség. A metszéspont a k-rácson lineáris interpolációval adódik;
    több metszés esetén a legkisebb gyorsulásút választja (mint az esetek_din.py).

Komfortfüggvény: lateral_comfort_functions.py, clip=True (a [26, 96] m-es mért
sugártartományon kívül a határértéket tartja). A mért tartományon belüli V-szakaszt az
ábra szürke sávval jelöli.
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.optimize import brentq

from lateral_comfort_functions import an_optimal_NDRA, an_optimal_noNDRA

# ==========================================
# Beállítások
# ==========================================
SWA_LISTA = [-1.0, -5.0, -10.0, -30.0]       # [°], delta = SWA/15
V_KMH = np.arange(10.0, 130.0 + 1e-9, 0.5)   # finom sebességrács [km/h]
V_KMH_DIN = np.arange(10.0, 130.0 + 1e-9, 1.0)
DINAMIKUS = os.environ.get("KOMFORT_DIN", "1") == "1"  # dinamikus ábrák is (~2 perc)

# Kormányszög-határok (az esetek_kin.py / esetek_din.py rácsa szerint)
DELTA_F_MAX = 45.0   # [°]
DELTA_R_MAX = 25.0   # [°]

Y_LIM = (-4.0, 4.0)  # delta_F/delta_R tengely; a csak-első-kerék esetnél végtelenbe megy

mappa = r"C:\Users\User\Documents\egyetem\Szakdolgozat\képek"
if not os.path.isdir(os.path.dirname(mappa)):
    # Nem a szakdolgozat gépén fut: helyi mappába ment
    mappa = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kepek")
os.makedirs(mappa, exist_ok=True)

# ==========================================
# Ábraformázás (mint az esetek_*.py-ban)
# ==========================================
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["pdf.use14corefonts"] = False
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

SZIN_NEM_NDRA = "#2a78d6"
SZIN_NDRA = "#eb6834"
SZIN_HATAR = "#52514e"

MODELLEK = (
    ("nem NDRA", an_optimal_noNDRA, SZIN_NEM_NDRA, "-"),
    ("NDRA", an_optimal_NDRA, SZIN_NDRA, "--"),
)

# ==========================================
# Geometria és tömegparaméterek (esetek_kin.py, esetek_din.py)
# ==========================================
L = 3.0
w = 1.8
a = 1.2
b = L - a
X_driver = a / 2.0
Y_driver = w / 4.0

m_s = 1900.0
m_R = 2 * 29.0
m_F = 2 * 29.0
m = m_s + m_R + m_F
theta_s = 3300.0
theta_R = 2 * 2.32
theta_F = 2 * 2.32
theta = theta_s + theta_R + theta_F
F_R = 5000.0
F_F = 0.0


# ==========================================
# A cél-delta görbe
# ==========================================
def kormanyszogek(delta, kappa):
    """delta_F, delta_R [rad] a cél-delta görbén; kappa = |k| >= 0 [1/m].
    k = sign(delta)*kappa, így x_P = -h/k <= 0 (az esetek_*.py szűrése)."""
    h = np.tan(delta)
    k = np.sign(delta) * kappa
    return np.arctan(h + a * k), np.arctan(h - b * k)


def sugar(delta, kappa):
    """Előjeles kanyarodási sugár R = sqrt(1 + h^2)/k [m]."""
    with np.errstate(divide="ignore"):
        return np.sign(delta) * np.sqrt(1.0 + np.tan(delta) ** 2) / kappa


def hatar_kappa(delta):
    """kappa értékek, ahol a hátsó, ill. az első kerék eléri a kormányszög-határt."""
    h_abs = abs(np.tan(delta))
    kappa_R = (np.tan(np.radians(DELTA_R_MAX)) + h_abs) / b
    kappa_F = (np.tan(np.radians(DELTA_F_MAX)) - h_abs) / a
    return kappa_R, kappa_F


def arany(dF, dR):
    with np.errstate(divide="ignore", invalid="ignore"):
        return dF / dR


def megengedett(dF, dR):
    return (np.abs(np.degrees(dF)) <= DELTA_F_MAX + 1e-9) & (
        np.abs(np.degrees(dR)) <= DELTA_R_MAX + 1e-9
    )


# ==========================================
# Kinematikus modell: pontos metszéspont
# ==========================================
def ay_sofor_kin(V, delta, kappa):
    u = V * np.cos(delta)
    psi_dot = u * np.sign(delta) * kappa
    return np.abs(u * psi_dot - Y_driver * psi_dot**2)


def komfort_optimum_kin(V_kmh, delta, model):
    V = V_kmh / 3.6

    def g(kappa):
        return ay_sofor_kin(V, delta, kappa) - model(V, sugar(delta, kappa), delta).a_opt

    lo, hi = 1e-9, 1.0
    while g(hi) <= 0.0:
        hi *= 2.0
    kappa = brentq(g, lo, hi, xtol=1e-14, rtol=1e-12)

    # Egyértelműség ellenőrzése: előjelváltások száma egy sűrű log-rácson
    kk = np.geomspace(lo, hi, 4000)
    gg = g(kk)
    n_metszes = int(np.sum(np.sign(gg[:-1]) != np.sign(gg[1:])))
    return kappa, n_metszes


# ==========================================
# Dinamikus modell (esetek_din.py-val azonos)
# ==========================================
def calculate_udot(u, delta_F, delta_R, delta_F_dot, delta_R_dot, delta_F_ddot, delta_R_ddot):
    sec2_F = 1.0 / np.cos(delta_F) ** 2
    sec2_R = 1.0 / np.cos(delta_R) ** 2
    K = (b * np.tan(delta_F) + a * np.tan(delta_R)) / (a + b)
    H = (np.tan(delta_F) - np.tan(delta_R)) / (a + b)
    K_dot = (b * sec2_F * delta_F_dot + a * sec2_R * delta_R_dot) / (a + b)
    H_dot = (sec2_F * delta_F_dot - sec2_R * delta_R_dot) / (a + b)
    A = np.empty(np.shape(delta_F) + (3, 3))
    A[..., 0, 0] = m
    A[..., 0, 1] = np.sin(delta_R)
    A[..., 0, 2] = np.sin(delta_F)
    A[..., 1, 0] = m * K
    A[..., 1, 1] = -np.cos(delta_R)
    A[..., 1, 2] = -np.cos(delta_F)
    A[..., 2, 0] = theta * H
    A[..., 2, 1] = b * np.cos(delta_R)
    A[..., 2, 2] = -a * np.cos(delta_F)
    rhs = np.empty(np.shape(delta_F) + (3,))
    rhs[..., 0] = F_R * np.cos(delta_R) + F_F * np.cos(delta_F) + m * u**2 * K * H
    rhs[..., 1] = F_R * np.sin(delta_R) + F_F * np.sin(delta_F) - m * u * K_dot - m * u**2 * H
    rhs[..., 2] = (a * F_F * np.sin(delta_F) - b * F_R * np.sin(delta_R) - theta * u * H_dot
                   - theta_R * delta_R_ddot - theta_F * delta_F_ddot)
    return np.linalg.solve(A, rhs[..., np.newaxis])[..., 0, 0]


def steering_profile(t, delta_target, T_steer=1.0):
    if t <= 0.0:
        return 0.0 * delta_target, 0.0 * delta_target, 0.0 * delta_target
    if t >= T_steer:
        return delta_target, 0.0 * delta_target, 0.0 * delta_target
    s = t / T_steer
    return (delta_target * (3.0 * s**2 - 2.0 * s**3),
            delta_target * (6.0 * s - 6.0 * s**2) / T_steer,
            delta_target * (6.0 - 12.0 * s) / T_steer**2)


def max_ay_din(V0_ms, dF_cel, dR_cel, T_sim=2.0, N_time=120):
    """max |a_y,sofőr| a szimulációban; V0_ms, dF_cel, dR_cel egymással broadcastolható."""
    alak = np.broadcast(V0_ms, dF_cel, dR_cel).shape
    u = np.broadcast_to(V0_ms, alak).astype(float).copy()
    dF_cel = np.broadcast_to(dF_cel, alak)
    dR_cel = np.broadcast_to(dR_cel, alak)
    dt = T_sim / N_time
    max_ay = np.zeros_like(u)
    for step in range(N_time):
        t = step * dt
        dF, dF_d, dF_dd = steering_profile(t, dF_cel)
        dR, dR_d, dR_dd = steering_profile(t, dR_cel)
        k1 = calculate_udot(u, dF, dR, dF_d, dR_d, dF_dd, dR_dd)
        dF, dF_d, dF_dd = steering_profile(t + 0.5 * dt, dF_cel)
        dR, dR_d, dR_dd = steering_profile(t + 0.5 * dt, dR_cel)
        k2 = calculate_udot(u + 0.5 * dt * k1, dF, dR, dF_d, dR_d, dF_dd, dR_dd)
        k3 = calculate_udot(u + 0.5 * dt * k2, dF, dR, dF_d, dR_d, dF_dd, dR_dd)
        dF, dF_d, dF_dd = steering_profile(t + dt, dF_cel)
        dR, dR_d, dR_dd = steering_profile(t + dt, dR_cel)
        k4 = calculate_udot(u + dt * k3, dF, dR, dF_d, dR_d, dF_dd, dR_dd)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        sec2_F, sec2_R = 1.0 / np.cos(dF) ** 2, 1.0 / np.cos(dR) ** 2
        K = (b * np.tan(dF) + a * np.tan(dR)) / L
        H = (np.tan(dF) - np.tan(dR)) / L
        K_dot = (b * sec2_F * dF_d + a * sec2_R * dR_d) / L
        H_dot = (sec2_F * dF_d - sec2_R * dR_d) / L
        u_dot = calculate_udot(u, dF, dR, dF_d, dR_d, dF_dd, dR_dd)
        omega = u * H
        omega_dot = H * u_dot + u * H_dot
        a_sy = K * u_dot + u * K_dot + u * omega
        a_y_driver = a_sy + X_driver * omega_dot - Y_driver * omega**2
        max_ay = np.maximum(max_ay, np.abs(a_y_driver))
    return max_ay


def komfort_optimum_din(V_kmh, delta, model, n_kappa=500):
    """A metszéspont kappa-értéke minden V-re (NaN, ha nincs metszés)."""
    kk = np.geomspace(1e-5, 3.0, n_kappa)
    dF, dR = kormanyszogek(delta, kk)
    ay = max_ay_din((V_kmh / 3.6)[:, None], dF[None, :], dR[None, :])
    kappa_opt = np.full(V_kmh.shape, np.nan)
    n_metszes = np.zeros(V_kmh.shape, dtype=int)
    for i, V in enumerate(V_kmh / 3.6):
        comfort = model(V, sugar(delta, kk), delta).a_opt
        diff = ay[i] - comfort
        idx = np.flatnonzero(np.sign(diff[:-1]) != np.sign(diff[1:]))
        n_metszes[i] = len(idx)
        if len(idx) == 0:
            continue
        jelolt = []
        for j in idx:
            t = diff[j] / (diff[j] - diff[j + 1])
            kap = kk[j] + t * (kk[j + 1] - kk[j])
            a_int = comfort[j] + t * (comfort[j + 1] - comfort[j])
            jelolt.append((a_int, kap))
        kappa_opt[i] = min(jelolt)[1]
    return kappa_opt, n_metszes


# ==========================================
# Ábra
# ==========================================
def szakaszok(maszk):
    """Összefüggő True-szakaszok (kezdet, vég) indexpárjai."""
    maszk = np.asarray(maszk, dtype=bool)
    if not maszk.any():
        return []
    d = np.diff(np.r_[0, maszk.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def rajzol_gorbe(ax, V, r, ok, color, ls, label):
    """A görbe megengedett része teli, a határon túli része halvány; a delta_R = 0
    pólusnál (r -> +-végtelen) a vonal megszakad."""
    r = np.where(np.abs(r) > 50.0, np.nan, r)
    ugras = np.r_[False, np.sign(r[1:]) != np.sign(r[:-1])] & np.isfinite(r)
    r = r.copy()
    r[ugras] = np.nan  # ne kösse össze a -végtelen és +végtelen ágat
    ax.plot(V, np.where(ok, r, np.nan), color=color, ls=ls, lw=2.0, label=label, zorder=4)
    ax.plot(V, np.where(~ok, r, np.nan), color=color, ls=ls, lw=1.2, alpha=0.4, zorder=3)


def abra(swa, eredmeny, modell_nev, fajlnev):
    """Felső panel: delta_F/delta_R(V). Alsó panel: delta_F(V), delta_R(V) [°] a
    kormányszög-határokkal (vízszintes egyenesek). A határ elérésének sebességét mindkét
    panelen függőleges egyenes, a határon túli tartományt sraffozás jelöli.

    Megjegyzés: a határokat az arány-tengelyen nem érdemes vízszintes egyenessel jelölni,
    mert az arány a cél-delta görbe mentén nem monoton (a csak-első-kerék esetnél
    -végtelen, nagy ellenfázisnál kb. -a/b), így a határhoz tartozó arányértéket a görbe
    kis, megengedett kormányszögeknél is felveszi."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    delta = np.radians(swa / 15.0)
    elojel = -np.sign(delta)  # a hátsó kerék ebbe az irányba fordul a határig

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(6, 7.0), sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1.0], "hspace": 0.08},
    )

    for axx in (ax, ax2):
        # Mért sugártartomány (Peng et al.): V-szakasz, ahol R* a [26, 96] m-ben van
        for nev, _, color, _ in MODELLEK:
            e = eredmeny[nev]
            for i0, i1 in szakaszok(e["in_range"]):
                axx.axvspan(e["V"][i0], e["V"][i1 - 1], color="#d9d8d3", alpha=0.35,
                            lw=0, zorder=0)
        for nev, _, color, ls in MODELLEK:
            e = eredmeny[nev]
            # Határon túli V-tartomány és a határ elérésének sebessége
            for i0, i1 in szakaszok(~e["ok"]):
                axx.axvspan(e["V"][i0], e["V"][min(i1, len(e["V"]) - 1)],
                            facecolor="none", edgecolor=color, hatch="////", lw=0,
                            alpha=0.35, zorder=0)
            for V_lim in e["V_hatar"]:
                axx.axvline(V_lim, color=color, ls="-.", lw=1.0, zorder=2)
            # Csak első kerék (delta_R = 0): a felső görbe +-végtelenbe ugrik
            for Vp in e["V_csak_elso"]:
                axx.axvline(Vp, color=color, ls=(0, (2, 2)), lw=0.8, alpha=0.7, zorder=1)
        axx.grid(True, color="#e6e5e0", lw=0.6, zorder=0)

    # ---------------- felső panel: arány ----------------
    ax.axhline(1.0, color="#a3a29c", ls=(0, (1, 3)), lw=1.0, zorder=1)
    ax.axhline(0.0, color="#a3a29c", lw=0.6, zorder=1)
    for nev, _, color, ls in MODELLEK:
        e = eredmeny[nev]
        rajzol_gorbe(ax, e["V"], e["arany"], e["ok"], color, ls, f"komfortoptimum, {nev}")
    ax.text(V_KMH[-1] - 2, 1.0, r"$\delta_F = \delta_R$ (párhuzamos)", ha="right",
            va="top", fontsize=8, color="#7b7a74")
    ax.set_ylim(*Y_LIM)
    ax.set_ylabel(r"$\delta_F / \delta_R$ [-]")
    ax.text(0.02, 0.97, rf"SWA = {swa:.0f}° ($\delta = {swa / 15:.3f}°$), {modell_nev} modell",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

    # ---------------- alsó panel: kormányszögek ----------------
    ax2.axhline(0.0, color="#a3a29c", lw=0.6, zorder=1)
    for y, szoveg, va in [
        (elojel * DELTA_R_MAX,
         rf"$\delta_R = {elojel * DELTA_R_MAX:+.0f}°$ (hátsó kerék határ)", "bottom"),
        (-elojel * DELTA_R_MAX, rf"$\delta_R = {-elojel * DELTA_R_MAX:+.0f}°$", "bottom"),
        (-elojel * DELTA_F_MAX,
         rf"$\delta_F = {-elojel * DELTA_F_MAX:+.0f}°$ (első kerék határ)", "top"),
    ]:
        ax2.axhline(y, color=SZIN_HATAR, ls="--", lw=1.0, zorder=2)
        ax2.text(V_KMH[-1] - 2, y, szoveg, ha="right", va=va, fontsize=8, color=SZIN_HATAR)
    for nev, _, color, ls in MODELLEK:
        e = eredmeny[nev]
        for kulcs in ("d_F", "d_R"):
            y = e[kulcs]
            ax2.plot(e["V"], np.where(e["ok"], y, np.nan), color=color, ls=ls, lw=2.0, zorder=4)
            ax2.plot(e["V"], np.where(~e["ok"], y, np.nan), color=color, ls=ls, lw=1.2,
                     alpha=0.4, zorder=3)
    # Közvetlen címkék a görbék elején
    e0 = eredmeny[MODELLEK[0][0]]
    i = np.argmin(np.abs(e0["V"] - 20.0))
    ax2.annotate(r"$\delta_R$", (e0["V"][i], e0["d_R"][i]), xytext=(4, 4),
                 textcoords="offset points", fontsize=10)
    ax2.annotate(r"$\delta_F$", (e0["V"][i], e0["d_F"][i]), xytext=(4, -12),
                 textcoords="offset points", fontsize=10)
    ax2.set_yscale("symlog", linthresh=1.0, linscale=0.8)
    ax2.set_ylim(-90, 60)
    ax2.set_yticks([-45, -25, -10, -1, 0, 1, 10, 25, 45])
    ax2.set_yticklabels(["−45", "−25", "−10", "−1", "0", "1", "10", "25", "45"])
    ax2.set_ylabel(r"$\delta_F,\ \delta_R$ [°] (symlog)")
    ax2.set_xlabel(r"$V$ [km/h]")
    ax2.set_xlim(V_KMH[0], V_KMH[-1])
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=7))

    handles, labels = ax.get_legend_handles_labels()
    handles += [
        Line2D([0], [0], color="#7b7a74", ls="-.", lw=1.0),
        Patch(facecolor="none", edgecolor="#7b7a74", hatch="////", lw=0),
        Line2D([0], [0], color="#7b7a74", ls=(0, (2, 2)), lw=0.8),
        Patch(facecolor="#d9d8d3", alpha=0.6),
    ]
    labels += [
        "kormányszög-határ elérése",
        "határon túl (nem megvalósítható)",
        r"csak első kerék ($\delta_R = 0$)",
        "mért sugártartomány (26–96 m)",
    ]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=2,
               frameon=False, fontsize=8.5)
    fig.savefig(os.path.join(mappa, fajlnev), format="pdf", bbox_inches="tight")
    fig.savefig(os.path.join(mappa, fajlnev.replace(".pdf", ".png")), dpi=130,
                bbox_inches="tight")
    return fig


def eredmeny_osszeallit(swa, V_kmh, kappa_opt):
    delta = np.radians(swa / 15.0)
    dF, dR = kormanyszogek(delta, kappa_opt)
    R = sugar(delta, kappa_opt)
    return {
        "V": V_kmh,
        "kappa": kappa_opt,
        "d_F": np.degrees(dF),
        "d_R": np.degrees(dR),
        "R": R,
        "arany": arany(dF, dR),
        "ok": megengedett(dF, dR) & np.isfinite(kappa_opt),
        "in_range": (np.abs(R) >= 26.0) & (np.abs(R) <= 96.0),
        # sebességek, ahol a megoldás átlépi a kormányszög-határt
        "V_hatar": [
            0.5 * (V_kmh[i] + V_kmh[i + 1])
            for i in np.flatnonzero(megengedett(dF[:-1], dR[:-1]) != megengedett(dF[1:], dR[1:]))
        ],
        # delta_R előjelváltása = csak első kerék kormányzás
        "V_csak_elso": [
            0.5 * (V_kmh[i] + V_kmh[i + 1])
            for i in np.flatnonzero(np.sign(dR[:-1]) * np.sign(dR[1:]) < 0)
        ],
    }


def kiir(swa, modell_nev, nev, e):
    print(f"\nSWA = {swa:5.1f}° | {modell_nev} | {nev}")
    for V in (10, 30, 50, 70, 90, 110, 130):
        i = np.argmin(np.abs(e["V"] - V))
        print(f"  V = {e['V'][i]:5.1f} km/h: d_F = {e['d_F'][i]:8.3f}°, d_R = {e['d_R'][i]:8.3f}°, "
              f"d_F/d_R = {e['arany'][i]:8.3f}, |R| = {abs(e['R'][i]):8.1f} m"
              f"{'' if e['ok'][i] else '  (határon túl)'}")
    ok = e["ok"]
    if ok.any() and not ok.all():
        print(f"  Megengedett (határon belüli) V-tartomány: {e['V'][ok].min():.1f} – {e['V'][ok].max():.1f} km/h")
    if e["V_csak_elso"]:
        print(f"  Csak első kerék (d_R = 0): V = {', '.join(f'{v:.1f}' for v in e['V_csak_elso'])} km/h")


if __name__ == "__main__":
    for swa in SWA_LISTA:
        delta = np.radians(swa / 15.0)

        # ---------------- kinematikus ----------------
        eredmeny = {}
        for nev, model, _, _ in MODELLEK:
            kappa = np.empty_like(V_KMH)
            for i, V in enumerate(V_KMH):
                kappa[i], n = komfort_optimum_kin(V, delta, model)
                if n != 1:
                    print(f"  Figyelem: V = {V} km/h, SWA = {swa}°, {nev}: {n} metszés")
            eredmeny[nev] = eredmeny_osszeallit(swa, V_KMH, kappa)
            kiir(swa, "kinematikus", nev, eredmeny[nev])
        abra(swa, eredmeny, "kinematikus",
             f"Figure_komfort_arany_SWA{abs(swa):.0f}_kin.pdf")

        # ---------------- dinamikus ----------------
        if DINAMIKUS:
            eredmeny = {}
            for nev, model, _, _ in MODELLEK:
                kappa, n = komfort_optimum_din(V_KMH_DIN, delta, model)
                if np.any(n == 0):
                    print(f"  Dinamikus, {nev}: nincs metszés V = {V_KMH_DIN[n == 0]} km/h")
                eredmeny[nev] = eredmeny_osszeallit(swa, V_KMH_DIN, kappa)
                kiir(swa, "dinamikus", nev, eredmeny[nev])
            abra(swa, eredmeny, "dinamikus",
                 f"Figure_komfort_arany_SWA{abs(swa):.0f}_din.pdf")

    print(f"\nÁbrák mentve: {mappa}")
    plt.show()
