import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Geometriai és üzemi paraméterek
# ==========================================
a = 1.4      # Súlypont - első tengely távolsága [m]
b = 1.4      # Súlypont - hátsó tengely távolsága [m]
L = a + b    # Tengelytáv [m]

u = 12.0     # Előremeneti sebesség [m/s]

# Fix kívánt kanyarodási szögsebesség (konstans ív/kanyarsugár) [rad/s]
psi_dot_target = 0.20 

# ==========================================
# 2. Összetartozó kormányszögek kiszámítása
# ==========================================
# Értelmes első kormányszög-tartomány (fokban)
delta_f_deg_vec = np.linspace(2.0, 20.0, 200)
delta_f_rad_vec = np.radians(delta_f_deg_vec)

delta_r_rad_vec = []
e_vec = []
steer_ratio_vec = []

for delta_f in delta_f_rad_vec:
    # A kinematikai egyenlet átrendezve:
    # psi_dot = (u/L) * (tan(delta_f) - tan(delta_r))  ==>
    # tan(delta_r) = tan(delta_f) - (L * psi_dot_target / u)
    tan_delta_r = np.tan(delta_f) - (L * psi_dot_target / u)
    delta_r = np.arctan(tan_delta_r)
    
    delta_r_rad_vec.append(delta_r)
    
    # 1. Kormányszög-arány (delta_r / delta_f)
    steer_ratio_vec.append(delta_r / delta_f)
    
    # 2. Fordulópont távolsága a súlyponttól (e)
    # e > 0: súlypont előtt (+), e < 0: súlypont mögött (-)
    denom = np.tan(delta_f) - np.tan(delta_r)
    e = (a * np.tan(delta_r) + b * np.tan(delta_f)) / denom
    e_vec.append(e)

delta_r_deg_vec = np.degrees(delta_r_rad_vec)

# ==========================================
# 3. Diagramok elkészítése
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# --- 1. DIAGRAM: delta_f és delta_r karaktere / egymáshoz rendelése ---
ax1.plot(delta_f_deg_vec, delta_r_deg_vec, 'b-', linewidth=2.5, label=r'Összetartozó $(\delta_f, \delta_r)$ párok')
ax1.axhline(0, color='black', linestyle=':', alpha=0.6)
ax1.set_xlabel(r'Első kormányszög, $\delta_f$ [°]', fontsize=11)
ax1.set_ylabel(r'Kívánt hátsó kormányszög, $\delta_r$ [°]', fontsize=11)
ax1.set_title(f'Összetartozó kormányszögek fix $\dot{{\psi}} = {psi_dot_target}$ rad/s esetén', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.6)

# Kiemelt zónák megjelölése
ax1.text(3, -2, 'Ellenfázisú kormányzás\n(Kisebb fordulókör)', color='red', fontsize=9, bbox=dict(facecolor='white', alpha=0.7))
ax1.text(12, 5, 'Azonos fázisú kormányzás\n(Nagyobb stabilitás/komfort)', color='green', fontsize=9, bbox=dict(facecolor='white', alpha=0.7))
ax1.legend(loc='upper left')

# --- 2. DIAGRAM: Kormányszög-arány és Fordulópont helye (e) ---
color_ratio = 'tab:red'
ax2.set_xlabel(r'Első kormányszög, $\delta_f$ [°]', fontsize=11)
ax2.set_ylabel(r'Kormányszög-arány ($\delta_r / \delta_f$)', color=color_ratio, fontsize=11)
line1 = ax2.plot(delta_f_deg_vec, steer_ratio_vec, color=color_ratio, linewidth=2, label=r'Arány ($\delta_r / \delta_f$)')
ax2.tick_params(axis='y', labelcolor=color_ratio)
ax2.grid(True, linestyle='--', alpha=0.6)

# Második Y-tengely: Fordulópont távolsága (e)
ax2_twin = ax2.twinx()
color_e = 'tab:green'
ax2_twin.set_ylabel(r'Fordulópont távolsága a súlyponttól, $e$ [m]', color=color_e, fontsize=11)
line2 = ax2_twin.plot(delta_f_deg_vec, e_vec, color=color_e, linewidth=2, linestyle='--', label=r'Fordulópont helye ($e$)')
ax2_twin.tick_params(axis='y', labelcolor=color_e)

# Legenda összevonása
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax2.legend(lines, labels, loc='lower right')
ax2.set_title('Kormányszög-arány és a kanyarodási középpont eltolódása', fontsize=12)

plt.tight_layout()
plt.show()