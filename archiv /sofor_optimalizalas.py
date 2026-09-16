import numpy as np
import scipy.optimize as opt

# ==================================================
# Parameterek (SI mertekegysegekben: meter, masodperc)
# ==================================================
L = 3.0  # test hossza [m]
w = 1.8  # test szelessege [m]
a = 1.2  # sulypont es elso tengely tavolsaga [m]
b = L - a  # sulypont es hatso tengely tavolsaga [m]

# A vezeto pozicioja a jobb felso sarok  közepén (S sulyponthoz kepest)
X_driver = a/2.0
Y_driver = w / 4.0

# ==================================================
# Szimulacios tartomanyok megadasa
# ==================================================
u_values = np.linspace(-25.0, 25.0, 11)       
v_values = np.linspace(-25.0, 25.0, 11)       
delta_f_deg_values = np.linspace(-20.0, 20.0, 11) 


results = []

# ==================================================
# Keresesi ciklus a parameterterben
# ==================================================
for u in u_values:
    for v in v_values:
        for df_deg in delta_f_deg_values:
            df = np.radians(df_deg)
            
            # Keresunk egy olyan delta_r-t, ahol a sofor pontjaban minimalis a gyorsulas
            def driver_acceleration(dr):
                diff = df - dr
                
                if np.abs(np.sin(diff)) < 1e-6:
                    return 999.0  # Keruljuk az egyenes haladast / nullaval osztast
                
                den = a * np.cos(df) * np.sin(dr) + b * np.cos(dr) * np.sin(df)
                if np.abs(den) < 1e-6:
                    return 999.0
                
                # Szogsebesseg (psi_dot) stationer kanyarodasnal
                psi_dot = u * np.sin(diff) / den
                
                # Stationer allapotban a szoggyorsulas (psi_ddot) es u_dot, v_dot = 0
                ax_s = -v * psi_dot
                ay_s = u * psi_dot
                
                # Gyorsulas a jobb felso sarokban (X_driver, Y_driver)
                ax_p = ax_s - (psi_dot**2) * X_driver
                ay_p = ay_s - (psi_dot**2) * Y_driver
                
                return np.sqrt(ax_p**2 + ay_p**2)

            # Optimalis hatso kormanszog (delta_r) keresese
            res = opt.minimize_scalar(
                 driver_acceleration, 
                 bounds=(np.radians(-20.0), np.radians(20.0)), 
                 method='bounded',
                 options={'xatol': 1e-3} # Kevesebb lépésben megáll
            )
            
            dr_opt_deg = np.degrees(res.x)
            a_driver_min = res.fun
            
            # Eredmeny eltarolasa
            results.append({
                'u': u,
                'v': v,
                'delta_f_deg': df_deg,
                'delta_r_deg': dr_opt_deg,
                'a_driver': a_driver_min
            })

# ==================================================
# Eredmenyek rendezese es kiiratasa
# ==================================================
results_sorted = sorted(results, key=lambda x: x['a_driver'])

print("=" * 75)
print("TOP 30 LEGKISEBB GYORSULAST EREDMENYEZO KOMBINACIO A SOFORNEL")
print("=" * 75)
print("u [m/s]    | v [m/s]    | delta_f [deg] | delta_r [deg] | a_sofor [m/s2]")
print("-" * 75)

for item in results_sorted[:30]:
    print("{:<10.1f} | {:<10.1f} | {:<13.1f} | {:<13.2f} | {:<15.4f}".format(
        item['u'], item['v'], item['delta_f_deg'], item['delta_r_deg'], item['a_driver']
    ))

print("=" * 75)


# ==================================================
# Csak az EGYMÁSTÓL ELTÉRŐ delta_r értékek kiíratása
# ==================================================
seen_dr = set()
unique_dr_results = []

for item in results_sorted:
    # 2 tizedesjegyre kerekítve nézzük az egyediséget
    dr_rounded = round(item['delta_r_deg'], 2)
    
    if dr_rounded not in seen_dr:
        seen_dr.add(dr_rounded)
        unique_dr_results.append(item)

print("\n" + "=" * 75)
print("EGYMÁSTÓL ELTÉRŐ HÁTSÓ KORMÁNYSZÖGEK (delta_r)")
print("=" * 75)
print("u [m/s]    | v [m/s]    | delta_f [deg] | delta_r [deg] | a_sofor [m/s2]")
print("-" * 75)

for item in unique_dr_results[:30]:
    print("{:<10.1f} | {:<10.1f} | {:<13.1f} | {:<13.2f} | {:<15.4f}".format(
        item['u'], item['v'], item['delta_f_deg'], item['delta_r_deg'], item['a_driver']
    ))

print("=" * 75)
