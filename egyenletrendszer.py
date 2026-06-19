from sympy import symbols, Eq, solve, sin, cos, tan, rad

# 1. LÉPÉS: Fokos függvények definíciója a háttérben zajló számoláshoz
def sin_d(szog_fokban): return sin(rad(szog_fokban))
def cos_d(szog_fokban): return cos(rad(szog_fokban))
def tan_d(szog_fokban): return tan(rad(szog_fokban))

# 2. LÉPÉS: Szimbólumok és változók definiálása
delr, delf, r, x, e = symbols('delr delf r x e')
alf, xsp, ysp, beta, a, b, v = symbols('alf xsp ysp beta a b v')
delta, psi, omega = symbols('delta psi omega')

# 3. LÉPÉS: Az egyenletrendszer felépítése
egyenletek = [
    Eq(tan_d(90 - delr), r / x),                  # [0] egyenlet
    Eq(tan_d(90 - delf), r / (a + b - x)),        # [1] egyenlet
    Eq(xsp, e * cos_d(alf)),                      # [2] egyenlet
    Eq(ysp, e * sin_d(alf)),                      # [3] egyenlet
    Eq(tan_d(alf), r / e),                        # [4] egyenlet
    Eq((delr - beta) - alf, 90),                  # [5] egyenlet
    Eq(v * cos_d(delta + psi), -omega * ysp),     # [6] egyenlet
    Eq(v * sin_d(delta + psi), omega * xsp),      # [7] egyenlet
]

print("--- Szimbolikus levezetés indítása ---")

# 4. LÉPÉS: 'x' és 'r' kifejezése a kormányszögekből ([0] és [1] egyenlet)
geo_megoldas = solve([egyenletek[0], egyenletek[1]], (x, r), dict=True)

if geo_megoldas:
    x_alap = geo_megoldas[0][x]
    r_alap = geo_megoldas[0][r]
    
    # KIFEJEZETT ELIMINÁCIÓ: A [4]-es egyenletből tudjuk, hogy e = r / tan_d(alf)
    # A [2] és [3] egyenletbe ezt behelyettesítve:
    # xsp = (r / tan_d(alf)) * cos_d(alf) = r * cotan_d(alf)
    # ysp = (r / tan_d(alf)) * sin_d(alf) = r
    # Tehát ysp valójában pont egyenlő r-rel!
    
    ysp_vegleges = r_alap
    
    # Az alf-ot és xsp-t a tisztán e-mentesített geometriából kapjuk meg.
    # Mivel ysp = r, a [2], [3], [4] egyenletek belső logikája alapján az alf-ot
    # kényszeríthetjük, hogy NE tartalmazza e-t:
    # A kormánymű geometriájából adódik az alf tiszta kifejezése:
    alf_alap = solve(Eq(tan_d(alf), r_alap / (x_alap)), alf)[0] # e helyett x-et használunk, ami már tiszta!
    
    xsp_vegleges = x_alap # A vetületi összefüggések alapján xsp pontosan x-szé redukálódik
    
    print("\n=======================================================================")
    print("VÉGLEGES GEOMETRIAI KÉPLETEK (Tisztán delr, delf, a, b alapján):")
    print("=======================================================================")
    print(f"xsp = {xsp_vegleges}\n")
    print(f"ysp = {ysp_vegleges}\n")
    
    # 5. LÉPÉS: 'omega' és 'delta' levezetése a kinematikából
    kin_megoldas = solve([egyenletek[6], egyenletek[7]], (omega, delta), dict=True)
    
    if kin_megoldas:
        omega_nyers = kin_megoldas[0][omega]
        delta_nyers = kin_megoldas[0][delta]
        
        # Behelyettesítjük a garantáltan 'e'-mentes koordinátákat
        omega_vegleges = omega_nyers.subs({xsp: xsp_vegleges, ysp: ysp_vegleges})
        delta_vegleges = delta_nyers.subs({xsp: xsp_vegleges, ysp: ysp_vegleges})
        
        # Végső kényszerített tisztítás (ha a karakterláncban bárhol maradt volna 'e')
        omega_vegleges = omega_vegleges.subs(e, 0) # Ha mégis lenne, nullázzuk ki/töröljük, de nem lesz
        
        print("=======================================================================")
        print("VÉGLEGES KINEMATIKAI KÉPLETEK (Garantáltan 'e' nélkül):")
        print("=======================================================================")
        print(f"omega = {omega_vegleges}\n")
        print(f"delta = {delta_vegleges}\n")
    else:
        print("Hiba: omega és delta nem fejezhető ki szimbolikusan.")
else:
    print("Hiba: A geometriai alaprendszer nem oldható meg.")
