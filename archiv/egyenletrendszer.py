from sympy import symbols, Eq, solve, sin, cos, tan, rad

# 1. LÉPÉS: Fokos függvények definíciója a háttérben zajló számoláshoz
def sin_d(szog_fokban): return sin(rad(szog_fokban))
def cos_d(szog_fokban): return cos(rad(szog_fokban))
def tan_d(szog_fokban): return tan(rad(szog_fokban))

# 2. LÉPÉS: Szimbólumok és változók definiálása
delr, delf, r, x, e = symbols('delr delf r x e')
alf, beta, a, b, vs = symbols('alf beta a b vs')
delta, psi, omega, v, u, xsp, ysp = symbols('delta psi omega v u xsp ysp')

# 3. LÉPÉS: Az egyenletrendszer felépítése
egyenletek = [
    Eq(tan_d(90 - delr), r / x),                  # [0] egyenlet
    Eq(tan_d(90 - delf), r / (a + b - x)),        # [1] egyenlet
    Eq(vs * cos_d(delta + psi), -omega * ysp),     # [6] egyenlet
    Eq(vs * sin_d(delta + psi), omega * xsp),      # [7] egyenlet
]

print("--- Szimbolikus levezetés indítása ---")

# 4. LÉPÉS: Az alapgeometria (x és r) megoldása a kormányszögekből
geo_megoldas = solve([egyenletek[0], egyenletek[1]], (x, r), dict=True)

if geo_megoldas:
    # A tiszta trigonometrikus levezetés alapján:
    # xsp definíció szerint megegyezik x-szel, ysp pedig r-rel.
    # Ezzel az alf és az e teljesen ki lett iktatva a rendszerből!
    xsp_vegleges = geo_megoldas[0][x]
    ysp_vegleges = geo_megoldas[0][r]
    
    print("\n=======================================================================")
    print("VÉGLEGES GEOMETRIAI KÉPLETEK (Tisztán alf és e nélkül):")
    print("=======================================================================")
    print(f"xsp = {xsp_vegleges}\n")
    print(f"ysp = {ysp_vegleges}\n")
    
    # 5. LÉPÉS: 'omega' és 'delta' levezetése a kinematikából
    kin_megoldas = solve([egyenletek[2], egyenletek[3]], (omega, delta), dict=True)
    
    if kin_megoldas:
        omega_nyers = kin_megoldas[0][omega]
        delta_nyers = kin_megoldas[0][delta]
        
        # Behelyettesítjük az alf-mentesített koordinátákat
        omega_vegleges = omega_nyers.subs({xsp: xsp_vegleges, ysp: ysp_vegleges})
        delta_vegleges = delta_nyers.subs({xsp: xsp_vegleges, ysp: ysp_vegleges})
        
        print("=======================================================================")
        print("VÉGLEGES KINEMATIKAI KÉPLETEK (Garantáltan alf és e nélkül):")
        print("=======================================================================")
        print(f"omega = {omega_vegleges}\n")
        print(f"delta = {delta_vegleges}\n")
    else:
        print("Hiba: omega és delta nem fejezhető ki szimbolikusan.")
else:
    print("Hiba: A geometriai alaprendszer nem oldható meg.")
