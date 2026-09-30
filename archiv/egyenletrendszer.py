import sympy as sp

# 1. Szimbólumok definíciója
(
    m,
    a,
    b,
    theta,
    thetaR,
    thetaF,
    u,
    FR,
    deltaR,
    deltaF,
    K,
    H,
    Kdot,
    Hdot,
    deltaRddot,
    deltaFddot,
) = sp.symbols(
    "m a b theta thetaR thetaF u FR deltaR deltaF K H Kdot Hdot deltaRddot deltaFddot"
)

# 2. Az 'A' mátrix megadása
A = sp.Matrix(
    [
        [m, sp.sin(deltaR), sp.sin(deltaF)],
        [m * K, -sp.cos(deltaR), -sp.cos(deltaF)],
        [theta * H, b * sp.cos(deltaR), -a * sp.cos(deltaF)],
    ]
)

# 3. A jobb oldal (rhs) vektorként
rhs = sp.Matrix(
    [
        FR * sp.cos(deltaR) + m * u**2 * K * H,
        FR * sp.sin(deltaR) - m * u * Kdot - m * u**2 * H,
        -b * FR * sp.sin(deltaR)
        - theta * u * Hdot
        - thetaR * deltaRddot
        - thetaF * deltaFddot,
    ]
)

# 4. Lineáris egyenletrendszer megoldása (LinearSolve)
solution = A.LUsolve(rhs)

# 5. Az első elem (duDt) egyszerűsítése (FullSimplify)
duDt = sp.simplify(solution[0])

# Eredmény kiíratása
print("duDt =")
sp.pprint(duDt)

# 6. LaTeX formátum generálása (TeXForm megfelelője)
print("\n--- LaTeX formátum ---")
print(sp.latex(duDt))

# 7. Kiemelés deltaFddot és deltaRddot szerint (Collect)
duDt_collected = sp.collect(duDt, [deltaFddot, deltaRddot])

print("\n--- Kiemelt alak ---")
sp.pprint(duDt_collected)