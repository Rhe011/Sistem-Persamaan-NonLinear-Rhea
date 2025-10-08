import numpy as np

# ====================================
# IDENTITAS MAHASISWA
# ====================================
NIM = 21120123130088
NIMx = NIM % 100 % 4  # dua digit terakhir mod 4
print(f"NIMx = {NIMx}")

# ====================================
# PERSAMAAN DASAR
# ====================================
def f1(x, y): return x**2 + x*y - 10
def f2(x, y): return y + 3*x*y**2 - 57

# ====================================
# FUNGSI ITERASI DARI MODUL M06
# ====================================
def g1A(x, y): return (10 - x**2) / y
def g2A(x, y): return 57 - 3*x*y**2
def g1B(x, y): return np.sqrt(10 - x*y)
def g2B(x, y): return np.sqrt((57 - y) / (3*x))

# Pilih fungsi iterasi otomatis berdasarkan NIMx
if NIMx == 0:
    g1, g2 = g1A, g2A
elif NIMx == 1:
    g1, g2 = g1A, g2B
elif NIMx == 2:
    g1, g2 = g2A, g1B
else:
    g1, g2 = g1B, g2B

print(f"Menggunakan kombinasi fungsi iterasi sesuai NIMx={NIMx}")

# ====================================
# PARAMETER AWAL
# ====================================
x0, y0 = 1.5, 3.5
eps = 1e-6
max_iter = 100

# ====================================
# METODE 1: ITERASI TITIK TETAP (JACOBI)
# ====================================
def jacobi(x0, y0):
    print("\n[Iterasi Titik Tetap - Jacobi]")
    for i in range(max_iter):
        try:
            x1 = g1(x0, y0)
            y1 = g2(x0, y0)
        except OverflowError:
            print(f"Iter {i+1}: Nilai terlalu besar (Overflow) — Divergen.")
            break
        except ValueError:
            print(f"Iter {i+1}: Nilai tidak valid (akar negatif atau pembagian nol) — Divergen.")
            break

        # Cek batas wajar untuk mencegah crash
        if abs(x1) > 1e10 or abs(y1) > 1e10:
            print(f"Iter {i+1}: Nilai melebihi batas (Divergen)")
            break

        print(f"Iter {i+1}: x={x1:.6f}, y={y1:.6f}")

        if abs(x1 - x0) < eps and abs(y1 - y0) < eps:
            print(f"Konvergen pada iterasi ke-{i+1}")
            return x1, y1
        x0, y0 = x1, y1
    print("Iterasi berhenti — Tidak konvergen.")
    return x0, y0

# ====================================
# METODE 2: ITERASI TITIK TETAP (SEIDEL)
# ====================================
def seidel(x0, y0):
    print("\n[Iterasi Titik Tetap - Seidel]")
    for i in range(max_iter):
        try:
            x1 = g1(x0, y0)
            y1 = g2(x1, y0)  # gunakan x baru
        except OverflowError:
            print(f"Iter {i+1}: Nilai terlalu besar (Overflow) — Divergen.")
            break
        except ValueError:
            print(f"Iter {i+1}: Nilai tidak valid (akar negatif/pembagian nol) — Divergen.")
            break

        if abs(x1) > 1e10 or abs(y1) > 1e10:
            print(f"Iter {i+1}: Nilai melebihi batas (Divergen)")
            break

        print(f"Iter {i+1}: x={x1:.6f}, y={y1:.6f}")

        if abs(x1 - x0) < eps and abs(y1 - y0) < eps:
            print(f"Konvergen pada iterasi ke-{i+1}")
            return x1, y1
        x0, y0 = x1, y1
    print("Iterasi berhenti — Tidak konvergen.")
    return x0, y0

# ====================================
# METODE 3: NEWTON-RAPHSON
# ====================================
def newton_raphson(x0, y0):
    print("\n[Metode Newton-Raphson]")
    for i in range(max_iter):
        J = np.array([[2*x0 + y0, x0],
                      [3*y0**2, 1 + 6*x0*y0]])
        F = np.array([-f1(x0, y0), -f2(x0, y0)])
        delta = np.linalg.solve(J, F)
        x1, y1 = x0 + delta[0], y0 + delta[1]
        print(f"Iter {i+1}: x={x1:.6f}, y={y1:.6f}")
        if abs(x1 - x0) < eps and abs(y1 - y0) < eps:
            print(f"Konvergen pada iterasi ke-{i+1}")
            return x1, y1
        x0, y0 = x1, y1
    print("Tidak konvergen.")
    return x0, y0

# ====================================
# METODE 4: SECANT (APPROX PER VARIABEL)
# ====================================
def secant(x0, y0):
    print("\n[Metode Secant (per variabel)]")
    h = 1e-4
    for i in range(max_iter):
        fx = f1(x0, y0)
        fy = f2(x0, y0)
        dfx = (f1(x0 + h, y0) - fx) / h
        dfy = (f2(x0, y0 + h) - fy) / h
        x1 = x0 - fx / dfx
        y1 = y0 - fy / dfy
        print(f"Iter {i+1}: x={x1:.6f}, y={y1:.6f}")
        if abs(x1 - x0) < eps and abs(y1 - y0) < eps:
            print(f"Konvergen pada iterasi ke-{i+1}")
            return x1, y1
        x0, y0 = x1, y1
    print("Tidak konvergen.")
    return x0, y0

# ====================================
# EKSEKUSI SEMUA METODE
# ====================================
jacobi(x0, y0)
seidel(x0, y0)
newton_raphson(x0, y0)
secant(x0, y0)
