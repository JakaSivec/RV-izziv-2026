import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import os

# === NASTAVITVE ===
TRAJEKTORIJA_VHOD = "/workspace/trajektorija.csv"
KALIBRACIJA_VHOD = "/workspace/kalibracija.txt"
GRAF_IZHOD = "/workspace/kinematika.png"
KINEMATIKA_CSV = "/workspace/kinematika.csv"

FPS = 25.0
DT = 1.0 / FPS

OKNO = 11
RED = 3

# === BRANJE KALIBRACIJE ===
mm_na_piksel = 1.0  # privzeto, če ni kalibracije
if os.path.exists(KALIBRACIJA_VHOD):
    with open(KALIBRACIJA_VHOD, "r") as f:
        for vrstica in f:
            if vrstica.startswith("mm_na_piksel="):
                mm_na_piksel = float(vrstica.split("=")[1])
    print(f"Naložena kalibracija: 1 piksel = {mm_na_piksel:.4f} mm")
else:
    print("OPOZORILO: kalibracija ni najdena, rezultati bodo v pikslih")

# === NALOŽI TRAJEKTORIJO ===
podatki = np.loadtxt(TRAJEKTORIJA_VHOD, delimiter=",", skiprows=1)
frame = podatki[:, 0]
cas = podatki[:, 1]
x = podatki[:, 2]
y = podatki[:, 3]

print(f"Naloženih {len(podatki)} točk")
print(f"  Veljavnih (brez NaN): {np.sum(~np.isnan(x))}")

# === INTERPOLACIJA NaN-ov ===
def interpoliraj_nan(signal):
    s = signal.copy()
    nan_maska = np.isnan(s)
    if np.any(nan_maska):
        indeksi = np.arange(len(s))
        s[nan_maska] = np.interp(
            indeksi[nan_maska],
            indeksi[~nan_maska],
            s[~nan_maska]
        )
    return s

x = interpoliraj_nan(x)
y = interpoliraj_nan(y)

# === PRETVORBA V MILIMETRE ===
x_mm = x * mm_na_piksel
y_mm = y * mm_na_piksel

# === GLAJENJE ===
x_smooth = savgol_filter(x_mm, OKNO, RED)
y_smooth = savgol_filter(y_mm, OKNO, RED)

# === HITROST (1. odvod) ===
vx = savgol_filter(x_mm, OKNO, RED, deriv=1, delta=DT)
vy = savgol_filter(y_mm, OKNO, RED, deriv=1, delta=DT)
v = np.sqrt(vx**2 + vy**2)  # mm/s

# === POSPEŠEK (2. odvod) ===
ax = savgol_filter(x_mm, OKNO, RED, deriv=2, delta=DT)
ay = savgol_filter(y_mm, OKNO, RED, deriv=2, delta=DT)
a = np.sqrt(ax**2 + ay**2)  # mm/s^2

# === PREVOŽENA POT d ===
dx = np.diff(x_smooth, prepend=x_smooth[0])
dy = np.diff(y_smooth, prepend=y_smooth[0])
korak = np.sqrt(dx**2 + dy**2)
d = np.cumsum(korak)  # mm

print(f"\nRezultati:")
print(f"  Skupna prevožena pot: {d[-1]:.1f} mm = {d[-1]/1000:.2f} m")
print(f"  Maksimalna hitrost:   {np.max(v):.1f} mm/s = {np.max(v)/1000:.2f} m/s")
print(f"  Povprečna hitrost:    {np.mean(v):.1f} mm/s")
print(f"  Maksimalni pospešek:  {np.max(a):.1f} mm/s² = {np.max(a)/1000:.2f} m/s²")

# === GRAFI ===
fig, osi = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

osi[0].plot(cas, x_smooth, label="x", color="C0")
osi[0].plot(cas, y_smooth, label="y", color="C1")
osi[0].set_ylabel("Pozicija [mm]")
osi[0].set_title("Pozicija zapestja skozi čas")
osi[0].legend()
osi[0].grid(True, alpha=0.3)

osi[1].plot(cas, d, color="C2")
osi[1].set_ylabel("d [mm]")
osi[1].set_title("Prevožena pot d(t)")
osi[1].grid(True, alpha=0.3)

osi[2].plot(cas, v, color="C3")
osi[2].set_ylabel("v [mm/s]")
osi[2].set_title("Hitrost |v|(t)")
osi[2].grid(True, alpha=0.3)

osi[3].plot(cas, a, color="C4")
osi[3].set_ylabel("a [mm/s²]")
osi[3].set_xlabel("Čas [s]")
osi[3].set_title("Pospešek |a|(t)")
osi[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(GRAF_IZHOD, dpi=120)
print(f"\nGraf shranjen: {GRAF_IZHOD}")

# === SHRANI ===
izhod = np.column_stack([frame, cas, x_smooth, y_smooth, d, v, a])
np.savetxt(
    KINEMATIKA_CSV,
    izhod,
    delimiter=",",
    header="frame,cas_s,x_mm,y_mm,d_mm,v_mm_s,a_mm_s2",
    comments=""
)
print(f"Kinematika shranjena: {KINEMATIKA_CSV}")