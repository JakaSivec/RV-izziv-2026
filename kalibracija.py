import cv2
import numpy as np
from sklearn.cluster import DBSCAN

# === NASTAVITVE ===
SLIKA = "/workspace/prvi_frame.jpg"
IZHODNA_SLIKA = "/workspace/kalibracija_rezultat.jpg"

# Standardni 9HPT: razdalja med sosednjimi luknjicami = 32 mm
RAZDALJA_MM = 32.0


# === KORAK 1: Najdi vse svetle pike (LED luknjice + odboji) ===
frame = cv2.imread(SLIKA)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
konture, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

kandidati = []
for c in konture:
    area = cv2.contourArea(c)
    if 10 < area < 300:
        M = cv2.moments(c)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            kandidati.append([cx, cy])

kandidati = np.array(kandidati)
print(f"Najdenih kandidatov: {len(kandidati)}")


# === KORAK 2: DBSCAN clustering ===
# Točke v isti mreži so blizu skupaj (max ~50 px); šum je daleč
# eps = max razdalja za sosednjost; min_samples = vsaj 5 točk za skupino
clustering = DBSCAN(eps=60, min_samples=5).fit(kandidati)
labels = clustering.labels_
unikatne_skupine = set(labels) - {-1}  # -1 = šum

print(f"Najdenih skupin: {len(unikatne_skupine)}")


# === KORAK 3: Za vsako skupino preveri, ali je 3x3 mreža ===
def preveri_mrezo(tocke):
    """Preveri, ali je skupina točk 3x3 mreža. Vrne (je_mreza, povprecna_razdalja_px)"""
    if len(tocke) < 9 or len(tocke) > 12:
        return False, None
    
    # Razdalje vsake točke do vseh drugih
    razdalje = []
    for i in range(len(tocke)):
        for j in range(i+1, len(tocke)):
            d = np.linalg.norm(tocke[i] - tocke[j])
            razdalje.append(d)
    
    razdalje = np.array(razdalje)
    # Najkrajše razdalje (= sosedi v mreži)
    # V mreži 3x3 ima vsaka točka 2-4 sosede na razdalji ~step
    # Vzamemo 12 najmanjših (= 12 robov v 3x3 mreži)
    najkrajse = np.sort(razdalje)[:12]
    
    povp = np.mean(najkrajse)
    std = np.std(najkrajse)
    
    # Če je standard. odklon majhen, je to res redna mreža
    if std / povp < 0.15:  # max 15% variacija
        return True, povp
    return False, None


veljavne_mreze = []
for skupina_id in unikatne_skupine:
    tocke_skupine = kandidati[labels == skupina_id]
    je_mreza, povp_razdalja = preveri_mrezo(tocke_skupine)
    
    print(f"  Skupina {skupina_id}: {len(tocke_skupine)} točk, "
          f"{'MREŽA' if je_mreza else 'ne'} "
          f"{f'(povp. razdalja: {povp_razdalja:.1f} px)' if je_mreza else ''}")
    
    if je_mreza:
        veljavne_mreze.append({
            "id": skupina_id,
            "tocke": tocke_skupine,
            "razdalja_px": povp_razdalja
        })


# === KORAK 4: Izračunaj kalibracijo ===
if veljavne_mreze:
    # Vzamemo povprečje vseh veljavnih mrež za večjo robustnost
    razdalje_px = [m["razdalja_px"] for m in veljavne_mreze]
    povp_razdalja_px = np.mean(razdalje_px)
    
    mm_na_piksel = RAZDALJA_MM / povp_razdalja_px
    
    print(f"\n=== KALIBRACIJA ===")
    print(f"Veljavnih mrež: {len(veljavne_mreze)}")
    print(f"Povprečna razdalja med sosednjimi luknjicami: {povp_razdalja_px:.2f} px")
    print(f"Standardna razdalja: {RAZDALJA_MM} mm")
    print(f"==> mm na piksel: {mm_na_piksel:.4f}")
    print(f"==> 1 piksel = {mm_na_piksel:.4f} mm")
    
    # Shrani kalibracijo v datoteko
    with open("/workspace/kalibracija.txt", "w") as f:
        f.write(f"mm_na_piksel={mm_na_piksel:.6f}\n")
        f.write(f"piksel_razdalja={povp_razdalja_px:.4f}\n")
        f.write(f"mm_razdalja={RAZDALJA_MM}\n")
    print(f"Shranjeno v /workspace/kalibracija.txt")
else:
    print("\n!!! Nobena veljavna mreža ni bila najdena !!!")
    mm_na_piksel = None


# === KORAK 5: Vizualizacija ===
izhod = frame.copy()
barve_skupin = [(0,255,0), (0,255,255), (255,0,255), (255,255,0)]

for i, skupina_id in enumerate(unikatne_skupine):
    barva = barve_skupin[i % len(barve_skupin)]
    tocke_skupine = kandidati[labels == skupina_id]
    je_mreza, _ = preveri_mrezo(tocke_skupine)
    
    for x, y in tocke_skupine:
        if je_mreza:
            cv2.circle(izhod, (int(x), int(y)), 10, (0, 255, 0), 2)  # zeleno
            cv2.circle(izhod, (int(x), int(y)), 2, (0, 0, 255), 3)
        else:
            cv2.circle(izhod, (int(x), int(y)), 8, (100, 100, 100), 1)  # siva

# Šum (label = -1)
sum_tocke = kandidati[labels == -1]
for x, y in sum_tocke:
    cv2.circle(izhod, (int(x), int(y)), 6, (0, 0, 255), 1)  # rdeča = šum

cv2.imwrite(IZHODNA_SLIKA, izhod)
print(f"\nSlika shranjena: {IZHODNA_SLIKA}")
print(f"  Zelena = del veljavne mreže (uporabljeno za kalibracijo)")
print(f"  Siva = zaznana skupina, a ni mreža")
print(f"  Rdeča = šum (osamljene točke)")