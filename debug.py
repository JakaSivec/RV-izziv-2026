import cv2
import numpy as np
from sklearn.cluster import DBSCAN

frame = cv2.imread("/workspace/test_050.jpg")
print("Oblika:", frame.shape)

# Maksimum med kanali (zazna tudi modre LED)
max_kanal = np.max(frame, axis=2).astype(np.uint8)
_, thresh = cv2.threshold(max_kanal, 200, 255, cv2.THRESH_BINARY)

# Shrani threshold za pregled
cv2.imwrite("/workspace/debug_thresh_050.jpg", thresh)

konture, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Kontur skupaj: {len(konture)}")

# Vse konture - tudi velikosti
vse_velikosti = [cv2.contourArea(c) for c in konture]
print(f"Velikosti kontur: min={min(vse_velikosti):.0f}, max={max(vse_velikosti):.0f}")

# Po obstoječem filtru (10-300)
kandidati = []
for c in konture:
    area = cv2.contourArea(c)
    if 10 < area < 300:
        M = cv2.moments(c)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            kandidati.append([cx, cy, area])

print(f"Kandidatov v filtru 10-300: {len(kandidati)}")
print("Velikosti kandidatov:")
for k in kandidati:
    print(f"  ({k[0]:3d}, {k[1]:3d})  area={k[2]:.0f}")

# Vizualiziraj na sliki
izhod = frame.copy()
for k in kandidati:
    cv2.circle(izhod, (k[0], k[1]), 10, (0, 255, 0), 2)
    cv2.circle(izhod, (k[0], k[1]), 2, (0, 0, 255), 3)

cv2.imwrite("/workspace/debug_kandidati_050.jpg", izhod)
print("\nShranjeno:")
print("  /workspace/debug_thresh_050.jpg     - binarni threshold")
print("  /workspace/debug_kandidati_050.jpg  - najdeni kandidati")

# Poskusi clustering, če imamo dovolj točk
if len(kandidati) >= 9:
    tocke = np.array([[k[0], k[1]] for k in kandidati])
    clustering = DBSCAN(eps=60, min_samples=5).fit(tocke)
    labels = clustering.labels_
    skupine = set(labels) - {-1}
    print(f"\nSkupin (DBSCAN, eps=60): {len(skupine)}")
    for sk_id in skupine:
        n = np.sum(labels == sk_id)
        print(f"  Skupina {sk_id}: {n} točk")