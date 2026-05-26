import cv2
import os
import sys
import re

VIDEO_VHOD = sys.argv[1]
BAZA_IZHOD = "/workspace/vzorci_a"

os.makedirs(BAZA_IZHOD, exist_ok=True)

# --- IZLUŠČI PACIENTA IZ IMENA DATOTEKE ---
filename = os.path.basename(VIDEO_VHOD)
match = re.match(r"^(patient_[^_]+)", filename)

if match:
    patient_id = match.group(1)
else:
    patient_id = "unknown_patient"

IZHODNA_MAPA = os.path.join(BAZA_IZHOD, patient_id)
os.makedirs(IZHODNA_MAPA, exist_ok=True)

print(f"Pacient: {patient_id}")
print(f"Izhodna mapa: {IZHODNA_MAPA}")

# --- ODPIRANJE VIDEA ---
cap = cv2.VideoCapture(VIDEO_VHOD)

if not cap.isOpened():
    print(f"Napaka pri odpiranju videa: {VIDEO_VHOD}")
    exit()

st_framov = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Število framov: {st_framov}")

indeksi = [int(i * st_framov / 8) for i in range(8)]
print(f"Shranjujem frame: {indeksi}")

# --- SHRANJEVANJE FRAME-OV ---
for idx in indeksi:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()

    if ret:
        pot = os.path.join(IZHODNA_MAPA, f"frame_{idx:04d}.jpg")
        cv2.imwrite(pot, frame)
        print(f"Shranjen: {pot}")
    else:
        print(f"Ni uspelo prebrati frame {idx}")

cap.release()
print("Končano!")