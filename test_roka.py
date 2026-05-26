import cv2
import os

VIDEO_VHOD = "/workspace/sledenje_izhod.mp4"
IZHODNA_MAPA = "/workspace/vzorci"

# Naredi mapo, če še ne obstaja
os.makedirs(IZHODNA_MAPA, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_VHOD)
st_framov = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Shrani 8 enakomerno razporejenih framov
indeksi = [int(i * st_framov / 8) for i in range(8)]
print(f"Shranjujem framove: {indeksi}")

for idx in indeksi:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    if ret:
        pot = f"{IZHODNA_MAPA}/frame_{idx:04d}.jpg"
        cv2.imwrite(pot, frame)
        print(f"  Shranjen: {pot}")

cap.release()
print("Končano!")