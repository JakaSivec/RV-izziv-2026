import cv2
import mediapipe as mp
import numpy as np

# === NASTAVITVE ===
VIDEO_VHOD = "/data/Data/patient_001/patient_001camP_0_20241121_10_21_17.mp4"
VIDEO_IZHOD = "/workspace/sledenje_izhod.mp4"
TRAJEKTORIJA_IZHOD = "/workspace/trajektorija.csv"

# === INICIALIZACIJA MEDIAPIPE ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === ODPRI VIDEO ===
cap = cv2.VideoCapture(VIDEO_VHOD)
fps = cap.get(cv2.CAP_PROP_FPS)
sirina = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
visina = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
st_framov = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {sirina}x{visina}, {fps} FPS, {st_framov} framov")

# === PRIPRAVI IZHODNI VIDEO ===
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_IZHOD, fourcc, fps, (sirina, visina))

# === SHRANJEVANJE TRAJEKTORIJE ===
# Za vsak frame shranimo: frame_idx, cas, x_wrist, y_wrist (v pikslih)
trajektorija = []

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # MediaPipe pričakuje RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rezultat = hands.process(frame_rgb)
    
    if rezultat.multi_hand_landmarks:
        # Vzemi prvo (in edino) zaznano roko
        hand_landmarks = rezultat.multi_hand_landmarks[0]
        
        # Landmark 0 = zapestje
        wrist = hand_landmarks.landmark[0]
        x_px = wrist.x * sirina
        y_px = wrist.y * visina
        
        cas = frame_idx / fps
        trajektorija.append([frame_idx, cas, x_px, y_px])
        
        # Nariši skelet
        mp_drawing.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
        )
        
        # Nariši veliko piko na zapestje
        cv2.circle(frame, (int(x_px), int(y_px)), 8, (0, 255, 0), -1)
    else:
        # Roke ni — zapišemo NaN
        cas = frame_idx / fps
        trajektorija.append([frame_idx, cas, np.nan, np.nan])
    
    # Nariši dosedanjo trajektorijo (zelena črta)
    tocke_za_risanje = [
        (int(t[2]), int(t[3])) for t in trajektorija 
        if not np.isnan(t[2])
    ]
    for i in range(1, len(tocke_za_risanje)):
        cv2.line(frame, tocke_za_risanje[i-1], tocke_za_risanje[i], 
                 (0, 255, 255), 2)
    
    out.write(frame)
    frame_idx += 1
    
    # Izpis napredka vsakih 50 framov
    if frame_idx % 50 == 0:
        print(f"  Obdelan frame {frame_idx}/{st_framov}")

# === ZAPRI VSE ===
cap.release()
out.release()
hands.close()

# === SHRANI TRAJEKTORIJO V CSV ===
trajektorija_np = np.array(trajektorija)
np.savetxt(
    TRAJEKTORIJA_IZHOD,
    trajektorija_np,
    delimiter=",",
    header="frame,cas_s,x_px,y_px",
    comments=""
)

print(f"\nKončano!")
print(f"  Video shranjen: {VIDEO_IZHOD}")
print(f"  Trajektorija shranjena: {TRAJEKTORIJA_IZHOD}")
print(f"  Zaznana roka v {np.sum(~np.isnan(trajektorija_np[:,2]))}/{len(trajektorija_np)} framih")