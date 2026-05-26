
import cv2
import mediapipe as mp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.cluster import DBSCAN
import os
import sys


# ============================================================
# FUNKCIJE
# ============================================================

def najdi_kalibracijo(frame, razdalja_mm=32.0):
    """
    Iz slike najde 9HPT mrežo luknjic in izračuna mm/px.
    Vrne mm_na_piksel ali None, če ne uspe.
    """
    # Maksimum med R, G, B kanali (zazna tudi modre LED)
    max_kanal = np.max(frame, axis=2).astype(np.uint8)
    _, thresh = cv2.threshold(max_kanal, 200, 255, cv2.THRESH_BINARY)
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

    if len(kandidati) < 9:
        return None

    kandidati = np.array(kandidati)
    
    # Manjši eps - loči mreže narazen (sosedi v mreži so ~32 px, med mrežama ~100+ px)
    clustering = DBSCAN(eps=45, min_samples=4).fit(kandidati)
    labels = clustering.labels_
    unikatne_skupine = set(labels) - {-1}

    razdalje_px = []
    for sk_id in unikatne_skupine:
        tocke = kandidati[labels == sk_id]
        if len(tocke) < 9 or len(tocke) > 12:
            continue
        rs = []
        for i in range(len(tocke)):
            for j in range(i+1, len(tocke)):
                d = np.linalg.norm(tocke[i] - tocke[j])
                rs.append(d)
        najkrajse = np.sort(rs)[:12]
        povp = np.mean(najkrajse)
        std = np.std(najkrajse)
        if std / povp < 0.2:  # malo rahlejši kriterij
            razdalje_px.append(povp)

    if not razdalje_px:
        return None

    povp_px = np.mean(razdalje_px)
    return razdalja_mm / povp_px


def najdi_kalibracijo_iz_videa(cap, max_framov=30):
    """
    Poskusi najti kalibracijo iz prvih nekaj framov.
    Vzame medianno vrednost veljavnih mm/px ocen.
    """
    ocene = []
    original_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
    
    for _ in range(max_framov):
        ret, frame = cap.read()
        if not ret:
            break
        mm_px = najdi_kalibracijo(frame)
        if mm_px is not None:
            ocene.append(mm_px)
    
    # Vrni se na začetek
    cap.set(cv2.CAP_PROP_POS_FRAMES, original_pos)
    
    if not ocene:
        return None
    return float(np.median(ocene)), len(ocene)


def sledi_roki(video_pot, izhodni_video_pot=None):
    """
    Predeli video, sledi roki z MediaPipe, vrne trajektorijo + FPS.
    Če izhodni_video_pot ni None, shrani video z narisanim skeletom.
    """
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_pot)
    fps = cap.get(cv2.CAP_PROP_FPS)
    sirina = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    visina = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    st_framov = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = None
    if izhodni_video_pot:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(izhodni_video_pot, fourcc, fps, (sirina, visina))

    trajektorija = []
    tocke_za_risanje = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rezultat = hands.process(frame_rgb)

        cas = frame_idx / fps
        if rezultat.multi_hand_landmarks:
            hl = rezultat.multi_hand_landmarks[0]
            wrist = hl.landmark[0]
            x_px = wrist.x * sirina
            y_px = wrist.y * visina
            trajektorija.append([frame_idx, cas, x_px, y_px])
            tocke_za_risanje.append((int(x_px), int(y_px)))

            if out is not None:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                cv2.circle(frame, (int(x_px), int(y_px)), 8, (0, 255, 0), -1)
        else:
            trajektorija.append([frame_idx, cas, np.nan, np.nan])

        if out is not None:
            for i in range(1, len(tocke_za_risanje)):
                cv2.line(frame, tocke_za_risanje[i-1], tocke_za_risanje[i],
                         (0, 255, 255), 2)
            out.write(frame)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Obdelan frame {frame_idx}/{st_framov}")

    cap.release()
    if out is not None:
        out.release()
    hands.close()

    return np.array(trajektorija), fps


def izracunaj_kinematiko(trajektorija, fps, mm_na_piksel, okno=11, red=3):
    """
    Iz trajektorije izračuna pozicijo, pot, hitrost in pospešek (vse v mm).
    Vrne slovar z rezultati.
    """
    frame = trajektorija[:, 0]
    cas = trajektorija[:, 1]
    x = trajektorija[:, 2]
    y = trajektorija[:, 3]

    # Interpolacija NaN
    def interp_nan(s):
        s = s.copy()
        m = np.isnan(s)
        if np.any(m):
            idx = np.arange(len(s))
            if np.any(~m):
                s[m] = np.interp(idx[m], idx[~m], s[~m])
        return s

    x = interp_nan(x)
    y = interp_nan(y)

    # Pretvorba v mm
    x_mm = x * mm_na_piksel
    y_mm = y * mm_na_piksel

    # Glajenje + odvodi (Savitzky-Golay)
    dt = 1.0 / fps
    x_smooth = savgol_filter(x_mm, okno, red)
    y_smooth = savgol_filter(y_mm, okno, red)

    vx = savgol_filter(x_mm, okno, red, deriv=1, delta=dt)
    vy = savgol_filter(y_mm, okno, red, deriv=1, delta=dt)
    v = np.sqrt(vx**2 + vy**2)

    ax = savgol_filter(x_mm, okno, red, deriv=2, delta=dt)
    ay = savgol_filter(y_mm, okno, red, deriv=2, delta=dt)
    a = np.sqrt(ax**2 + ay**2)

    dx = np.diff(x_smooth, prepend=x_smooth[0])
    dy = np.diff(y_smooth, prepend=y_smooth[0])
    korak = np.sqrt(dx**2 + dy**2)
    d = np.cumsum(korak)

    return {
        "frame": frame,
        "cas": cas,
        "x_mm": x_smooth,
        "y_mm": y_smooth,
        "d_mm": d,
        "v_mm_s": v,
        "a_mm_s2": a,
    }


def narisi_grafe(kin, izhodna_pot):
    """Nariše 4 grafe (pozicija, d, v, a) in shrani v datoteko."""
    fig, osi = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

    osi[0].plot(kin["cas"], kin["x_mm"], label="x", color="C0")
    osi[0].plot(kin["cas"], kin["y_mm"], label="y", color="C1")
    osi[0].set_ylabel("Pozicija [mm]")
    osi[0].set_title("Pozicija zapestja skozi čas")
    osi[0].legend()
    osi[0].grid(True, alpha=0.3)

    osi[1].plot(kin["cas"], kin["d_mm"], color="C2")
    osi[1].set_ylabel("d [mm]")
    osi[1].set_title("Prevožena pot d(t)")
    osi[1].grid(True, alpha=0.3)

    osi[2].plot(kin["cas"], kin["v_mm_s"], color="C3")
    osi[2].set_ylabel("v [mm/s]")
    osi[2].set_title("Hitrost |v|(t)")
    osi[2].grid(True, alpha=0.3)

    osi[3].plot(kin["cas"], kin["a_mm_s2"], color="C4")
    osi[3].set_ylabel("a [mm/s²]")
    osi[3].set_xlabel("Čas [s]")
    osi[3].set_title("Pospešek |a|(t)")
    osi[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(izhodna_pot, dpi=120)
    plt.close()


# ============================================================
# GLAVNA RUTINA
# ============================================================

def obdelaj_video(video_pot, izhodna_mapa):
    os.makedirs(izhodna_mapa, exist_ok=True)
    
    print(f"\n=== OBDELUJEM: {video_pot} ===")
    print(f"Izhodna mapa: {izhodna_mapa}")

    # 1. Kalibracija
    print("\n[1/3] Kalibracija...")
    cap = cv2.VideoCapture(video_pot)
    if not cap.isOpened():
        print(f"NAPAKA: ne morem odpreti {video_pot}")
        return None

    rez_kal = najdi_kalibracijo_iz_videa(cap, max_framov=30)
    cap.release()

    if rez_kal is None:
        print("  Kalibracija ni uspela, uporabljam 1 px = 1 mm")
        mm_px = 1.0
        st_ocen = 0
    else:
        mm_px, st_ocen = rez_kal
        print(f"  Kalibracija uspešna (iz {st_ocen} framov): 1 px = {mm_px:.4f} mm")

    # 2. Sledenje roki
    print("\n[2/3] Sledenje roki...")
    video_z_skeletom = os.path.join(izhodna_mapa, "sledenje.mp4")
    trajektorija, fps = sledi_roki(video_pot, video_z_skeletom)
    veljavnih = int(np.sum(~np.isnan(trajektorija[:, 2])))
    print(f"  Zaznana roka v {veljavnih}/{len(trajektorija)} framih "
          f"({100*veljavnih/len(trajektorija):.1f}%)")
    
    if veljavnih < 50:
        print("  OPOZORILO: premalo zaznav, rezultati nezanesljivi!")

    # 3. Kinematika
    print("\n[3/3] Izračun kinematike...")
    kin = izracunaj_kinematiko(trajektorija, fps, mm_px)

    rezultat = {
        "video": video_pot,
        "fps": fps,
        "st_framov": len(trajektorija),
        "veljavnih_framov": veljavnih,
        "mm_na_piksel": mm_px,
        "st_kalibracijskih_framov": st_ocen,
        "skupna_pot_mm": float(kin["d_mm"][-1]),
        "max_hitrost_mm_s": float(np.max(kin["v_mm_s"])),
        "povp_hitrost_mm_s": float(np.mean(kin["v_mm_s"])),
        "max_pospesek_mm_s2": float(np.max(kin["a_mm_s2"])),
    }

    # Shrani podatke
    csv_pot = os.path.join(izhodna_mapa, "kinematika.csv")
    izhod_array = np.column_stack([
        kin["frame"], kin["cas"], kin["x_mm"], kin["y_mm"],
        kin["d_mm"], kin["v_mm_s"], kin["a_mm_s2"]
    ])
    np.savetxt(csv_pot, izhod_array, delimiter=",",
               header="frame,cas_s,x_mm,y_mm,d_mm,v_mm_s,a_mm_s2", comments="")

    # Graf
    narisi_grafe(kin, os.path.join(izhodna_mapa, "kinematika.png"))

    # Povzetek
    povzetek_pot = os.path.join(izhodna_mapa, "povzetek.txt")
    with open(povzetek_pot, "w") as f:
        for k, v in rezultat.items():
            f.write(f"{k}: {v}\n")

    print(f"\n=== POVZETEK ===")
    print(f"  Skupna pot:        {rezultat['skupna_pot_mm']:.1f} mm")
    print(f"  Max hitrost:       {rezultat['max_hitrost_mm_s']:.1f} mm/s")
    print(f"  Povp. hitrost:     {rezultat['povp_hitrost_mm_s']:.1f} mm/s")
    print(f"  Max pospešek:      {rezultat['max_pospesek_mm_s2']:.1f} mm/s²")
    print(f"  Rezultati shranjeni v: {izhodna_mapa}")

    return rezultat


# ============================================================
# UKAZNA VRSTICA
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uporaba: python3 glavna.py <pot_do_videa> [<izhodna_mapa>]")
        sys.exit(1)

    video_pot = sys.argv[1]
    
    if len(sys.argv) >= 3:
        izhodna_mapa = sys.argv[2]
    else:
        ime_videa = os.path.splitext(os.path.basename(video_pot))[0]
        izhodna_mapa = f"/workspace/rezultati/{ime_videa}"

    obdelaj_video(video_pot, izhodna_mapa)