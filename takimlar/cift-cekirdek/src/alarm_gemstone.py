from pathlib import Path
import joblib
import queue
import csv
import tkinter as tk
import numpy as np
import sounddevice as sd
import tensorflow_hub as hub
import threading

# Sessiz Hayatlar
# Cift Cekirdek Takimi
# Manisa Bilim ve Sanat Merkezi

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"

MODEL = str(MODEL_DIR / "yamnet")
CLASSIFIER = MODEL_DIR / "alarm_model.pkl"

ESIK = 0.30
OZEL_ESIK = 0.80
ARDISIK = 3
SESSIZLIK_ESIK = 0.90

sayac = 0

clf = joblib.load(CLASSIFIER)
model = hub.load(MODEL)

with open(model.class_map_path().numpy().decode(), encoding="utf-8") as f:
    names = [r["display_name"] for r in csv.DictReader(f)]

ids = [
    i for i, n in enumerate(names)
    if n in ("Fire alarm", "Smoke detector, smoke alarm")
]

if not ids:
    raise RuntimeError("Alarm siniflari bulunamadi")

q = queue.Queue(maxsize=8)
results = queue.Queue()
stop = threading.Event()


def callback(indata, frames, time, status):
    try:
        q.put_nowait(indata[:, 0].copy())
    except queue.Full:
        pass


def worker():
    try:
        with sd.InputStream(
            device=None,
            samplerate=16000,
            channels=1,
            dtype="float32",
            blocksize=8000,
            callback=callback
        ):
            audio = np.zeros(32000, dtype=np.float32)
            filled = 0

            while not stop.is_set():
                try:
                    chunk = q.get(timeout=0.3)
                except queue.Empty:
                    continue

                audio = np.concatenate(
                    (audio[len(chunk):], chunk)
                )

                filled += len(chunk)

                if filled < len(audio):
                    continue

                scores, emb, _ = model(audio)

                custom = float(
                    clf.predict_proba(emb.numpy())[:, 1].mean()
                )

                s = scores.numpy().max(axis=0)
                best = int(np.argmax(s))
                alarm = float(max(s[i] for i in ids))

                results.put(
                    (alarm, names[best], float(s[best]), custom)
                )

    except Exception as e:
        results.put(str(e))


root = tk.Tk()
root.title("Sessiz Hayatlar - Çift Çekirdek")
root.geometry("900x480")
root.configure(bg="#17633c")

baslik = tk.Label(
    root,
    text="SESSİZ HAYATLAR",
    font=("Arial", 22, "bold"),
    fg="white",
    bg="#17633c"
)
baslik.pack(pady=20)

label = tk.Label(
    root,
    text="DİNLENİYOR",
    font=("Arial", 27, "bold"),
    fg="white",
    bg="#17633c",
    wraplength=850
)
label.pack(expand=True)

info = tk.Label(
    root,
    text="Mikrofon başlatılıyor...",
    font=("Arial", 15),
    fg="white",
    bg="#17633c",
    wraplength=850
)
info.pack(pady=20)

kurum = tk.Label(
    root,
    text="Çift Çekirdek | Manisa Bilim ve Sanat Merkezi",
    font=("Arial", 13, "bold"),
    fg="white",
    bg="#17633c"
)
kurum.pack(pady=8)

platform = tk.Label(
    root,
    text="T3 Gemstone O1 - Edge AI",
    font=("Arial", 12),
    fg="white",
    bg="#17633c"
)
platform.pack(pady=8)


def renk_degistir(bg):
    root.configure(bg=bg)
    baslik.config(bg=bg)
    label.config(bg=bg)
    info.config(bg=bg)
    kurum.config(bg=bg)
    platform.config(bg=bg)


def update():
    global sayac

    try:
        while True:
            r = results.get_nowait()

            if isinstance(r, str):
                renk_degistir("#555555")
                label.config(text="SİSTEM HATASI")
                info.config(text=r)
                continue

            alarm, name, score, custom = r

            silent = (
                name == "Silence"
                and score >= SESSIZLIK_ESIK
            )

            aday = not silent and custom >= OZEL_ESIK

            sayac = min(ARDISIK, sayac + 1) if aday else 0

            active = not silent and (
                alarm >= ESIK or sayac >= ARDISIK
            )

            bg = "#bd1515" if active else "#17633c"

            renk_degistir(bg)

            label.config(
                text="TAHLİYE ALARMI ALGILANDI"
                if active else "DİNLENİYOR"
            )

            info.config(
                text=(
                    f"Algılanan ses: {name} ({score:.2f})\n"
                    f"Yangın alarmı skoru: {alarm:.2f} | "
                    f"Özel model: {custom:.2f}\n"
                    f"Doğrulama: {sayac}/{ARDISIK} | "
                    f"Sessizlik: {'Evet' if silent else 'Hayır'}"
                )
            )

    except queue.Empty:
        pass

    root.after(100, update)


def close():
    stop.set()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", close)

threading.Thread(
    target=worker,
    daemon=True
).start()

root.after(100, update)
root.mainloop()
