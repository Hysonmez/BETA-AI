from pathlib import Path
import joblib
import queue
import csv
import tkinter as tk
import numpy as np
import sounddevice as sd
import tensorflow_hub as hub
import threading

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE.parent / "model"

if not (MODEL_DIR / "alarm_model.pkl").is_file():
    MODEL_DIR = BASE

MODEL = str(MODEL_DIR / "yamnet")

ESIK = 0.30
OZEL_ESIK = 0.80
ARDISIK = 3
sayac = 0
SESSIZLIK_ESIK = 0.90

clf = joblib.load(MODEL_DIR / "alarm_model.pkl")
model = hub.load(MODEL)

with open(model.class_map_path().numpy().decode(), encoding='utf-8') as f:
    names = [r['display_name'] for r in csv.DictReader(f)]

ids = [i for i, n in enumerate(names) if n in ('Fire alarm', 'Smoke detector, smoke alarm')]

if not ids:
    raise RuntimeError('Alarm siniflari bulunamadi')

q = queue.Queue(4)
results = queue.Queue()
stop = threading.Event()

def callback(indata, frames, time, status):
    try:
        q.put_nowait(indata[:, 0].copy())
    except queue.Full:
        q.get_nowait()
        q.put_nowait(indata[:, 0].copy())

def worker():
    try:
        with sd.InputStream(device=None, samplerate=16000, channels=1, dtype='float32', blocksize=8000, callback=callback):
            audio = np.zeros(32000, dtype=np.float32)
            filled = 0

            while not stop.is_set():
                try:
                    chunk = q.get(timeout=0.3)
                except queue.Empty:
                    continue

                audio = np.concatenate((audio[len(chunk):], chunk))
                filled += len(chunk)

                if filled < len(audio):
                    continue

                scores, emb, _ = model(audio)
                custom = float(clf.predict_proba(emb.numpy())[:, 1].mean())
                s = scores.numpy().max(axis=0)
                best = int(np.argmax(s))
                alarm = float(max(s[i] for i in ids))

                results.put((alarm, names[best], float(s[best]), custom))

    except Exception as e:
        results.put(str(e))

root = tk.Tk()
root.title('Gemstone - Alarm Algilama V4')
root.geometry('760x380')
root.configure(bg='#17633c')

label = tk.Label(root, text='DİNLENİYOR', font=('Arial', 27, 'bold'), fg='white', bg='#17633c')
label.pack(expand=True)

info = tk.Label(root, text='Mikrofon başlatılıyor...', font=('Arial', 15), fg='white', bg='#17633c', wraplength=700)
info.pack(pady=30)

def update():
    global sayac

    try:
        while True:
            r = results.get_nowait()

            if isinstance(r, str):
                info.config(text=r)
                label.config(text='HATA', bg='#555555')
                root.configure(bg='#555555')
                continue

            alarm, name, score, custom = r

            silent = name == "Silence" and score >= SESSIZLIK_ESIK
            aday = not silent and custom >= OZEL_ESIK
            sayac = min(ARDISIK, sayac + 1) if aday else 0

            active = not silent and (alarm >= ESIK or sayac >= ARDISIK)

            bg = '#bd1515' if active else '#17633c'

            root.configure(bg=bg)

            label.config(
                bg=bg,
                text='TAHLİYE ALARMI ALGILANDI' if active else 'DİNLENİYOR'
            )

            info.config(
                bg=bg,
                text=f'Algılanan ses: {name} ({score:.2f})\nYangın alarmı skoru: {alarm:.2f} | Özel model: {custom:.2f} | Dogrulama: {sayac}/{ARDISIK} | Sessizlik: {"Evet" if silent else "Hayir"}'
            )

    except queue.Empty:
        pass

    root.after(100, update)

def close():
    stop.set()
    root.destroy()

root.protocol('WM_DELETE_WINDOW', close)
threading.Thread(target=worker, daemon=True).start()
root.after(100, update)
root.mainloop()
