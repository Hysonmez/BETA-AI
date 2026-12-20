"""USB kameradan maket verisi toplama (laptopta çalışır).

Tuşlar:  SPACE = fotoğraf kaydet   R = video kaydını başlat/durdur   P = sürüşü duraklat/başlat
         M = model önizlemesini aç/kapat (yalnızca kontrol için)   Q = çık
Fotoğraflar: --cikti/foto/maket_001.jpg ...   Videolar: --cikti/video/maket_video_01.mp4
Kullanım:  python kamera_kayit.py --kamera 0 --cikti ../../../../veri
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0, help="0 dahili kamera ise USB kamera genelde 1")
    ap.add_argument("--cikti", default=str(Path(__file__).resolve().parents[4] / "veri"))
    ap.add_argument("--genislik", type=int, default=1280)
    ap.add_argument("--yukseklik", type=int, default=720)
    ap.add_argument("--seri", help="Arduino portu (ör. COM5): model kararını rover'a gönderir (M açıkken)")
    ap.add_argument("--surus", action="store_true", help="başlarken modeli ve sürüşü açık başlat")
    a = ap.parse_args()

    foto_dir, video_dir = Path(a.cikti) / "foto", Path(a.cikti) / "video"
    foto_dir.mkdir(parents=True, exist_ok=True); video_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.kamera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.genislik); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.yukseklik)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {a.kamera} açılamadı; --kamera 1 deneyin")

    seg = None
    model_acik = bool(a.surus)
    port = None
    if a.seri:
        import serial  # pip install pyserial
        port = serial.Serial(a.seri, 115200, timeout=0)
        time.sleep(2)  # Arduino açılışta resetlenir
        print("Arduino bağlandı:", a.seri, "- sürüş için M açık olmalı, P ile duraklat")
    surus_acik = bool(a.surus)
    KOMUT = {"SOL": b"L", "ORTA": b"F", "SAG": b"R", "DUR": b"S"}
    son_gonder = 0.0
    yazici = None
    n_foto = len(list(foto_dir.glob("maket_*.jpg")))
    n_video = len(list(video_dir.glob("*.mp4")))
    print(f"Kayıt klasörü: {Path(a.cikti).resolve()}")
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        if yazici is not None:
            yazici.write(kare)
        goster = kare.copy()
        if model_acik:
            if seg is None:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from cekirdek import Segmentor, bindir, karar_ver
                seg = (Segmentor(cpu_zorla=True), bindir, karar_ver)
            s, bindir, karar_ver = seg
            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            harita = s.tahmin(rgb)
            k, m = karar_ver(harita)
            goster = cv2.cvtColor(bindir(rgb, harita, k, m, "SURUS" if (port and surus_acik) else "onizleme"), cv2.COLOR_RGB2BGR)
            if port is not None and time.time() - son_gonder > 0.1:
                port.write(KOMUT[k] if surus_acik else b"S"); son_gonder = time.time()
        durum = f"foto:{n_foto}  " + ("KAYIT" if yazici else "") + ("  MODEL" if model_acik else "")
        cv2.putText(goster, durum, (10, goster.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("tasia kamera  (SPACE foto, R video, M model, Q cik)", goster)
        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        if tus == ord("p"):
            surus_acik = not surus_acik
            print("sürüş", "AÇIK" if surus_acik else "DURAKLATILDI")
        if port is not None and not model_acik and time.time() - son_gonder > 0.1:
            port.write(b"S"); son_gonder = time.time()
        if tus == ord(" "):
            n_foto += 1
            yol = foto_dir / f"maket_{n_foto:03d}.jpg"
            ok_enc, buf = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok_enc:
                yol.write_bytes(buf.tobytes())  # Türkçe karakterli yollarda cv2.imwrite sessizce başarısız olur
            if yol.is_file() and yol.stat().st_size > 0:
                print("kaydedildi:", yol)
            else:
                n_foto -= 1; print("!! KAYDEDILEMEDI:", yol)
        if tus == ord("r"):
            if yazici is None:
                n_video += 1
                yol = video_dir / f"maket_video_{n_video:02d}.mp4"
                h, w = kare.shape[:2]
                os.chdir(video_dir)  # göreli ad: Türkçe karakterli tam yol OpenCV'de sorun çıkarır
                yazici = cv2.VideoWriter(yol.name, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                print("video kaydı başladı:", yol if yazici.isOpened() else "!! VIDEO ACILAMADI")
            else:
                yazici.release(); yazici = None; print("video kaydı durdu")
        if tus == ord("m"):
            model_acik = not model_acik
    if yazici is not None:
        yazici.release()
    if port is not None:
        port.write(b"S"); port.close()
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
