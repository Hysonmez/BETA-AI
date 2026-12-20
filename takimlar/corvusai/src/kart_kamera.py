#!/usr/bin/env python3
"""Kartta çalışır: Karta takılı USB kameradan görüntü alır, NPU'da (TIDL) duman/ateş
tespiti yapar ve sonucu tarayıcıda izlenebilen canlı bir yayın (MJPEG) olarak sunar.

Çalıştırma (root olarak, Edge AI ortamı yüklüyken):
    sudo su
    source /opt/t3-edgeai-env
    python3 kart_kamera.py --model-dizini /home/gemstone/tiny16/model

İzlemek için bilgisayarda tarayıcıdan:  http://192.168.7.2:8080   (USB bağlantısı)
Durdurmak için kartta Ctrl+C.
"""
import argparse
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import onnxruntime as ort

SINIF_ADLARI = {0: "duman", 1: "ates"}
SINIF_RENKLERI = {0: (200, 200, 200), 1: (0, 0, 255)}  # BGR
GIRIS_BOYUTU = 416
DOLGU_RENGI = 114


# ---------------------------------------------------------------- model
def oturum_ac(model_dizini):
    onnx_yolu = os.path.join(model_dizini, "model", "model.onnx")
    artifacts = os.path.join(model_dizini, "artifacts")
    oturum = ort.InferenceSession(
        onnx_yolu,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"artifacts_folder": artifacts}, {}],
    )
    print("Kullanılan sağlayıcılar:", oturum.get_providers(), flush=True)
    return oturum


def on_isle(kare_bgr, rgb_cevir):
    """param.yaml'daki gibi: oranı koruyarak 416'ya sığdır, sağ/alt boşluğu 114 ile doldur.
    Model BGR bekliyor; OpenCV de BGR okuduğu için varsayılan olarak kanal çevrilmez."""
    h, w = kare_bgr.shape[:2]
    olcek = min(GIRIS_BOYUTU / w, GIRIS_BOYUTU / h)
    yw, yh = int(round(w * olcek)), int(round(h * olcek))
    kucuk = cv2.resize(kare_bgr, (yw, yh), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((GIRIS_BOYUTU, GIRIS_BOYUTU, 3), DOLGU_RENGI, dtype=np.uint8)
    tuval[:yh, :yw] = kucuk
    if rgb_cevir:
        tuval = tuval[:, :, ::-1]
    giris = tuval.transpose(2, 0, 1)[None].astype(np.float32)  # NCHW, 0-255
    return np.ascontiguousarray(giris), olcek


def tespit_et(oturum, giris_adi, kare, esikler, rgb_cevir):
    giris, olcek = on_isle(kare, rgb_cevir)
    t0 = time.perf_counter()
    dets, labels = oturum.run(None, {giris_adi: giris})[:2]
    npu_ms = (time.perf_counter() - t0) * 1000
    dets, labels = dets.reshape(-1, 5), labels.reshape(-1)
    sonuclar = []
    for (x1, y1, x2, y2, skor), etiket in zip(dets, labels):
        if int(etiket) not in SINIF_ADLARI or skor < esikler[int(etiket)]:
            continue
        sonuclar.append((int(etiket), float(skor), x1 / olcek, y1 / olcek, x2 / olcek, y2 / olcek))
    return sonuclar, npu_ms


def ciz(kare, sonuclar, npu_ms, fps, alarm, teyit, pencere):
    for etiket, skor, x1, y1, x2, y2 in sonuclar:
        renk = SINIF_RENKLERI[etiket]
        cv2.rectangle(kare, (int(x1), int(y1)), (int(x2), int(y2)), renk, 2)
        cv2.putText(kare, f"{SINIF_ADLARI[etiket]} {skor:.2f}", (int(x1), max(15, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
    cv2.putText(kare, f"NPU: {npu_ms:.1f} ms", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(kare, f"FPS: {fps:.1f}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(kare, f"Teyit: {teyit}/{pencere}", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if alarm:
        cv2.rectangle(kare, (0, 0), (kare.shape[1] - 1, kare.shape[0] - 1), (0, 0, 255), 6)
        cv2.putText(kare, "UYARI: YANGIN BELIRTISI", (10, kare.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return kare


# ---------------------------------------------------------------- yayın
class Yayin:
    """Son JPEG karesini tutar; tarayıcıya bağlanan herkes yeni kareyi bekleyip alır."""

    def __init__(self):
        self.kosul = threading.Condition()
        self.jpeg = None
        self.sayac = 0

    def guncelle(self, jpeg):
        with self.kosul:
            self.jpeg = jpeg
            self.sayac += 1
            self.kosul.notify_all()

    def bekle(self, son_sayac):
        with self.kosul:
            self.kosul.wait_for(lambda: self.sayac != son_sayac, timeout=2.0)
            return self.jpeg, self.sayac


def isleyici_olustur(yayin):
    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                # Goruntu ekrani doldurur (oran korunur); cift tiklama tam ekran ac/kapa.
                sayfa = (b"<html><head><title>CorvusAI</title>"
                         b"<meta name='viewport' content='width=device-width,initial-scale=1'>"
                         b"<style>html,body{margin:0;height:100%;background:#000;overflow:hidden}"
                         b"img{display:block;width:100vw;height:100vh;object-fit:contain;cursor:zoom-in}</style></head>"
                         b"<body><img id='g' src='/yayin' title='Tam ekran icin cift tiklayin'>"
                         b"<script>document.getElementById('g').ondblclick=function(){"
                         b"if(document.fullscreenElement){document.exitFullscreen();}"
                         b"else{document.documentElement.requestFullscreen();}};</script>"
                         b"</body></html>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(sayfa)))
                self.end_headers()
                self.wfile.write(sayfa)
                return
            if self.path != "/yayin":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            son = -1
            try:
                while True:
                    jpeg, son = yayin.bekle(son)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n")
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Isleyici


# ---------------------------------------------------------------- kamera
class SonKare:
    """Kamerayi ayri bir is parcaciginda surekli okur, yalnizca EN YENI kareyi tutar.
    Boylece model yavas kaldiginda surucu kuyrugunda eski kareler birikmez (gecikme olmaz).
    cv2.VideoCapture ile ayni read()/release() arayuzunu sunar."""

    def __init__(self, kamera):
        self.kamera = kamera
        self.kosul = threading.Condition()
        self.ok, self.kare = False, None
        self.sayac = 0
        self.okunan = 0
        self.calisiyor = True
        threading.Thread(target=self._dongu, daemon=True).start()

    def _dongu(self):
        while self.calisiyor:
            ok, kare = self.kamera.read()
            with self.kosul:
                self.ok, self.kare = ok, kare
                self.sayac += 1
                self.kosul.notify_all()
            if not ok:
                time.sleep(0.05)

    def read(self):
        with self.kosul:
            self.kosul.wait_for(lambda: self.sayac != self.okunan, timeout=1.0)
            self.okunan = self.sayac
            return self.ok, self.kare

    def release(self):
        self.calisiyor = False
        time.sleep(0.1)
        self.kamera.release()


def kamera_ac(kaynak, genislik, yukseklik, fps):
    hedef = int(kaynak) if kaynak.isdigit() else kaynak
    kamera = cv2.VideoCapture(hedef, cv2.CAP_V4L2)
    kamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    kamera.set(cv2.CAP_PROP_FPS, fps)
    if not kamera.isOpened():
        raise SystemExit(f"Kamera açılamadı: {kaynak}")
    gw = int(kamera.get(cv2.CAP_PROP_FRAME_WIDTH))
    gy = int(kamera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    kamera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"Kamera açıldı: {kaynak} ({gw}x{gy})", flush=True)
    return SonKare(kamera)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dizini", required=True, help="paketin açıldığı klasör (model/ ve artifacts/ içerir)")
    ap.add_argument("--kamera", default="/dev/video0", help="kamera aygıtı, ör. /dev/video2")
    ap.add_argument("--genislik", type=int, default=640)
    ap.add_argument("--yukseklik", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--esik-duman", type=float, default=0.5, help="duman için güven eşiği")
    ap.add_argument("--esik-ates", type=float, default=0.35, help="ateş için güven eşiği")
    ap.add_argument("--pencere", type=int, default=10, help="zamansal doğrulama: son kaç kareye bakılır")
    ap.add_argument("--gerekli", type=int, default=6, help="alarm için pencerede en az kaç karede tespit olmalı")
    ap.add_argument("--rgb", action="store_true", help="modele RGB ver (yalnızca deneme için; doğrusu BGR)")
    ap.add_argument("--yayin-kalite", type=int, default=55,
                    help="tarayıcıya giden JPEG kalitesi (1-100); zayıf Wi-Fi'da düşürün")
    ap.add_argument("--yayin-fps", type=float, default=8.0,
                    help="tarayıcıya saniyede en çok kaç kare gönderilsin (model yine her kareyi işler)")
    args = ap.parse_args()

    oturum = oturum_ac(os.path.expanduser(args.model_dizini))
    giris_adi = oturum.get_inputs()[0].name
    kamera = kamera_ac(args.kamera, args.genislik, args.yukseklik, args.fps)

    yayin = Yayin()
    sunucu = ThreadingHTTPServer(("0.0.0.0", args.port), isleyici_olustur(yayin))
    sunucu.daemon_threads = True
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"Canlı yayın hazır: http://192.168.7.2:{args.port}  (Wi-Fi'dan da kartın IP'si ile)", flush=True)

    esikler = {0: args.esik_duman, 1: args.esik_ates}
    gecmis = deque(maxlen=args.pencere)  # her kare için: tespit var mı (True/False)
    alarm_onceki = False
    fps = 0.0
    onceki = time.perf_counter()
    son_rapor = onceki
    son_yayin = 0.0
    hatali_okuma = 0
    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                hatali_okuma += 1
                if hatali_okuma % 30 == 1:
                    print("Kameradan kare okunamadı, tekrar deneniyor...", flush=True)
                time.sleep(0.05)
                continue
            hatali_okuma = 0

            sonuclar, npu_ms = tespit_et(oturum, giris_adi, kare, esikler, args.rgb)
            gecmis.append(bool(sonuclar))
            teyit = sum(gecmis)
            alarm = teyit >= args.gerekli
            if alarm != alarm_onceki:
                print(">>> ALARM BASLADI" if alarm else ">>> alarm bitti", flush=True)
                alarm_onceki = alarm

            simdi = time.perf_counter()
            anlik = 1.0 / max(simdi - onceki, 1e-6)
            fps = anlik if fps == 0 else 0.9 * fps + 0.1 * anlik
            onceki = simdi

            # Tarayici akisi seyreltilir (zayif Wi-Fi icin); tespit ve teyit her karede yapilir.
            if simdi - son_yayin >= 1.0 / max(args.yayin_fps, 0.1):
                son_yayin = simdi
                ok, jpeg = cv2.imencode(".jpg", ciz(kare, sonuclar, npu_ms, fps, alarm, teyit, args.pencere),
                                        [cv2.IMWRITE_JPEG_QUALITY, args.yayin_kalite])
                if ok:
                    yayin.guncelle(jpeg.tobytes())

            if simdi - son_rapor >= 2.0:
                adlar = ", ".join(f"{SINIF_ADLARI[s[0]]} {s[1]:.2f}" for s in sonuclar) or "-"
                print(f"FPS {fps:5.1f} | NPU {npu_ms:5.1f} ms | teyit {teyit}/{args.pencere} | "
                      f"alarm: {'EVET' if alarm else 'hayir'} | tespitler: {adlar}", flush=True)
                son_rapor = simdi
    except KeyboardInterrupt:
        print("\nDurduruluyor...")
    finally:
        kamera.release()
        sunucu.shutdown()


if __name__ == "__main__":
    main()
