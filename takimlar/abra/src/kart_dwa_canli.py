#!/usr/bin/env python3
"""T3 Gemstone O1 üzerinde canlı kamera ve yön önerisi panelini başlatır.

Varsayılan kamera /dev/video2 üzerinden 960x600 YUYV görüntü sağlar.
Web paneli http://<kart-ip>:8095 adresinde açılır. --hdmi seçeneği
monitör çıkışını etkinleştirir.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.dont_write_bytecode = True   # sudo ile calisinca root'a ait __pycache__ olusmasin
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dwa_harita import DwaAyarlar, DwaYerelPlanlayici  # noqa: E402
from gorsel import YERLESIMLER, pano_ciz, sicaklik_rengi  # noqa: E402
from hat import Hat, HdmiEkran, ImuKaynagi, Slot, VideoKaydedici, kamera_ac  # noqa: E402
from model_kart import KartAbraModel, model_dizini_bul  # noqa: E402


class CanliKayit:
    """Web'den baslatilan MP4 (cizim thread'i) + CSV (plan thread'i) kaydi."""

    def __init__(self, out_dir: Path, boyut: tuple[int, int]):
        self.out_dir = out_dir
        self.boyut = boyut
        self._lock = threading.Lock()
        self.video: VideoKaydedici | None = None
        self.cf = None
        self.cw = None
        self.video_path: Path | None = None
        self.csv_path: Path | None = None
        self.satir = 0

    @property
    def active(self) -> bool:
        return self.video is not None

    @property
    def frames(self) -> int:
        v = self.video
        return v.benzersiz if v is not None else 0

    def start(self, fps: float) -> str:
        with self._lock:
            if self.video is not None:
                return self.video_path.name
            ts = time.strftime("%Y%m%d_%H%M%S")
            self.video_path = self.out_dir / f"canli_dwa_{ts}.mp4"
            self.csv_path = self.out_dir / f"canli_telemetri_{ts}.csv"
            self.cf = self.csv_path.open("w", newline="", encoding="utf-8")
            self.cw = None
            self.satir = 0
            self.video = VideoKaydedici(self.video_path, max(3.0, min(fps, 15.0)), self.boyut)
            return self.video_path.name

    def kare(self, pano: np.ndarray, t: float):
        v = self.video
        if v is not None:
            v.ekle(pano, t)

    def satir_yaz(self, row: dict):
        with self._lock:
            if self.cf is None:
                return
            if self.cw is None:
                self.cw = csv.DictWriter(self.cf, fieldnames=list(row.keys()))
                self.cw.writeheader()
            self.cw.writerow(row)
            self.satir += 1

    def stop(self) -> dict:
        with self._lock:
            v, self.video = self.video, None
            cf, self.cf = self.cf, None
        if v is None:
            return {"active": False}
        v.kapat()
        if cf is not None:
            cf.close()
        uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
        if uid and gid:
            for p in (self.video_path, self.csv_path):
                if p and p.exists():
                    os.chown(p, int(uid), int(gid))
        return {"active": False, "video": self.video_path.name, "csv": self.csv_path.name,
                "frames": v.benzersiz, "kararlar": self.satir}


HTML_PAGE = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ABRA - Gemstone O1 Canli 2B Harita &amp; DWA</title>
<style>
  body { margin:0; background:#0f1116; color:#e6edf7; font-family:system-ui,-apple-system,sans-serif; }
  .bar { display:flex; flex-wrap:wrap; align-items:center; gap:8px; padding:10px 14px; background:#181b24; border-bottom:1px solid #2b3242; }
  .title { font-weight:700; color:#5eead4; margin-right:10px; }
  button { background:#262d3d; color:#e6edf7; border:1px solid #3c465d; border-radius:6px; padding:6px 11px; cursor:pointer; font-size:13px; }
  button:hover { background:#343e54; }
  button.on { background:#0f766e; border-color:#2dd4bf; color:#fff; }
  button.rec { background:#b91c1c; border-color:#f87171; color:#fff; }
  .sep { width:1px; height:22px; background:#333b4d; margin:0 4px; }
  .stat { margin-left:auto; font-size:13px; color:#9fb0c9; font-variant-numeric:tabular-nums; }
  .wrap { display:flex; justify-content:center; padding:8px; }
  img { width:100%; max-width:1360px; height:auto; border:1px solid #2a3140; border-radius:6px; background:#000; }
</style>
</head>
<body>
<div class="bar">
  <span class="title">ABRA · Gemstone O1 Canli DWA</span>
  <button onclick="cmd('hedef', 0.6)">← Hedef Sol</button>
  <button onclick="cmd('hedef', 0.0)">↑ Hedef Duz</button>
  <button onclick="cmd('hedef', -0.6)">→ Hedef Sag</button>
  <div class="sep"></div>
  <button id="bView" onclick="cmd('toggle_depth', 1)">Seg / Derinlik</button>
  <button onclick="cmd('next_alpha', 1)">Opaklik</button>
  <button onclick="cmd('reset_map', 1)">Haritayi Sifirla</button>
  <div class="sep"></div>
  <button id="bRec" onclick="toggleRec()">● Kayit Baslat</button>
  <span class="stat" id="st">Baglaniyor...</span>
</div>
<div class="wrap"><img src="/stream.mjpg" alt="Canli DWA Akisi"></div>
<script>
let recOn = false;
async function cmd(k, v) {
  await fetch(`/api/cmd?${encodeURIComponent(k)}=${encodeURIComponent(v)}`);
  refresh();
}
async function toggleRec() {
  await cmd('rec', recOn ? 'stop' : 'start');
}
async function refresh() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    recOn = !!s.rec_active;
    const b = document.getElementById('bRec');
    b.className = recOn ? 'rec' : '';
    b.textContent = recOn ? `■ Kaydi Durdur (${s.rec_frames} kare)` : '● Kayit Baslat';
    document.getElementById('bView').className = s.show_depth ? 'on' : '';
    document.getElementById('st').textContent =
      `${s.eylem} | Karar: ${s.plan_fps} FPS | Goruntu: ${s.live_fps} FPS | TIDL: ${s.model_ms} ms | DWA: ${s.dwa_ms} ms | IMU: ${s.egim}° | Isi: ${s.temp_c}°C | CPU: ${s.cpu_pct}%`;
  } catch (e) {}
}
setInterval(refresh, 700);
refresh();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="Gemstone O1 Canli Kamera + IMU + TIDL + 2B Harita & DWA (hizli)")
    ap.add_argument("--dev", default="/dev/video2", help="Kamera aygiti")
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=600)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--port", type=int, default=8095, help="Web yayin portu")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--yerlesim", choices=sorted(YERLESIMLER), default="kompakt")
    ap.add_argument("--jpeg-kalite", type=int, default=78)
    ap.add_argument("--kaydet", action="store_true", help="Baslangicta otomatik MP4+CSV kaydini ac")
    ap.add_argument("--kayit-dir", type=Path, default=SCRIPT_DIR / "kayitlar", help="Canli MP4+CSV kayit klasoru")
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine CPU kullan")
    ap.add_argument("--hdmi", action="store_true",
                    help="Paneli HDMI monitore de bas (kmssink, masaustu gerekmez; demo icin)")
    args = ap.parse_args()

    print("=== GEMSTONE O1 CANLI DWA (HIZLI) BASLATILIYOR ===", flush=True)
    model = KartAbraModel(model_dizini_bul(args.model_dir), force_cpu=args.cpu)
    print(f"Model saglayici : {model.provider} ({model.w}x{model.h}) | {model.model_dir}", flush=True)

    cap, ilk = kamera_ac(args.dev, args.w, args.h, args.fps)
    if cap is None:
        sys.exit(f"Kamera acilamadi ({args.dev}). Panelde acik kamera varsa once Durdur'a basin.")
    print(f"Kamera acildi   : {args.dev} | {ilk.shape[1]}x{ilk.shape[0]} @ {cap.get(cv2.CAP_PROP_FPS):.1f} FPS", flush=True)

    imu = ImuKaynagi()
    print(f"IMU kaynagi     : {imu.ad}", flush=True)

    yer = YERLESIMLER[args.yerlesim]
    planlayici = DwaYerelPlanlayici(DwaAyarlar())
    prov = "TIDL-C7x" if model.tidl else "ARM-CPU"
    imu_yok = None if imu.var else "IMU yok"

    state_lock = threading.Lock()
    cfg = {"show_depth": False, "alpha_idx": 0}
    alphas = [0.55, 0.75, 1.0, 0.0]
    metrics = {
        "cam_fps": 0.0, "plan_fps": 0.0, "live_fps": 0.0, "model_ms": 0.0, "dwa_ms": 0.0,
        "eylem": "-", "egim": 0.0, "temp_c": 0.0, "cpu_pct": 0.0,
        "rec_active": False, "rec_frames": 0, "rec_file": None, "show_depth": False,
    }
    args.kayit_dir.mkdir(parents=True, exist_ok=True)
    kayit = CanliKayit(args.kayit_dir, (yer.W, yer.H))
    jpg_slot = Slot()

    def plan_sonrasi(ps):
        k = ps.karar
        if kayit.active:
            kayit.satir_yaz({
                "zaman": round(time.time(), 3),
                "pre_ms": round(ps.pre_ms, 2),
                "model_ms": round(ps.model_ms, 2),
                "dwa_ms": round(k.sure_ms, 2),
                "karar_fps": ps.fps["plan"],
                "cizim_fps": ps.fps["cizim"],
                "cam_fps": ps.fps["kamera"],
                "eylem": k.eylem.value,
                "dugum": k.dugum,
                "hiz_ms": round(k.hiz, 3),
                "omega_rads": round(k.omega, 3),
                "aciklik_m": round(k.min_aciklik, 3),
                "yol_m": round(k.yol_uzunlugu, 3),
                "egim_deg": round(ps.egim, 2),
                "yaw_rads": round(ps.yaw_rate, 4),
                "imu_fark_ms": ps.imu["fark_ms"] if ps.imu else -1,
                "max_temp_c": ps.hw["max_temp_c"],
                "cpu_pct": ps.hw["cpu_pct"],
                "ram_used_mb": ps.hw["ram_used_mb"],
                "fan_rpm": ps.hw["fan_rpm"],
            })

    def ciz(ps):
        with state_lock:
            show_depth = cfg["show_depth"]
            alpha = alphas[cfg["alpha_idx"]]
        f = ps.fps
        hw = ps.hw
        k = ps.karar
        rec_tag = "  |  [KAYIT ACIK]" if kayit.active else ""
        ust = (f"GEMSTONE O1 CANLI [{prov}]  |  Cam:{f['kamera']:.0f}  Karar:{f['plan']:.1f}  Goruntu:{f['cizim']:.1f} FPS  |  "
               f"Pre:{ps.pre_ms:.0f}ms  Model:{ps.model_ms:.0f}ms  DWA:{k.sure_ms:.0f}ms{rec_tag}")
        alt = (f"DONANIM  |  SoC Isi: max {hw['max_temp_c']:.1f} C "
               f"(m0:{hw['main0_c']:.1f} / m1:{hw['main1_c']:.1f} / m2:{hw['main2_c']:.1f} C)  |  "
               f"CPU: {hw['cpu_pct']:.0f}%  |  RAM: {hw['ram_used_mb']:.0f}/{hw['ram_total_mb']:.0f} MB  |  "
               f"CMA: {hw['cma_used_mb']:.0f} MB  |  Fan: {hw['fan_rpm']} RPM")
        return pano_ciz(yer, ps.bgr, ps.small, ps.cls, ps.depth, k, planlayici, model,
                        ps.egim, ps.imu, ps.yaw_rate, ps.hedef_yon, ust, alt, sicaklik_rengi(hw["max_temp_c"]),
                        alpha=alpha, show_depth=show_depth, kayit_isareti=kayit.active, imu_yok_yazisi=imu_yok)

    def cizim_sonrasi(pano, ps):
        if ekran is not None:
            ekran.goster(pano)
        if kayit.active:
            kayit.kare(pano, ps.t_kare)
        ok_j, enc = cv2.imencode(".jpg", pano, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_kalite])
        if ok_j:
            jpg_slot.put(enc.tobytes())
        with state_lock:
            metrics.update({
                "cam_fps": ps.fps["kamera"],
                "plan_fps": round(ps.fps["plan"], 1),
                "live_fps": round(ps.fps["cizim"], 1),
                "model_ms": round(ps.model_ms, 1),
                "dwa_ms": round(ps.karar.sure_ms, 1),
                "eylem": ps.karar.eylem.value,
                "egim": round(ps.egim, 1),
                "temp_c": round(ps.hw["max_temp_c"], 1),
                "cpu_pct": round(ps.hw["cpu_pct"], 0),
                "rec_active": kayit.active,
                "rec_frames": kayit.frames,
                "rec_file": kayit.video_path.name if kayit.video_path else None,
                "show_depth": cfg["show_depth"],
            })
        if ps.no == 1 or ps.no % 25 == 0:
            print(f"[Canli #{ps.no:4d}] Cam:{ps.fps['kamera']:4.1f} Karar:{ps.fps['plan']:4.1f} "
                  f"Goruntu:{ps.fps['cizim']:4.1f} FPS | Model:{ps.model_ms:5.1f}ms DWA:{ps.karar.sure_ms:4.1f}ms | "
                  f"IMU:{ps.egim:+5.1f}deg | Isi:{ps.hw['max_temp_c']:4.1f}C CPU:{ps.hw['cpu_pct']:3.0f}% | "
                  f"{ps.karar.eylem.value}", flush=True)

    ekran = HdmiEkran() if args.hdmi else None
    hat = Hat(cap, ilk, model, planlayici, imu, plan_sonrasi=plan_sonrasi, ciz=ciz, cizim_sonrasi=cizim_sonrasi,
              kamera_dev=args.dev, kamera_fps=args.fps)
    if args.kaydet:
        kayit.start(fps=8.0)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _json(self, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if u.path == "/api/status":
                with state_lock:
                    self._json(dict(metrics))
                return
            if u.path == "/api/cmd":
                qs = parse_qs(u.query)
                with state_lock:
                    if "hedef" in qs:
                        hat.hedef_yon = float(np.clip(float(qs["hedef"][0]), -1.0, 1.0))
                    if "toggle_depth" in qs:
                        cfg["show_depth"] = not cfg["show_depth"]
                    if "next_alpha" in qs:
                        cfg["alpha_idx"] = (cfg["alpha_idx"] + 1) % len(alphas)
                    if "reset_map" in qs:
                        hat.harita_sifirla = True
                if "rec" in qs:
                    if qs["rec"][0] == "start":
                        fps = max(5.0, round(hat.fps["cizim"].deger) or 8.0)
                        fn = kayit.start(fps=fps)
                        print(f">>> KAYIT BASLADI: {args.kayit_dir / fn} ({fps:.0f} FPS)", flush=True)
                    else:
                        print(f"<<< KAYIT DURDU: {kayit.stop()}", flush=True)
                    with state_lock:
                        metrics["rec_active"] = kayit.active
                        metrics["rec_frames"] = kayit.frames
                self._json({"ok": True})
                return
            if u.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seen = 0
                try:
                    while not hat.stop_ev.is_set():
                        jpg, seen = jpg_slot.get(seen, timeout=1.0)
                        if jpg is None:
                            continue
                        hdr = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        self.wfile.write(hdr + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return
            self.send_error(404)

    hat.baslat()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    srv.daemon_threads = True

    def bekci():
        hat.stop_ev.wait()          # Ctrl+C ya da hat hatasi -> web sunucusunu da kapat
        srv.shutdown()

    def on_sig(*_):
        hat.stop_ev.set()

    threading.Thread(target=bekci, daemon=True).start()
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    print(f"\n>>> CANLI DWA PANELI HAZIR: http://192.168.7.2:{args.port}", flush=True)
    print("    (Durdurmak icin Ctrl+C)\n", flush=True)
    try:
        srv.serve_forever()
    finally:
        hat.durdur()
        if ekran is not None:
            ekran.kapat()
        if kayit.active:
            print(f"Kayit kaydedildi: {kayit.stop()}", flush=True)
        cap.release()
        imu.kapat()
        if hat.hata is not None:
            print(f"UYARI: hat hatayla durdu: {hat.hata!r}", flush=True)
        print("Canli DWA kapatildi.", flush=True)


if __name__ == "__main__":
    main()
