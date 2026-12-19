#!/usr/bin/env python3
"""
T3 Gemstone O1 (IMX477) - Canlı Yayın (MJPEG) ve VS Code Otomatik Önizleme Sunucusu
GStreamer hattını doğrudan `camera-isp-sdk pipeline` çıktısından otomatik alır;
böylece sensör formatı (rggb12), sensor-name (imx477), DCC dosyaları ve FPS her zaman birebir uyuşur.
"""

import argparse
import glob
import json
import os
import pwd
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from http import server
from pathlib import Path
from socketserver import ThreadingMixIn


class FrameBuffer:
    """Son yakalanan JPEG karesini iş parçacığı güvenli biçimde tutar."""
    def __init__(self) -> None:
        self.frame: bytes | None = None
        self.condition = threading.Condition()

    def update(self, jpeg_bytes: bytes) -> None:
        with self.condition:
            self.frame = jpeg_bytes
            self.condition.notify_all()

    def get(self, timeout: float = 5.0) -> bytes | None:
        with self.condition:
            if self.condition.wait(timeout=timeout):
                return self.frame
            return self.frame


def get_target_user() -> tuple[int | None, int | None, Path]:
    """Betik sudo ile çalıştırıldıysa asıl kullanıcının UID, GID ve ev dizinini döndürür."""
    sudo_uid = os.environ.get("SUDO_UID")
    sudo_gid = os.environ.get("SUDO_GID")
    sudo_user = os.environ.get("SUDO_USER")

    if sudo_uid and sudo_gid:
        uid, gid = int(sudo_uid), int(sudo_gid)
        try:
            home = Path(pwd.getpwuid(uid).pw_dir)
        except KeyError:
            home = Path(f"/home/{sudo_user}") if sudo_user else Path.home()
        return uid, gid, home

    return None, None, Path.home()


def fix_ownership(path: Path) -> None:
    """sudo ile çalışırken oluşturulan dosya/klasörlerin sahipliğini kullanıcıya verir."""
    uid, gid, _ = get_target_user()
    if uid is not None and gid is not None:
        try:
            os.chown(path, uid, gid)
        except OSError:
            pass


def ensure_vscode_auto_preview(port: int) -> bool:
    """
    Açık çalışma klasöründeki .vscode/settings.json dosyasına
    ilgili port için 'onAutoForward: openPreview' ayarını ekler.
    """
    vscode_dir = Path.cwd() / ".vscode"
    settings_path = vscode_dir / "settings.json"
    port_key = str(port)

    data: dict = {}
    if settings_path.exists():
        try:
            raw = settings_path.read_text(encoding="utf-8").strip()
            if raw:
                data = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            print("[!] Mevcut .vscode/settings.json okunamadı, otomatik önizleme ayarı atlandı.")
            return False

    ports_attrs = data.setdefault("remote.portsAttributes", {})
    current = ports_attrs.get(port_key, {})

    changed = False
    if current.get("onAutoForward") != "openPreview":
        ports_attrs[port_key] = {
            **current,
            "label": "IMX477 Canlı Yayın",
            "onAutoForward": "openPreview",
        }
        changed = True

    if data.get("remote.autoForwardPorts") is not True:
        data["remote.autoForwardPorts"] = True
        changed = True

    if changed:
        vscode_dir.mkdir(parents=True, exist_ok=True)
        fix_ownership(vscode_dir)
        settings_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        fix_ownership(settings_path)
        print(f"[+] VS Code otomatik önizleme ayarı yazıldı: {settings_path}")
        time.sleep(0.6)
    return True


def detect_video_device(default: str = "/dev/video2") -> str:
    """ticsi2rx yakalama aygıtını otomatik bulur."""
    if Path("/dev/video-imx477-cam0").exists():
        return "/dev/video-imx477-cam0"
    for name_file in sorted(glob.glob("/sys/class/video4linux/video*/name")):
        try:
            name = Path(name_file).read_text(encoding="utf-8", errors="ignore").strip().lower()
            if "ticsi2rx" in name or "j721e-csi2rx" in name:
                return "/dev/" + Path(name_file).parent.name
        except OSError:
            continue
    return default


def detect_subdev(default: str = "/dev/v4l-subdev2") -> str:
    """imx477 alt aygıtını (v4l-subdev) otomatik bulur."""
    if Path("/dev/v4l-imx477-subdev0").exists():
        return "/dev/v4l-imx477-subdev0"
    for name_file in sorted(glob.glob("/sys/class/video4linux/v4l-subdev*/name")):
        try:
            name = Path(name_file).read_text(encoding="utf-8", errors="ignore").strip().lower()
            if "imx477" in name:
                return "/dev/" + Path(name_file).parent.name
        except OSError:
            continue
    return default


def detect_dcc_files() -> tuple[str, str]:
    """IMX477 için DCC ISP ve 2A dosyalarını bulur."""
    viss_candidates = sorted(glob.glob("/opt/imaging/imx477/**/dcc_viss*.bin", recursive=True))
    ae_candidates = sorted(glob.glob("/opt/imaging/imx477/**/dcc_2a*.bin", recursive=True))
    viss = viss_candidates[0] if viss_candidates else "/opt/imaging/imx477/linear/dcc_viss_12b_1920x1080.bin"
    ae = ae_candidates[0] if ae_candidates else "/opt/imaging/imx477/linear/dcc_2a_12b_1920x1080.bin"
    return viss, ae


def run_setup() -> bool:
    print("[*] Kamera topolojisi hazırlanıyor (camera-isp-sdk setup)...")
    res = subprocess.run(["bash", "-c", "source /opt/t3-edgeai-env && camera-isp-sdk setup"])
    return res.returncode == 0


def build_pipeline_from_sdk(sensor: str, quality: int) -> str | None:
    """
    camera-isp-sdk'nın sensör için ürettiği çalışan GStreamer hattını çeker,
    tek kare (num-buffers) sınırını kaldırıp sonunu 'jpegenc ! fdsink fd=1' yapar.
    """
    cmd = f"source /opt/t3-edgeai-env && camera-isp-sdk pipeline {sensor} --sink jpeg --output /tmp/_stream_probe.jpg"
    res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    output = (res.stdout or "") + "\n" + (res.stderr or "")

    # Çok satırlı (\ ile bölünmüş) çıktıları tek satıra birleştir
    joined = re.sub(r"\\\s*\n\s*", " ", output)

    raw_pipeline = None
    for line in joined.splitlines():
        line = line.strip()
        if "gst-launch-1.0" in line and "v4l2src" in line:
            idx = line.index("gst-launch-1.0")
            raw_pipeline = line[idx + len("gst-launch-1.0"):].strip()
            break

    if not raw_pipeline:
        return None

    # Başlangıçtaki -v / -e / -q gibi gst-launch bayraklarını temizle
    raw_pipeline = re.sub(r"^(?:-[a-zA-Z]+\s+)+", "", raw_pipeline).strip()

    # Sürekli akış için num-buffers=... parametresini kaldır
    raw_pipeline = re.sub(r"\bnum-buffers=\d+\s*", "", raw_pipeline)

    # jpegenc veya filesink kısmından sonrasını canlı akış sink'i ile değiştir
    if "jpegenc" in raw_pipeline:
        prefix = raw_pipeline.split("jpegenc")[0].rstrip(" !\t")
        return f"{prefix} ! jpegenc quality={quality} ! fdsink fd=1"

    if "filesink" in raw_pipeline:
        parts = [p.strip() for p in raw_pipeline.split("!")]
        # filesink (ve varsa önündeki multifilesink/encode) öncesi
        cleaned = [p for p in parts if not p.startswith("filesink")]
        if cleaned and "jpegenc" not in cleaned[-1]:
            cleaned.append(f"jpegenc quality={quality}")
        cleaned.append("fdsink fd=1")
        return " ! ".join(cleaned)

    return None


def build_fallback_pipeline(
    video_dev: str,
    subdev: str,
    dcc_viss: str,
    dcc_2a: str,
    width: int,
    height: int,
    quality: int,
) -> str:
    """SDK çıktısı okunamazsa IMX477 SRGGB12_1X12 için doğrudan uyumlu yedek hattı oluşturur."""
    return (
        f"v4l2src device={video_dev} io-mode=dmabuf-import ! "
        f"video/x-bayer, width={width}, height={height}, format=rggb12 ! "
        f"tiovxisp sink_0::device={subdev} sensor-name=imx477 "
        f"dcc-isp-file={dcc_viss} sink_0::dcc-2a-file={dcc_2a} format-msb=11 ! "
        f"video/x-raw, format=NV12, width={width}, height={height} ! "
        f"jpegenc quality={quality} ! "
        f"fdsink fd=1"
    )


def start_gstreamer_reader(
    frame_buffer: FrameBuffer,
    stop_event: threading.Event,
    gst_pipeline: str,
) -> subprocess.Popen:
    """Verilen GStreamer hattını başlatır ve JPEG karelerini arka planda okur."""
    cmd = f"source /opt/t3-edgeai-env && exec gst-launch-1.0 -q {gst_pipeline}"
    print(f"[*] GStreamer hattı başlatılıyor:\n    {gst_pipeline}")

    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )

    def reader_loop() -> None:
        buf = bytearray()
        stdout = proc.stdout
        assert stdout is not None
        while not stop_event.is_set():
            chunk = stdout.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                start = buf.find(b"\xff\xd8")
                if start == -1:
                    buf.clear()
                    break
                if start > 0:
                    del buf[:start]
                end = buf.find(b"\xff\xd9", 2)
                if end == -1:
                    break
                jpeg = bytes(buf[: end + 2])
                del buf[: end + 2]
                frame_buffer.update(jpeg)

    thread = threading.Thread(target=reader_loop, daemon=True)
    thread.start()
    return proc


HTML_PAGE = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <title>T3 Gemstone O1 - Canlı Kamera</title>
  <style>
    body { margin: 0; background: #121212; color: #f0f0f0; font-family: system-ui, sans-serif;
           display: flex; flex-direction: column; align-items: center; padding: 14px; }
    .bar { display: flex; gap: 12px; align-items: center; margin-bottom: 12px; }
    button { background: #2563eb; color: #fff; border: none; padding: 8px 16px;
             border-radius: 6px; font-size: 14px; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    #status { font-size: 13px; color: #9ca3af; }
    img { max-width: 100%; max-height: 85vh; border: 1px solid #2e2e2e; border-radius: 6px; background: #000; }
  </style>
</head>
<body>
  <div class="bar">
    <strong>IMX477 Canlı Yayın</strong>
    <button onclick="snap()">Fotoğraf Çek (images/)</button>
    <span id="status">Hazır</span>
  </div>
  <img src="/stream" alt="Canlı Yayın" />
  <script>
    async function snap() {
      const st = document.getElementById('status');
      st.textContent = 'Kaydediliyor...';
      try {
        const res = await fetch('/snapshot', { method: 'POST' });
        const text = await res.text();
        st.textContent = res.ok ? 'Kaydedildi: ' + text : 'Hata: ' + text;
      } catch (e) {
        st.textContent = 'Bağlantı hatası';
      }
    }
  </script>
</body>
</html>
"""


class ThreadedHTTPServer(ThreadingMixIn, server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(frame_buffer: FrameBuffer, out_dir: Path):
    class StreamHandler(server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while True:
                        frame = frame_buffer.get(timeout=5.0)
                        if not frame:
                            continue
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/snapshot":
                frame = frame_buffer.frame
                if not frame:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"Henuz kare yok")
                    return
                out_dir.mkdir(parents=True, exist_ok=True)
                fix_ownership(out_dir)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                out_path = (out_dir / f"snap_{ts}.jpg").resolve()
                out_path.write_bytes(frame)
                fix_ownership(out_path)
                print(f"[+] Anlık fotoğraf kaydedildi: {out_path}")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(out_path.name.encode("utf-8"))
            else:
                self.send_error(404)

    return StreamHandler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T3 Gemstone O1 IMX477 canlı MJPEG yayın ve VS Code otomatik önizleme sunucusu."
    )
    parser.add_argument("--port", type=int, default=8080, help="HTTP portu (varsayılan: 8080)")
    parser.add_argument("--sensor", default="imx477", help="Sensör adı (varsayılan: imx477)")
    parser.add_argument("--width", type=int, default=1920, help="Yedek hat genişliği (varsayılan: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Yedek hat yüksekliği (varsayılan: 1080)")
    parser.add_argument("--quality", type=int, default=85, help="JPEG kalitesi 1-100 (varsayılan: 85)")
    parser.add_argument("--device", default=None, help="Video aygıtı (yalnızca yedek hatta kullanılır)")
    parser.add_argument("--subdev", default=None, help="IMX477 subdev (yalnızca yedek hatta kullanılır)")
    parser.add_argument("-d", "--dir", default="images", help="Snapshot klasörü (varsayılan: images)")
    parser.add_argument("--setup", action="store_true", help="Önce camera-isp-sdk setup çalıştırır")
    parser.add_argument("--no-auto-open", action="store_true", help="VS Code otomatik önizleme ayarını yazma")
    args = parser.parse_args()

    if args.setup and not run_setup():
        print("[!] camera-isp-sdk setup başarısız oldu.", file=sys.stderr)
        sys.exit(1)

    if not args.no_auto_open:
        ensure_vscode_auto_preview(args.port)

    gst_pipeline = build_pipeline_from_sdk(args.sensor, args.quality)
    if gst_pipeline:
        print("[+] GStreamer hattı camera-isp-sdk üzerinden otomatik alındı.")
    else:
        print("[!] camera-isp-sdk çıktısı ayrıştırılamadı, IMX477 (rggb12) yedek hattı kullanılıyor.")
        video_dev = args.device or detect_video_device()
        subdev = args.subdev or detect_subdev()
        dcc_viss, dcc_2a = detect_dcc_files()
        gst_pipeline = build_fallback_pipeline(
            video_dev, subdev, dcc_viss, dcc_2a, args.width, args.height, args.quality
        )

    frame_buffer = FrameBuffer()
    stop_event = threading.Event()
    gst_proc = start_gstreamer_reader(frame_buffer, stop_event, gst_pipeline)

    httpd = ThreadedHTTPServer(("0.0.0.0", args.port), make_handler(frame_buffer, Path(args.dir)))

    def shutdown_handler(signum, frame) -> None:
        print("\n[*] Yayın kapatılıyor...")
        stop_event.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    print(f"[+] Canlı yayın hazır: http://localhost:{args.port} (veya http://192.168.7.2:{args.port})")
    print("    -> VS Code Simple Browser sekmesi otomatik açılmazsa yukarıdaki linke Ctrl+Click yapın.")
    print("    -> Durdurmak için: Ctrl+C")

    try:
        httpd.serve_forever()
    finally:
        stop_event.set()
        if gst_proc.poll() is None:
            gst_proc.terminate()
            try:
                gst_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                gst_proc.kill()
        httpd.server_close()
        print("[*] Kamera serbest bırakıldı.")


if __name__ == "__main__":
    main()
