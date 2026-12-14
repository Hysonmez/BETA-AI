import glob
import os
import platform
import re
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None


def _tune_v4l2_uvc(dev_path):
    if platform.system() != "Linux" or fcntl is None or not dev_path or not Path(dev_path).exists():
        return
    VIDIOC_S_CTRL = 0xC008561C
    VIDIOC_QUERYCTRL = 0xC0445624

    def set_ctrl(fd, cid, val):
        buf = bytearray(8)
        struct.pack_into("Ii", buf, 0, cid, int(val))
        fcntl.ioctl(fd, VIDIOC_S_CTRL, buf)

    def reset_to_default(fd, cid):
        # struct v4l2_queryctrl (68 bytes): id(I), type(I), name(32s), min(i), max(i), step(i), default_value(i), flags(I), reserved(2I)
        qbuf = bytearray(68)
        struct.pack_into("I", qbuf, 0, cid)
        fcntl.ioctl(fd, VIDIOC_QUERYCTRL, qbuf)
        default_val = struct.unpack_from("i", qbuf, 52)[0]
        set_ctrl(fd, cid, default_val)

    try:
        fd = os.open(str(dev_path), os.O_RDWR)
    except OSError:
        return
    try:
        # 1) Once onceki oturumlardan kalmis bozuk UVC renk/kontrast/parlaklik kayitlarini fabrika varsayilanina sifirla
        for cid in (
            0x00980900,  # V4L2_CID_BRIGHTNESS
            0x00980901,  # V4L2_CID_CONTRAST
            0x00980902,  # V4L2_CID_SATURATION
            0x00980903,  # V4L2_CID_HUE
            0x00980910,  # V4L2_CID_GAMMA
            0x00980913,  # V4L2_CID_GAIN
            0x0098091B,  # V4L2_CID_SHARPNESS
        ):
            try:
                reset_to_default(fd, cid)
            except OSError:
                pass
        # 2) Otomatik pozlama (Aperture Priority=3), 30 FPS kilidi, otomatik beyaz dengesi, 50Hz (TR) ve backlight=0 (siyah zemini yikamamak icin)
        for cid, val in (
            (0x009A0901, 3),  # V4L2_CID_EXPOSURE_AUTO = Aperture Priority
            (0x009A0903, 0),  # V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0 (30 FPS koru)
            (0x0098090C, 1),  # V4L2_CID_AUTO_WHITE_BALANCE = 1
            (0x00980918, 1),  # V4L2_CID_POWER_LINE_FREQUENCY = 1 (50 Hz)
            (0x0098091C, 0),  # V4L2_CID_BACKLIGHT_COMPENSATION = 0
        ):
            try:
                set_ctrl(fd, cid, val)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _v4l2_device_index(cand):
    if isinstance(cand, int):
        return cand, f"/dev/video{cand}"
    s = str(cand)
    if s.startswith("/dev/"):
        real_dev = os.path.realpath(s)
        base = os.path.basename(real_dev)
        if base.startswith("video") and base[len("video"):].isdigit():
            return int(base[len("video"):]), real_dev
        return None, real_dev
    return None, None


def _decode_fourcc(fourcc_val):
    try:
        iv = int(round(float(fourcc_val)))
        if iv <= 0:
            return "AUTO"
        chars = [chr((iv >> (8 * i)) & 0xFF) for i in range(4)]
        txt = "".join(c if 32 <= ord(c) < 127 else "?" for c in chars).strip()
        return txt or "AUTO"
    except Exception:
        return "AUTO"


def _detect_ov5647_csi():
    if platform.system() != "Linux" or not shutil.which("media-ctl") or not shutil.which("v4l2-ctl"):
        return None
    for media_dev in sorted(glob.glob("/dev/media[0-9]*")):
        try:
            out = subprocess.check_output(["media-ctl", "-d", media_dev, "-p"], text=True, stderr=subprocess.DEVNULL, timeout=2)
        except Exception:
            continue
        m_ent = re.search(r"entity \d+:\s+(ov5647\s+[\w-]+)", out)
        if not m_ent:
            continue
        sensor_ent = m_ent.group(1).strip()
        m_sub = re.search(rf"{re.escape(sensor_ent)}.*?device node name\s+(/dev/v4l-subdev\d+)", out, re.S)
        subdev = m_sub.group(1) if m_sub else "/dev/v4l-subdev2"
        m_vid = re.search(r"ticsi2rx context 0.*?device node name\s+(/dev/video\d+)", out, re.S)
        video_dev = m_vid.group(1) if m_vid else "/dev/video2"
        return {"media": media_dev, "sensor": sensor_ent, "subdev": subdev, "video": video_dev}
    return None


class Ov5647CsiCapture:
    """Native T3 Gemstone O1 CSI0 OV5647 (RPi Cam v1.3) RAW10 capture + NEON-fast fused LUT ISP (AE/AWB/Gamma)."""

    _RAW10_LUT = np.array(
        [min(255, max(0, (i - 16) * 255 // 1007)) for i in range(1024)],
        dtype=np.uint8,
    )
    _GAMMA_F = np.array([((i / 255.0) ** (1.0 / 1.95)) * 255.0 for i in range(256)], dtype=np.float32)

    def __init__(self, info, width=1296, height=972):
        self._info = info
        self._w = int(width)
        self._h = int(height)
        self._cap = None
        self._subdev_fd = -1
        self._opened = False
        self._exp = 650
        self._gain = 96
        self._wb_gain = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self._combined_lut = self._build_combined_lut(self._wb_gain)
        self._frame_cnt = 0
        self._configure_pipeline()

    @classmethod
    def _build_combined_lut(cls, wb_gain):
        # Single 3-channel (256, 1, 3) uint8 LUT combining linear AWB + gamma 1.95 for 1-pass NEON cv2.LUT
        idx = np.arange(256, dtype=np.float32)[:, None]
        scaled = np.clip(idx * wb_gain[None, :], 0.0, 255.0)
        lut = np.clip(((scaled / 255.0) ** (1.0 / 1.95)) * 255.0, 0.0, 255.0).astype(np.uint8)
        return lut.reshape(256, 1, 3)

    def _configure_pipeline(self):
        media = self._info["media"]
        sensor = self._info["sensor"]
        video = self._info["video"]
        fmt = f"SBGGR10_1X10/{self._w}x{self._h} field:none"
        cmds = [
            ["media-ctl", "-d", media, "-V", f'"{sensor}":0 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"cdns_csi2rx.30101000.csi-bridge":0 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"cdns_csi2rx.30101000.csi-bridge":1 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"30102000.ticsi2rx":0 [fmt:{fmt}]'],
            ["media-ctl", "-d", media, "-V", f'"30102000.ticsi2rx":1 [fmt:{fmt}]'],
            ["v4l2-ctl", "-d", video, f"--set-fmt-video=width={self._w},height={self._h},pixelformat=BG10"],
        ]
        for cmd in cmds:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
        subdev = self._info.get("subdev")
        if subdev and fcntl is not None and Path(subdev).exists():
            try:
                self._subdev_fd = os.open(subdev, os.O_RDWR)
            except OSError:
                self._subdev_fd = -1
        self._apply_exposure(self._exp, self._gain)
        idx, _ = _v4l2_device_index(video)
        cap = cv2.VideoCapture(idx if idx is not None else video, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"BG10"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._h)
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            self._cap = cap
            self._opened = True

    def _apply_exposure(self, exp, gain):
        if self._subdev_fd >= 0 and fcntl is not None:
            VIDIOC_S_CTRL = 0xC008561C
            for cid, val in ((0x00980911, int(exp)), (0x009E0903, int(gain))):
                try:
                    buf = bytearray(8)
                    struct.pack_into("Ii", buf, 0, cid, val)
                    fcntl.ioctl(self._subdev_fd, VIDIOC_S_CTRL, buf)
                except OSError:
                    pass
            return
        subdev = self._info.get("subdev")
        if not subdev:
            return
        try:
            subprocess.run(
                ["v4l2-ctl", "-d", subdev, f"--set-ctrl=exposure={int(exp)},analogue_gain={int(gain)}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1,
            )
        except Exception:
            pass

    def isOpened(self):
        return bool(self._opened and self._cap is not None and self._cap.isOpened())

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._w)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._h)
        if prop_id == cv2.CAP_PROP_FPS:
            return 25.0
        if prop_id == cv2.CAP_PROP_FOURCC:
            return float(cv2.VideoWriter_fourcc(*"BG10"))
        return self._cap.get(prop_id) if self._cap is not None else 0.0

    def read(self):
        if not self.isOpened():
            return False, None
        ok, raw_buf = self._cap.read()
        if not ok or raw_buf is None:
            return False, None
        expected = self._w * self._h * 2
        if raw_buf.nbytes < expected:
            return False, None
        f16 = raw_buf.view(np.uint16).reshape(-1)[: self._w * self._h].reshape(self._h, self._w)
        # Fast C++ NEON uint16 -> uint8 BLC (16) + 10-bit scale (~7ms vs 27ms numpy LUT)
        f8 = cv2.convertScaleAbs(f16, alpha=0.253, beta=-4.0)
        # OpenCV naming is inverted vs V4L2 SBGGR -> COLOR_BayerRG2BGR gives true BGR (no R/B swap)
        bgr = cv2.cvtColor(f8, cv2.COLOR_BayerRG2BGR)
        self._frame_cnt += 1

        # Smooth AE & AWB every 8 frames on a tiny thumbnail (<0.1ms) + zero-fork ioctl
        if self._frame_cnt % 8 == 1:
            thumb = bgr[::16, ::16]
            mean_bgr = thumb.reshape(-1, 3).mean(axis=0).astype(np.float32) + 1e-4
            target_g = float(mean_bgr.mean())
            inst_wb = np.clip(target_g / mean_bgr, 0.72, 1.85)
            self._wb_gain = 0.75 * self._wb_gain + 0.25 * inst_wb
            self._combined_lut = self._build_combined_lut(self._wb_gain)
            luma = float(mean_bgr.mean())
            if luma < 44.0 or luma > 88.0:
                ratio = max(0.65, min(1.55, 62.0 / max(luma, 6.0)))
                new_exp = int(max(40, min(960, round(self._exp * ratio))))
                new_gain = self._gain
                if new_exp >= 940 and luma < 44.0:
                    new_gain = int(min(512, max(16, round(self._gain * min(1.4, ratio)))))
                elif new_exp <= 180 and self._gain > 32:
                    new_gain = int(max(32, round(self._gain * 0.8)))
                if abs(new_exp - self._exp) >= 12 or abs(new_gain - self._gain) >= 8:
                    self._exp, self._gain = new_exp, new_gain
                    self._apply_exposure(self._exp, self._gain)

        # Single-pass NEON C++ LUT for AWB + Gamma (~1.2ms instead of 95ms float32)
        return True, cv2.LUT(bgr, self._combined_lut)

    def release(self):
        self._opened = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._subdev_fd >= 0:
            try:
                os.close(self._subdev_fd)
            except OSError:
                pass
            self._subdev_fd = -1


def open_video_source(source, cam_width=1280, cam_height=720, cam_fourcc="auto"):
    src_str = str(source).strip()
    video_exts = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}
    if src_str.lower().startswith(("http://", "https://", "rtsp://")):
        cap = cv2.VideoCapture(src_str)
        if cap.isOpened():
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(5):
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    h, w = test_frame.shape[:2]
                    print(f"Ag kamerasi hazir: {src_str} ({w}x{h})")
                    return cap, src_str
                time.sleep(0.05)
            cap.release()
        return None, src_str
    if src_str.lower() in ("ov5647", "csi", "csi0"):
        info = _detect_ov5647_csi()
        if info is not None:
            csi_cap = Ov5647CsiCapture(info, width=1296, height=972)
            if csi_cap.isOpened():
                print(f"CSI OV5647 kamera hazir: {info['video']} (1296x972 BG10 + AE/AWB/Gamma)")
                return csi_cap, f"ov5647:{info['video']}"
        return None, src_str
    if src_str.lower() != "auto":
        src_path = Path(src_str)
        if src_path.is_file():
            cap = cv2.VideoCapture(src_str)
            if cap.isOpened():
                return cap, src_str
            return None, src_str
        if src_path.suffix.lower() in video_exts:
            return None, src_str

    if src_str.lower() == "auto" and not glob.glob("/dev/v4l/by-id/*") and not Path("/dev/video-usb-cam0").exists():
        info = _detect_ov5647_csi()
        if info is not None:
            csi_cap = Ov5647CsiCapture(info, width=1296, height=972)
            if csi_cap.isOpened():
                print(f"CSI OV5647 kamera hazir: {info['video']} (1296x972 BG10 + AE/AWB/Gamma)")
                return csi_cap, f"ov5647:{info['video']}"

    raw_candidates = []
    if src_str.lower() in ("ov5647", "csi", "csi0"):
        info = _detect_ov5647_csi()
        if info is not None:
            csi_cap = Ov5647CsiCapture(info, width=1296, height=972)
            if csi_cap.isOpened():
                print(f"CSI OV5647 kamera hazir: {info['video']} (1296x972 BG10 + AE/AWB/Gamma)")
                return csi_cap, f"ov5647:{info['video']}"
        return None, src_str
    if src_str.lower() != "auto":
        raw_candidates.append(int(src_str) if src_str.isdigit() else src_str)

    raw_candidates.extend(["/dev/video-usb-cam0", "/dev/video-usb-cam1"])
    raw_candidates.extend(sorted(glob.glob("/dev/v4l/by-id/*video-index0")))
    raw_candidates.extend(sorted(glob.glob("/dev/v4l/by-id/*")))
    dev_videos = sorted(
        glob.glob("/dev/video[0-9]*"),
        key=lambda p: int(p[len("/dev/video"):]) if p[len("/dev/video"):].isdigit() else 999,
    )
    raw_candidates.extend(dev_videos)
    raw_candidates.extend([0, 1, 2])

    candidates = []
    seen = set()
    for item in raw_candidates:
        key = str(item)
        if key not in seen:
            seen.add(key)
            candidates.append(item)

    for cand in candidates:
        if isinstance(cand, str) and cand.startswith("/dev/") and not Path(cand).exists():
            continue
        cap = None
        try:
            v4l2_idx, real_dev = _v4l2_device_index(cand)
            if hasattr(cv2, "CAP_V4L2") and v4l2_idx is not None:
                cap = cv2.VideoCapture(v4l2_idx, cv2.CAP_V4L2)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(cand)
            if not cap.isOpened():
                cap.release()
                continue
            req_w = max(160, int(cam_width))
            req_h = max(120, int(cam_height))
            fourcc_str = str(cam_fourcc or "auto").strip().upper()
            if fourcc_str in ("", "AUTO"):
                fourcc_str = "YUYV" if (req_w <= 640 and req_h <= 480) else "MJPG"
            if len(fourcc_str) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            if len(fourcc_str) == 4 and _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC)) != fourcc_str:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
                cap.set(cv2.CAP_PROP_FPS, 30)
            _tune_v4l2_uvc(real_dev)
            for _ in range(4):
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or test_frame.shape[1])
                    act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or test_frame.shape[0])
                    act_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    act_fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
                    print(f"V4L2 kamera hazir: {cand} ({act_w}x{act_h} @ {act_fps:.0f}fps, {act_fourcc})")
                    return cap, str(cand)
                time.sleep(0.02)
            cap.release()
        except Exception:
            if cap is not None:
                cap.release()

    if src_str.lower() == "auto":
        info = _detect_ov5647_csi()
        if info is not None:
            csi_cap = Ov5647CsiCapture(info, width=1296, height=972)
            if csi_cap.isOpened():
                print(f"CSI OV5647 kamera hazir: {info['video']} (1296x972 BG10 + AE/AWB/Gamma)")
                return csi_cap, f"ov5647:{info['video']}"
    return None, src_str


class LatestCameraReader:
    def __init__(self, cap, reopen_source=None, cam_width=1280, cam_height=720, cam_fourcc="auto"):
        self._cap = cap
        self._reopen_source = reopen_source
        self._cam_width = int(cam_width)
        self._cam_height = int(cam_height)
        self._cam_fourcc = cam_fourcc
        self._cap_lock = threading.Lock()
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stopped = False
        self._eof = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _release_cap(self):
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def _loop(self):
        fail_count = 0
        max_fails = 250 if self._reopen_source is not None else 5
        try:
            while not self._stopped:
                cap_ref = self._cap
                if cap_ref is None:
                    ret, frm = False, None
                else:
                    ret, frm = cap_ref.read()
                if not ret or frm is None:
                    fail_count += 1
                    if self._reopen_source is not None and fail_count % 25 == 0 and not self._stopped:
                        self._release_cap()
                        new_cap, _ = open_video_source(
                            self._reopen_source,
                            cam_width=self._cam_width,
                            cam_height=self._cam_height,
                            cam_fourcc=self._cam_fourcc,
                        )
                        if new_cap is not None:
                            with self._cap_lock:
                                if self._stopped:
                                    try:
                                        new_cap.release()
                                    except Exception:
                                        pass
                                else:
                                    self._cap = new_cap
                                    fail_count = 0
                                    continue
                    if fail_count >= max_fails:
                        with self._cond:
                            self._eof = True
                            self._cond.notify_all()
                        break
                    time.sleep(0.02)
                    continue
                fail_count = 0
                with self._cond:
                    self._frame = frm
                    self._seq += 1
                    self._cond.notify_all()
        finally:
            self._release_cap()

    def read_fresh(self, last_seq, stop_event, timeout=0.2):
        with self._cond:
            if self._seq == last_seq and not self._eof and not self._stopped and not stop_event.is_set():
                self._cond.wait(timeout=timeout)
            if stop_event.is_set() or self._stopped:
                return False, None, last_seq
            if self._seq != last_seq and self._frame is not None:
                return True, self._frame, self._seq
            if self._eof:
                return False, None, last_seq
            return True, None, last_seq

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        if not self._thread.is_alive():
            self._release_cap()
