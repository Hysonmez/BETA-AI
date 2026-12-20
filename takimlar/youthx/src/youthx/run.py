"""Run the inspection controller with synthetic or local V4L2 observations."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time

from youthx.camera import Camera, LatestCamera, WIDTH, HEIGHT
from youthx.control import Controller, Observation, Settings
from youthx.drive import SerialDrive
from youthx.evaluate import images
from youthx.model import Detector, read_image, write_pgm

TEAM = Path(__file__).resolve().parents[2]


def temperature():
    values = []
    for sensor in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            value = float(sensor.read_text()) / 1000
        except (OSError, ValueError):
            continue
        if 0 < value < 150:
            values.append(value)
    return max(values, default=None)


def log_record(log, **record):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=log, flush=True)


def simulation(args, control, detector, log):
    clean, defect = None, None
    for path, label in images(TEAM / "test-seti"):
        shape = read_image(path)
        score, _ = detector.detect(shape)
        if not label and score < control.settings.threshold and clean is None:
            clean = shape
        if label and score >= control.settings.threshold and defect is None:
            defect = shape
    if clean is None or defect is None:
        raise ValueError("Demo için temiz kare ve yakalanan sentetik kusur gerekiyor")

    control.arm()
    position = speed = 0.0
    clock = 1.0
    stages = [(20, 40), (16, 9), (12, 9), (9, 9), (6, 9), (4, 18)]
    index = 0
    fastest = slowest = 0.0
    for fps, frames in stages:
        for _ in range(frames):
            index += 1
            elapsed = 1 / fps
            clock += elapsed
            position += speed * elapsed
            score, tile = detector.detect(clean)
            speed = control.update(Observation(clock - 0.01, clock, position, position, speed, score))
            log_record(log, source="simulation", frame=index, captured_s=clock - 0.01,
                       position_cm=position, speed_cm_s=speed, processed_fps=control.fps,
                       score=score, tile=tile, state=control.state.value, reason=control.reason)
            fastest = max(fastest, speed)
            if fps == 4:
                slowest = speed
        if control.latched:
            break

    if args.scenario == "defect":
        clock += 0.25
        position += speed * 0.25
        score, tile = detector.detect(defect)
        control.update(Observation(clock - 0.01, clock, position, position, speed, score))
    else:
        score, tile = None, None
        control.watchdog(clock + control.settings.watchdog_s + 0.001)
    log_record(log, source="simulation", position_cm=position, speed_cm_s=control.speed,
               processed_fps=control.fps, score=score, tile=tile,
               state=control.state.value, reason=control.reason)
    expected = {"defect": "kusur", "stall": "islenen_kare_zaman_asimi"}[args.scenario]
    if control.reason != expected or not 0 < slowest < fastest:
        raise RuntimeError(f"Beklenmeyen simülasyon durumu: {control.state.value} {control.reason}")
    return {
        "source": "simulation", "state": control.state.value, "reason": control.reason,
        "max_speed_cm_s": round(fastest, 3), "low_fps_speed_cm_s": round(slowest, 3),
        "processed_frames": index,
    }


def set_motor_lock(path, detail):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as handle:
        json.dump(detail, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def live(args, control, detector, log):
    if args.roi is None:
        args.roi = (0, 0, WIDTH, HEIGHT)
    x, y, w, h = args.roi
    if min(x, y) < 0 or min(w, h) < 8 or x + w > WIDTH or y + h > HEIGHT or any(n % 2 for n in args.roi):
        raise ValueError("ROI sensör içinde ve çift piksel hizasında olmalı")
    cfg = control.settings
    drive = None
    lock_path = args.motor_lock
    count = 0
    latencies = []
    first_sequence = last_sequence = None
    first_decision = None
    temp = None
    position = measured_speed = None
    running_since = None
    last_motion = None
    with ExitStack() as stack:
        if args.serial_device:
            motor = json.loads(args.machine_config.read_text())
            if motor.get("calibrated") is not True:
                raise ValueError("Makine kalibrasyonu onaylanmamış")
            if not (0 < cfg.watchdog_s <= 0.18 and
                    cfg.max_frame_age_s <= cfg.watchdog_s and cfg.stop_delay_s >= 0.18):
                raise ValueError("Makine zaman sınırları donanım watchdog süresini kapsamalı")
            if cfg.max_speed_cm_s * float(motor["steps_per_cm"]) > 4000:
                raise ValueError("Kalibre edilen maksimum hız firmware sınırını aşıyor")
            limit = float(motor["thermal_stop_c"])
            correction = float(motor["capture_offset_s"])
            stall_timeout = float(motor["stall_timeout_s"])
            if not math.isfinite(stall_timeout) or stall_timeout <= 0:
                raise ValueError("Ölçülmüş encoder hareketsizlik sınırı gerekli")
            if not (math.isfinite(limit) and math.isfinite(correction) and 0 < limit < 150 and 0 <= correction < cfg.max_frame_age_s):
                raise ValueError("Kalibre edilmiş sıcaklık limiti veya kare zaman düzeltmesi geçersiz")
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive process lock protects against a second operator process taking control.
            import fcntl
            guard = stack.enter_context(lock_path.with_suffix(".guard").open("a"))
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            previous_lock = json.loads(lock_path.read_text()) if lock_path.exists() else None
            if previous_lock is not None and not args.confirm_rescan:
                raise ValueError(f"Motor kilidi var: {lock_path}. Doğrulanmamış alanı geri alıp --confirm-rescan verin.")
            drive = stack.enter_context(SerialDrive(args.serial_device, motor["ticks_per_cm"], motor["steps_per_cm"], 0.15))
            covered = previous_lock.get("last_covered_cm") if previous_lock else None
            if covered is not None and drive.position_cm() > covered:
                raise ValueError("Encoder son doğrulanmış konumdan ileride; kumaşı geri alın")
            set_motor_lock(lock_path, {"reason": "armed_or_interrupted", "last_covered_cm": covered})
            control.arm()

        camera = stack.enter_context(LatestCamera(Camera(args.camera_binary, args.device, args.roi)))
        try:
            while args.frames == 0 or count < args.frames:
                frame = camera.read(cfg.watchdog_s if count else 2)
                if count == 0 and drive:
                    # Start with enough stationary samples to bracket the first frame.
                    time.sleep(0.08)
                    frame = camera.read(cfg.watchdog_s)
                gray = frame.gray()
                score, tile = detector.detect(gray)
                now = time.monotonic()
                latencies.append((now - frame.captured_s) * 1000)
                if first_sequence is None:
                    first_sequence = frame.sequence
                    first_decision = now
                last_sequence = frame.sequence
                count += 1
                temp = temperature() if count % 10 == 1 else temp
                if drive:
                    if temp is None or temp >= limit:
                        control.stop("isil_koruma")
                    else:
                        captured = frame.captured_s - correction
                        position, current_position, measured_speed = drive.observation(captured, 0.08)
                        if last_motion is None or current_position > last_motion[0]:
                            last_motion = (current_position, now)
                        control.update(Observation(captured, time.monotonic(), position, current_position, measured_speed, score))
                        if control.speed > 0:
                            running_since = now if running_since is None else running_since
                            if now - max(running_since, last_motion[1]) > stall_timeout:
                                control.stop("encoder_hareketsiz")
                        else:
                            running_since = None
                    drive.set_speed(control.speed)
                    if control.state.value == "DEFECT_STOP" and args.save_defects:
                        write_pgm(args.log.with_suffix(".defect.pgm"), gray)
                else:
                    # Observe the actual camera without assigning simulated fabric movement.
                    position, measured_speed = None, None
                log_record(log, source="camera", frame=frame.sequence, captured_s=frame.captured_s,
                           completed_s=now, position_cm=position,
                           temperature_c=temp, speed_cm_s=control.speed,
                           actual_speed_cm_s=measured_speed,
                           processed_fps=control.fps if drive else None, score=score, tile=tile,
                           state=control.state.value, reason=control.reason)
                if control.latched:
                    break
        except (OSError, TimeoutError, ValueError) as error:
            control.stop(f"sensor_hatasi: {error}")
            raise
        finally:
            if drive:
                drive.set_speed(0)
                set_motor_lock(lock_path, {"reason": control.reason or "operator_stop",
                                           "last_covered_cm": control.last_covered_cm})
    if not count:
        raise RuntimeError("Kamera karesi işlenmedi")
    return {
        "source": "camera", "processed_frames": count, "state": control.state.value,
        "reason": control.reason, "provider": detector.provider,
        "camera_sequence_first": first_sequence, "camera_sequence_last": last_sequence,
        "processed_fps": round((count - 1) / (now - first_decision), 2) if count > 1 else None,
        "capture_to_decision_p95_ms": round(sorted(latencies)[math.ceil(count * 0.95) - 1], 3),
        "motor_connected": drive is not None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("simulation", "camera"), default="simulation")
    parser.add_argument("--scenario", choices=("defect", "stall"), default="defect")
    parser.add_argument("--config", type=Path, default=TEAM / "config" / "simulation.json")
    parser.add_argument("--camera-binary", type=Path, default=TEAM / "build" / "camera")
    parser.add_argument("--device", default="/dev/video-imx477-cam0")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--frames", type=int, default=40, help="0 sürekli kamera gözlemi")
    parser.add_argument("--log", type=Path, default=TEAM / "runs" / "inspection.jsonl")
    parser.add_argument("--sample-id", default="demo")
    parser.add_argument("--backend", choices=("numpy", "onnx", "tidl"), default="numpy")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--artifacts", type=Path, default=TEAM / "model" / "tidl")
    parser.add_argument("--serial-device", type=Path)
    parser.add_argument("--machine-config", type=Path)
    parser.add_argument("--motor-lock", type=Path, default=TEAM / "runs" / "motor-lock.json")
    parser.add_argument("--confirm-rescan", action="store_true")
    parser.add_argument("--arm-motor", action="store_true")
    parser.add_argument("--save-defects", action="store_true")
    args = parser.parse_args()
    if args.frames < 0:
        parser.error("--frames negatif olamaz")
    if args.serial_device and (args.source != "camera" or not args.arm_motor or
                               args.machine_config is None or args.roi is None):
        parser.error("Gerçek motor için kamera, kalibre ROI, makine ayarları ve --arm-motor gerekli")
    if args.arm_motor and args.serial_device is None:
        parser.error("--arm-motor bir seri cihaz gerektirir")
    if args.save_defects and args.serial_device is None:
        parser.error("--save-defects gerçek denetim koşusuna özeldir")
    model = args.model or TEAM / "model" / ("baseline.npz" if args.backend == "numpy" else "baseline.onnx")
    try:
        detector = Detector(model, args.backend, args.artifacts)
        controller = Controller(Settings.load(args.config))
        if args.serial_device and args.config.resolve() == (TEAM / "config" / "simulation.json").resolve():
            raise ValueError("Gerçek motor için ölçülmüş bir --config gerekli")
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("w") as log:
            log_record(log, event="start", sample_id=args.sample_id, provider=detector.provider)
            action = simulation if args.source == "simulation" else live
            try:
                result = action(args, controller, detector, log)
            except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
                controller.stop("operator_stop" if isinstance(error, KeyboardInterrupt) else str(error))
                log_record(log, event="stop", reason=controller.reason, state=controller.state.value, speed_cm_s=0)
                raise
            log_record(log, event="summary", **result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        print(error or "Operatör duruşu", file=sys.stderr)
        return 1
    return int(controller.state.value == "FAULT_STOP" and args.source == "camera")


if __name__ == "__main__":
    sys.exit(main())
