"""ICM-20948 DLPF sweep on VALIDATION windows (ADR-0020 (f); off-board part of SCI-10).

python -m training.dlpf_sweep           # -> benchmarks/dogrulama_2026-12-12/dlpf_taramasi.json
python -m training.dlpf_sweep --chain   # ADR-0023 -> benchmarks/dogrulama_2026-12-16/dlpf_zincir.json

``--chain`` (ADR-0023, pre-registered): "replace" form for the software chains of tiny_aero.sensors.chain. The
training filter is equalised away and replaced by the chip DLPF + noise + quantisation + the software 20/46 Hz biquad
(runtime coefficients) + decimation, for the 1125 Hz and the 375 Hz variant. A consistency check of the chain, not
an on-board accuracy.

Chain per window (frozen jury model, CPU FP32): 375 Hz -> 1125 Hz polyphase upsampling; ICM-20948 datasheet white
noise (accel 230 ug/sqrt(Hz), gyro 0.015 dps/sqrt(Hz)) added at 1125 Hz; DLPF approximated by a 2nd-order
Butterworth at the datasheet 3 dB bandwidth (the on-chip filter type is not documented); decimation by 3
(ODR 375 Hz); quantisation to the +-8 g / +-2000 dps LSB. "Bypass" = no DLPF at 1125 Hz, either plain decimation
(aliasing) or a software anti-alias FIR before decimation.

Known limit: UAV-FD is already low-passed on the flight controller (20 Hz accel / 46 Hz gyro), so wider settings
cannot add high-frequency vibration content that is absent from the data; the sweep measures the added
attenuation / phase / noise / aliasing only.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from training.rigour_common import (DATA_375, JuryOnnx, assert_no_test, git_commit, macro_f1, prop,  # noqa: E402
                                    real_f1_2class, write_json)

G0 = 9.80665
FS, FS_INT = 375.0, 1125.0
ACC_NOISE = 230e-6 * G0  # m/s^2 / sqrt(Hz)
GYRO_NOISE = np.deg2rad(0.015)  # rad/s / sqrt(Hz)
ACC_LSB = 8 * G0 / 32768.0
GYRO_LSB = np.deg2rad(2000.0) / 32768.0
# ICM-20948 datasheet DLPF 3 dB bandwidths by DLPFCFG index 0..7 (Hz)
ACC_BW = (246.0, 246.0, 111.4, 50.4, 23.9, 11.5, 5.7, 473.0)
GYRO_BW = (196.6, 151.8, 119.5, 51.2, 23.9, 11.6, 5.7, 361.4)
NOISE_SEED = 7


def chain(x: np.ndarray, acc_bw, gyro_bw, rng, mode: str = "dlpf") -> np.ndarray:
    """x[B,128,6] at 375 Hz -> emulated ICM-20948 output at 375 Hz."""
    from scipy.signal import butter, decimate, lfilter, lfilter_zi, resample_poly

    B, N, _ = x.shape
    up = resample_poly(x.astype(np.float64), 3, 1, axis=1)  # [B, 3N, 6] at 1125 Hz
    nyq = FS_INT / 2
    up[..., :3] += rng.normal(0, ACC_NOISE * np.sqrt(nyq), up[..., :3].shape)
    up[..., 3:] += rng.normal(0, GYRO_NOISE * np.sqrt(nyq), up[..., 3:].shape)
    if mode == "dlpf":
        for sl, bw in ((slice(0, 3), acc_bw), (slice(3, 6), gyro_bw)):
            b, a = butter(2, min(bw, 0.99 * nyq) / nyq)
            zi = lfilter_zi(b, a)
            seg = up[..., sl]
            z0 = zi[None, :, None] * seg[:, 0:1, :]  # steady-state start (no step transient from the DC level)
            up[..., sl], _ = lfilter(b, a, seg, axis=1, zi=z0)
        y = up[:, ::3]
    elif mode == "bypass_naive":
        y = up[:, ::3]
    elif mode == "bypass_fir":
        y = decimate(up, 3, ftype="fir", axis=1, zero_phase=True)
    else:
        raise ValueError(mode)
    y = y[:, :N].copy()
    y[..., :3] = np.round(y[..., :3] / ACC_LSB) * ACC_LSB
    y[..., 3:] = np.round(y[..., 3:] / GYRO_LSB) * GYRO_LSB
    return y.astype(np.float32)


def _replace_training_filter(up: np.ndarray, acc_bw, gyro_bw) -> None:
    """In place, at 1125 Hz: equalise by H_dlpf(f) / H_train(f) (both 2nd-order Butterworth, bilinear at 1125 Hz),
    i.e. remove the 20 / 46 Hz training filter and apply the chip DLPF instead. Steady-state start per window."""
    from scipy.signal import bilinear, lfilter, lfilter_zi

    for sl, bw, train_bw in ((slice(0, 3), acc_bw, 20.0), (slice(3, 6), gyro_bw, 46.0)):
        w1 = 2 * FS_INT * np.tan(np.pi * bw / FS_INT)  # pre-warped analog corners
        w0 = 2 * FS_INT * np.tan(np.pi * train_bw / FS_INT)
        num = np.array([1.0, np.sqrt(2) * w0, w0 * w0]) * (w1 * w1) / (w0 * w0)
        den = np.array([1.0, np.sqrt(2) * w1, w1 * w1])
        b, a = bilinear(num, den, FS_INT)
        zi = lfilter_zi(b, a)
        seg = up[..., sl]
        up[..., sl], _ = lfilter(b, a, seg, axis=1, zi=zi[None, :, None] * seg[:, 0:1, :])


def _quantise(y: np.ndarray) -> np.ndarray:
    y[..., :3] = np.round(y[..., :3] / ACC_LSB) * ACC_LSB
    y[..., 3:] = np.round(y[..., 3:] / GYRO_LSB) * GYRO_LSB
    return y


def chain_replace(x: np.ndarray, acc_bw, gyro_bw, rng) -> np.ndarray:
    """Equalise the training filter away and apply the DLPF instead (same noise / decimation / quantisation)."""
    from scipy.signal import resample_poly

    B, N, _ = x.shape
    up = resample_poly(x.astype(np.float64), 3, 1, axis=1)
    nyq = FS_INT / 2
    _replace_training_filter(up, acc_bw, gyro_bw)
    up[..., :3] += lfilt_noise(rng, up[..., :3].shape, ACC_NOISE * np.sqrt(nyq), acc_bw)
    up[..., 3:] += lfilt_noise(rng, up[..., 3:].shape, GYRO_NOISE * np.sqrt(nyq), gyro_bw)
    y = _quantise(up[:, ::3][:, :N].copy())
    return y.astype(np.float32)


def software_stage(y: np.ndarray, spec, fs: float) -> np.ndarray:
    """The runtime software chain (tiny_aero.sensors.chain) on whole windows: 20 / 46 Hz biquad with the runtime
    coefficients, steady-state start, then keep the NEWEST sample of each decimation group (indices d-1, 2d-1, ...),
    exactly like ChainFilter (tests/test_sensor_chain.py checks the equality)."""
    from scipy.signal import lfilter, lfilter_zi

    from tiny_aero.sensors.chain import butter2_lowpass

    out = np.empty_like(y, dtype=np.float64)
    for sl, fc in ((slice(0, 3), spec.accel_hz), (slice(3, 6), spec.gyro_hz)):
        b, a = (np.asarray(v) for v in butter2_lowpass(fc, fs))
        zi = lfilter_zi(b, a)
        seg = np.asarray(y[..., sl], np.float64)
        out[..., sl], _ = lfilter(b, a, seg, axis=1, zi=zi[None, :, None] * seg[:, 0:1, :])
    d = int(spec.decimation)
    return out[:, d - 1::d] if d > 1 else out


def chain_software(x: np.ndarray, name: str, rng) -> np.ndarray:
    """ADR-0023 replace form for a software chain: x[B,128,6] at 375 Hz (training filter inside) -> chain output."""
    from scipy.signal import resample_poly

    from tiny_aero.sensors.chain import CHAIN_SPECS

    spec = CHAIN_SPECS[name]
    acc_bw, gyro_bw = ACC_BW[spec.accel_dlpf], GYRO_BW[spec.gyro_dlpf]
    B, N, _ = x.shape
    up = resample_poly(x.astype(np.float64), 3, 1, axis=1)
    nyq = FS_INT / 2
    _replace_training_filter(up, acc_bw, gyro_bw)
    up[..., :3] += lfilt_noise(rng, up[..., :3].shape, ACC_NOISE * np.sqrt(nyq), acc_bw)
    up[..., 3:] += lfilt_noise(rng, up[..., 3:].shape, GYRO_NOISE * np.sqrt(nyq), gyro_bw)
    if spec.decimation == 1:  # chip ODR 375 Hz (divider 2): the chip decimates, then quantises; software at 375 Hz
        y = software_stage(_quantise(up[:, ::3].copy()), spec, FS)
    else:  # chip ODR 1125 Hz: quantised chip output, software biquad at 1125 Hz, keep 1 of 3
        y = software_stage(_quantise(up), spec, FS_INT)
    return y[:, :N].astype(np.float32)


def lfilt_noise(rng, shape, sigma, bw):
    from scipy.signal import butter, lfilter

    b, a = butter(2, min(bw, 0.99 * FS_INT / 2) / (FS_INT / 2))
    return lfilter(b, a, rng.normal(0, sigma, shape), axis=1)


def scores(model: JuryOnnx, x, y):
    pred = model.proba(x).argmax(1)
    real = y != 2
    return {"macro_f1_3class": round(macro_f1(y, pred), 4), "real_macro_f1": round(macro_f1(y[real], pred[real]), 4),
            "real_macro_f1_2class": round(real_f1_2class(y[real], pred[real]), 4),
            "recall": {c: prop(int((pred[y == k] == k).sum()), int((y == k).sum())) for k, c in enumerate(model.classes)},
            "real_windows_called_impact": int((pred[real] == 2).sum())}


def main() -> int:
    t0 = time.time()
    d = np.load(DATA_375 / "val.npz", allow_pickle=False)
    x, y, g = d["x"], d["y"], d["g"]
    assert_no_test(g)
    model = JuryOnnx()
    res = {"protocol": "docs/adr/0020-in-domain-statistical-rigour.md (f)", "git_commit": git_commit(),
           "model": {"onnx_sha256": model.onnx_sha256, "model_version": model.manifest.model_version, "backend": "cpu"},
           "data": f"validation split, all {len(y)} windows (real + semi-synthetic impacts)",
           "dlpf_model": "2nd-order Butterworth at the datasheet 3 dB bandwidth (approximation)",
           "noise": {"accel_ug_rthz": 230.0, "gyro_dps_rthz": 0.015, "seed": NOISE_SEED},
           "settings": {}}
    ref = scores(model, x, y)
    res["reference_no_chain"] = ref
    cases = [(f"DLPFCFG{i}", ACC_BW[i], GYRO_BW[i], "dlpf") for i in range(8)]
    cases += [("current_acc23.9_gyro51.2", 23.9, 51.2, "dlpf"), ("bypass_1125_naive_decimation", None, None,
                                                                 "bypass_naive"),
              ("bypass_1125_software_fir", None, None, "bypass_fir")]
    for name, ab, gb, mode in cases:
        rng = np.random.default_rng(NOISE_SEED)
        xe = chain(x, ab, gb, rng, mode)
        s = scores(model, xe, y)
        s.update({"accel_bw_hz": ab, "gyro_bw_hz": gb, "mode": mode,
                  "delta_real_f1_vs_reference": round(s["real_macro_f1"] - ref["real_macro_f1"], 4),
                  "delta_real_f1_2class_vs_reference": round(s["real_macro_f1_2class"] - ref["real_macro_f1_2class"], 4)})
        s["verdict"] = "risky" if s["delta_real_f1_vs_reference"] < -0.05 else "ok"
        res["settings"][name] = s
        print(f"{name:32s} F1 {s['macro_f1_3class']:.4f} real {s['real_macro_f1']:.4f} "
              f"real2 {s['real_macro_f1_2class']:.4f} "
              f"(delta {s['delta_real_f1_vs_reference']:+.4f}) {s['verdict']}", flush=True)
    # ---- additional, NOT pre-registered: replace (rather than cascade) the training-chain filter. UAV-FD already
    # passed a 2nd-order 20 Hz (accel) / 46 Hz (gyro) low-pass; cascading the DLPF on top double-filters. Here
    # the window is equalised by H_dlpf(f) / H_train(f) (both 2nd-order Butterworth, bilinear at 1125 Hz), which
    # emulates "board DLPF instead of the flight-controller filter". Only for settings with bandwidth <= ~2.6x the
    # training corner (larger ratios would mainly amplify noise that the data do not contain as signal).
    rep = {}
    for name, ab, gb in (("current_acc23.9_gyro51.2", 23.9, 51.2), ("DLPFCFG4", 23.9, 23.9),
                         ("DLPFCFG5", 11.5, 11.6), ("DLPFCFG6", 5.7, 5.7)):
        rng = np.random.default_rng(NOISE_SEED)
        xe = chain_replace(x, ab, gb, rng)
        s = scores(model, xe, y)
        s.update({"accel_bw_hz": ab, "gyro_bw_hz": gb,
                  "delta_real_f1_vs_reference": round(s["real_macro_f1"] - ref["real_macro_f1"], 4),
                  "delta_real_f1_2class_vs_reference": round(s["real_macro_f1_2class"] - ref["real_macro_f1_2class"], 4)})
        rep[name] = s
        print(f"[replace] {name:24s} F1 {s['macro_f1_3class']:.4f} real {s['real_macro_f1']:.4f} "
              f"real2 {s['real_macro_f1_2class']:.4f}", flush=True)
    res["additional_not_preregistered_replace_training_filter"] = rep
    res["interpretation_rule"] = "real-data F1 drop > 0.05 vs reference -> risky (ADR-0020)"
    res["limitation"] = ("UAV-FD is already filtered at 20/46 Hz; settings wider than that cannot reproduce real "
                         "high-frequency vibration content, only noise/aliasing.")
    res["seconds"] = round(time.time() - t0, 1)
    print("wrote", write_json("dlpf_taramasi.json", res))
    return 0


# --------------------------------------------------------------------------- ADR-0023: software chains
CHAIN_OUT = ROOT / "benchmarks" / "dogrulama_2026-12-16" / "dlpf_zincir.json"
ADR0023 = "docs/adr/0023-ardupilot-sensor-chain.md"
PASS_MARGIN = 0.02  # ADR-0023 rule 1: >= reference - 0.02
PREV_REPLACE_CURRENT = 0.79  # dlpf_taramasi.json, additional_not_preregistered_replace_training_filter, current
REST_SECONDS, REST_WINDOW, REST_STRIDE = 25.0, 128, 32


def _adr_commit() -> str:
    """The pre-registration commit: the commit that ADDED the ADR (later commits only append results)."""
    import subprocess

    try:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", ADR0023], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
        return out[-1] if out else "unknown"
    except OSError:
        return "unknown"


def rest_check(name: str, gate, seed: int = NOISE_SEED) -> dict:
    """Information only (ADR-0023): synthetic still board (gravity + datasheet noise, no signal) through a chain;
    share of windows that pass the manifest idle gate and the median accel / gyro AC RMS."""
    from scipy.signal import butter, lfilter

    from tiny_aero.preprocessing import ac_rms, is_idle
    from tiny_aero.sensors.chain import CHAIN_SPECS

    rng = np.random.default_rng(seed)
    n_int = int(REST_SECONDS * FS_INT)
    nyq = FS_INT / 2
    sig = np.zeros((1, n_int, 6))
    sig[..., 2] = -G0
    if name == "dlpf":
        acc_bw, gyro_bw, spec = 23.9, 51.2, None
    else:
        spec = CHAIN_SPECS[name]
        acc_bw, gyro_bw = ACC_BW[spec.accel_dlpf], GYRO_BW[spec.gyro_dlpf]
    for sl, sigma, bw in ((slice(0, 3), ACC_NOISE, acc_bw), (slice(3, 6), GYRO_NOISE, gyro_bw)):
        b, a = butter(2, min(bw, 0.99 * nyq) / nyq)
        sig[..., sl] += lfilter(b, a, rng.normal(0, sigma * np.sqrt(nyq), sig[..., sl].shape), axis=1)
    if spec is None:
        y = _quantise(sig[:, ::3].copy())
    elif spec.decimation == 1:
        y = software_stage(_quantise(sig[:, ::3].copy()), spec, FS)
    else:
        y = software_stage(_quantise(sig), spec, FS_INT)
    y = y[0, int(FS):]  # drop the first second (filter start)
    idle, acc, gyr = [], [], []
    for i in range(0, len(y) - REST_WINDOW + 1, REST_STRIDE):
        w = y[i:i + REST_WINDOW].astype(np.float32)
        idle.append(is_idle(w, gate))
        a_, g_ = ac_rms(w)
        acc.append(a_)
        gyr.append(g_)
    return {"windows": len(idle), "idle_share": round(float(np.mean(idle)), 4),
            "accel_ac_rms_median": round(float(np.median(acc)), 5), "gyro_ac_rms_median": round(float(np.median(gyr)), 5),
            "idle_gate": {k: gate[k] for k in ("acc_ac_rms", "gyro_ac_rms")}}


RESPONSE_FREQS = (5.0, 10.0, 20.0, 46.0, 60.0, 100.0, 150.0)


def chain_response() -> dict:
    """Additional, NOT pre-registered (written after the first --chain run, explains it): analytic magnitude of each
    chain relative to the training filter, |H_chain(f)| / |H_train(f)| (1.0 = exact copy), accel and gyro. The chip
    DLPF is the 2nd-order Butterworth approximation at 1125 Hz; the software biquad uses the runtime coefficients."""
    from scipy.signal import butter, freqz

    from tiny_aero.sensors.chain import CHAIN_SPECS, butter2_lowpass

    f = np.asarray(RESPONSE_FREQS)

    def mag(ba, fs):
        return np.abs(freqz(*ba, worN=f, fs=fs)[1])

    out = {}
    for key in ("dlpf_current_replace", "ardupilot-1125", "ardupilot-375"):
        row = {}
        for axis, (train_fc, cur_bw) in (("accel", (20.0, 23.9)), ("gyro", (46.0, 51.2))):
            h_train = mag(butter2_lowpass(train_fc, FS_INT), FS_INT)
            if key == "dlpf_current_replace":
                h = mag(butter(2, cur_bw / (FS_INT / 2)), FS_INT)
            else:
                sp = CHAIN_SPECS[key]
                bw = ACC_BW[sp.accel_dlpf] if axis == "accel" else GYRO_BW[sp.gyro_dlpf]
                fs_sw = sp.chip_rate_hz
                h = mag(butter(2, min(bw, 0.99 * FS_INT / 2) / (FS_INT / 2)), FS_INT) * \
                    mag(butter2_lowpass(train_fc, fs_sw), fs_sw)
            row[axis] = {f"{fr:g}Hz": round(float(v), 3) for fr, v in zip(f, h / h_train)}
        out[key] = row
    return out


def main_chain() -> int:
    import json

    from training.rigour_common import _clean

    t0 = time.time()
    d = np.load(DATA_375 / "val.npz", allow_pickle=False)
    x, y, g = d["x"], d["y"], d["g"]
    assert_no_test(g)
    model = JuryOnnx()
    ref = scores(model, x, y)
    ref_f1 = ref["real_macro_f1_2class"]
    threshold = round(ref_f1 - PASS_MARGIN, 4)
    res = {"protocol": ADR0023, "adr_commit": _adr_commit(), "git_commit": git_commit(),
           "test_flights_used": False,
           "model": {"onnx_sha256": model.onnx_sha256, "model_version": model.manifest.model_version, "backend": "cpu"},
           "data": f"validation split, all {len(y)} windows (real + semi-synthetic impacts)",
           "form": "replace: training filter (2nd-order Butterworth 20/46 Hz, bilinear at 1125 Hz) equalised away",
           "dlpf_model": "2nd-order Butterworth at the datasheet 3 dB bandwidth (approximation)",
           "noise": {"accel_ug_rthz": 230.0, "gyro_dps_rthz": 0.015, "seed": NOISE_SEED},
           "reference_no_chain": ref,
           "decision_rule": f"real_macro_f1_2class >= reference - {PASS_MARGIN} = {threshold} (ADR-0023 rule 1); "
                            "adoption also needs the board check (rule 2); default stays dlpf until then",
           "chains": {}}
    cases = [("dlpf_current_replace", None), ("ardupilot-1125", "ardupilot-1125"), ("ardupilot-375", "ardupilot-375")]
    for key, name in cases:
        rng = np.random.default_rng(NOISE_SEED)
        if name is None:
            xe = chain_replace(x, 23.9, 51.2, rng)
        else:
            xe = chain_software(x, name, rng)
        s = scores(model, xe, y)
        s["delta_real_f1_2class_vs_reference"] = round(s["real_macro_f1_2class"] - ref_f1, 4)
        if name is None:
            s["chain"] = "dlpf (accel 23.9 / gyro 51.2 Hz), replace form of ADR-0020 (f)"
            s["reproduces_dlpf_taramasi"] = s["real_macro_f1_2class"] == PREV_REPLACE_CURRENT
        else:
            from tiny_aero.sensors.chain import CHAIN_SPECS

            sp = CHAIN_SPECS[name]
            s["chain"] = {"accel_dlpfcfg": sp.accel_dlpf, "gyro_dlpfcfg": sp.gyro_dlpf,
                          "chip_bw_hz": [ACC_BW[sp.accel_dlpf], GYRO_BW[sp.gyro_dlpf]],
                          "chip_rate_hz": sp.chip_rate_hz, "software_biquad_hz": [sp.accel_hz, sp.gyro_hz],
                          "decimation": sp.decimation}
            s["emulation_condition_pass"] = s["real_macro_f1_2class"] >= threshold
        s["rest_check_information_only"] = rest_check(name or "dlpf", model.manifest.idle_gate)
        res["chains"][key] = s
        print(f"{key:24s} F1 {s['macro_f1_3class']:.4f} real {s['real_macro_f1']:.4f} "
              f"real2 {s['real_macro_f1_2class']:.4f} (delta {s['delta_real_f1_2class_vs_reference']:+.4f}) "
              f"rest idle {s['rest_check_information_only']['idle_share']}", flush=True)
    base = res["chains"]["dlpf_current_replace"]["real_macro_f1_2class"]
    res["summary"] = {k: f"{base:.4f} -> {v['real_macro_f1_2class']:.4f}" for k, v in res["chains"].items()
                      if k != "dlpf_current_replace"}
    res["additional_not_preregistered_gain_vs_training_filter"] = chain_response()
    res["interpretation"] = ("consistency check in emulation: the software biquad is the training filter by design, so "
                             "values near the reference are expected; NOT an on-board accuracy (no labelled vibration "
                             "on the board)")
    res["limitation"] = ("UAV-FD is already filtered at 20/46 Hz and was logged near 375 Hz: content above ~187 Hz and "
                         "the real chip DLPF shape are not represented; H_train is modelled at 1125 Hz although "
                         "ArduPilot ran it at its own backend rate")
    res["seconds"] = round(time.time() - t0, 1)
    CHAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    CHAIN_OUT.write_text(json.dumps(_clean(res), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", CHAIN_OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main_chain() if "--chain" in sys.argv[1:] else main())
