"""Inventory + labelling aid for the 18 Dec own recordings (iPhone / DJI mic).

Per file: ffprobe metadata, peak / clipping on the original samples, a 16 kHz mono copy (project resampler),
a per-second physical drone cue ("comb" = summed prominence of narrow spectral peaks 80-4000 Hz) and the
FP32 scores of full_01 / full_02 (secondary hint only). Writes <out>/<name>.npz and a multi-row spectrogram PNG.

usage: python analiz.py <in_file> <name> <out_dir>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

KOK = Path(__import__("os").environ.get("KN_STAGING", "."))   # working folder with _colab_geri/ and _data/ (not in the repo)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ozellik as oz  # noqa: E402

FFMPEG = "ffmpeg"


def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def decode(p, sr):
    r = subprocess.run([FFMPEG, "-v", "error", "-i", str(p), "-ac", "1", "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.float32)


def comb_score(x16, hop_s=0.5, nfft=4096):
    hop = int(16000 * hop_s)
    sub = 1000                                   # Welch: average 8 sub-frames per 0.5 s step
    win = np.hanning(nfft).astype(np.float32)
    n = 1 + max(0, len(x16) - nfft) // hop
    f = np.fft.rfftfreq(nfft, 1 / 16000)
    band = (f >= 80) & (f <= 4000)
    from scipy.ndimage import median_filter
    S = np.empty((n, nfft // 2 + 1), np.float32)
    xp = np.pad(x16, (0, nfft + hop))
    for i in range(n):
        acc = 0
        for k in range(hop // sub):
            seg = xp[i * hop + k * sub:i * hop + k * sub + nfft]
            acc = acc + np.abs(np.fft.rfft(seg * win)) ** 2
        S[i] = acc / (hop // sub)
    db = 10 * np.log10(S + 1e-12)
    base = median_filter(db[:, band], size=(1, 41), mode="nearest")
    prom = np.clip(db[:, band] - base, 0, None)
    top = np.sort(prom, axis=1)[:, -20:]
    comb = top.mean(axis=1)
    lvl = 10 * np.log10(S[:, band].mean(axis=1) + 1e-12)
    return db, f, comb, lvl, hop_s


def model_scores(x16, onnx, norm):
    import onnxruntime as ort
    s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    nm = s.get_inputs()[0].name
    ort_ = oz.normalizasyon_yukle(norm)
    w = oz.pencereler(x16, hop=oz.PENCERE)
    out = []
    for v in w:
        lg = s.run(None, {nm: oz.ozellik(v, ort_)})[0].reshape(-1)
        e = np.exp(lg - lg.max())
        out.append(e[1] / e.sum())
    return np.asarray(out, np.float32)


def main():
    src, name, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    meta = probe(src)
    st = [s for s in meta["streams"] if s["codec_type"] == "audio"][0]
    sr0 = int(st["sample_rate"])
    x = decode(src, sr0)
    peak = float(np.abs(x).max())
    clip = int((np.abs(x) >= 0.999).sum())
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    x16 = oz.yeniden_ornekle(x, sr0, 16000).astype(np.float32) if sr0 != 16000 else x
    oz.wav_yaz(out / f"{name}_16k.wav", x16, 16000)
    db, f, comb, lvl, hop_s = comb_score(x16)
    sc = {}
    for run in ("full_01", "full_02"):
        d = KOK / "_colab_geri" / run
        sc[run] = model_scores(x16, d / "model.onnx", d / "normalizasyon.json")
    info = {
        "name": name, "file": str(src), "codec": st.get("codec_name"), "sample_rate": sr0,
        "channels": st.get("channels"), "bits": st.get("bits_per_raw_sample") or st.get("bits_per_sample"),
        "duration_s": float(meta["format"]["duration"]), "creation_time": meta["format"].get("tags", {}),
        "stream_tags": st.get("tags", {}), "peak_dbfs": 20 * np.log10(peak + 1e-12), "clipped_samples": clip,
        "rms_dbfs": 20 * np.log10(rms + 1e-12),
    }
    (out / f"{name}_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    fmask = f <= 4000
    np.savez_compressed(out / f"{name}.npz", db=db[:, fmask].astype(np.float16), f=f[fmask], comb=comb, lvl=lvl,
                        hop_s=hop_s, s01=sc["full_01"], s02=sc["full_02"])
    print(json.dumps(info, default=str))


if __name__ == "__main__":
    main()
