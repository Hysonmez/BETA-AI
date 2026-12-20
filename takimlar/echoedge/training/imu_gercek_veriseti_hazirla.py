"""T3-GEM-O1 ICM-20948 gerçek CSV kayıtlarını fiziksel çoğaltmayla 225 Hz NPZ veri setine dönüştürür.

Özellikler:
- Ham `zaman, ax, ay, az, etiket` CSV kayıtlarını medyan normdan otomatik `g` birimine çevirir.
- Gerçek zaman damgalarına göre düzgün `225.0 Hz` örnekleme hızına enterpole eder.
- Yüzey/mekân ayrımı (%100 sıfır veri sızıntısı):
  - `masa1` (`darbe_*` ve `gurultu_*`): yalnızca `train` (SO(3) rotasyon + genlik + zayıf uzak darbe sentezi)
  - `zemin1` (`darbe_zemin1_yakin`, `gurultu_zemin1_bos`, `gurultu_zemin1_yurume`): çoğaltmasız saf `val`
  - Mevcut `open_real` (`Zenodo 6813857 + CWRU`): `train/val/test` koruyarak birleştirilir.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.imu_onuc import DEFAULT_FS, compute_magnitude, highpass_filter  # noqa: E402
from training.dataset import assert_no_location_leakage, random_3d_rotation  # noqa: E402


def _otomatik_olcek(norms: np.ndarray) -> float:
    med = float(np.median(norms))
    if med > 12000.0:
        return 16384.0
    if med > 5000.0:
        return 8192.0
    if med > 2500.0:
        return 4096.0
    if med > 5.0:
        return 9.80665
    return 1.0


def csv_oku_225hz(csv_yolu: Path, target_fs: int = DEFAULT_FS) -> Tuple[np.ndarray, float, float]:
    """Kart CSV dosyasını okuyup otomatik `g` ölçeğinde düzgün `225 Hz` (N, 3) float32 döndürür."""
    ts_list: List[float] = []
    ax_list: List[float] = []
    ay_list: List[float] = []
    az_list: List[float] = []

    with open(csv_yolu, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                ts_list.append(float(row["zaman"]))
                ax_list.append(float(row["ax"]))
                ay_list.append(float(row["ay"]))
                az_list.append(float(row["az"]))
            except (KeyError, TypeError, ValueError):
                continue

    if len(ts_list) < 30:
        raise ValueError(f"CSV verisi çok kısa ({len(ts_list)} satır): {csv_yolu}")

    ts = np.asarray(ts_list, dtype=np.float64)
    raw = np.stack([ax_list, ay_list, az_list], axis=1).astype(np.float64)
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    raw = raw[order]

    # Tekrarlanan zaman damgalarını eler
    keep = np.concatenate([[True], np.diff(ts) > 1e-6])
    ts = ts[keep]
    raw = raw[keep]

    scale = _otomatik_olcek(np.linalg.norm(raw, axis=1))
    acc_g = raw / scale

    dur = float(ts[-1] - ts[0])
    dt = np.diff(ts)
    fs_orig = float(1.0 / np.median(dt[dt > 0])) if np.any(dt > 0) else float(target_fs)

    n_u = max(1, int(round(dur * float(target_fs))))
    t_u = np.linspace(ts[0], ts[-1], n_u, dtype=np.float64)
    acc_225 = np.stack([np.interp(t_u, ts, acc_g[:, c]) for c in range(3)], axis=1).astype(np.float32)
    return acc_225, fs_orig, scale


def _pencerelere_bol(
    acc: np.ndarray,
    win_n: int,
    hop_n: int,
    min_hp_peak_g: float = 0.0,
    fs: int = DEFAULT_FS,
) -> List[np.ndarray]:
    if acc.shape[0] < win_n:
        return []
    out: List[np.ndarray] = []
    for st in range(0, acc.shape[0] - win_n + 1, hop_n):
        w = acc[st : st + win_n].copy()
        if min_hp_peak_g > 0.0:
            hp = compute_magnitude(highpass_filter(w, fs=fs))
            if float(np.max(hp)) < min_hp_peak_g:
                continue
        out.append(w)
    return out


def _darbe_impulslari_cikar(
    acc_list: Sequence[np.ndarray],
    fs: int = DEFAULT_FS,
    min_peak_g: float = 0.04,
) -> List[np.ndarray]:
    """Gerçek masa1 darbe kayıtlarından 5 Hz HPF sonrası tekil (M, 3) darbe tepkilerini ayıklar."""
    pre = int(round(0.04 * fs))
    post = int(round(0.45 * fs))
    min_dist = int(round(0.28 * fs))
    impulses: List[np.ndarray] = []

    for acc in acc_list:
        hp_xyz = highpass_filter(acc, fs=fs)
        mag = compute_magnitude(hp_xyz)
        i = pre
        while i < len(mag) - post:
            if mag[i] >= min_peak_g:
                loc_end = min(len(mag) - post, i + min_dist // 2)
                pk = i + int(np.argmax(mag[i:loc_end]))
                seg = hp_xyz[max(0, pk - pre) : min(len(hp_xyz), pk + post)].copy()
                pk_val = float(np.max(compute_magnitude(seg)))
                if pk_val >= min_peak_g:
                    # Birim tepe büyüklüğe normalize et (sonradan hedef g ölçeğine çevrilecek)
                    impulses.append((seg / pk_val).astype(np.float32))
                i = pk + min_dist
            else:
                i += 1
    return impulses


def _zayif_ritmik_darbe_sentezle(
    impulses: Sequence[np.ndarray],
    bos_taban: np.ndarray,
    rng: np.random.Generator,
    clip_n: int = 900,
    fs: int = DEFAULT_FS,
) -> np.ndarray:
    """Gerçek kart gürültü tabanı üzerine 0.018–0.12 g aralığında ritmik gerçek darbe tepkisi yerleştirir."""
    if bos_taban.shape[0] >= clip_n:
        st = int(rng.integers(0, bos_taban.shape[0] - clip_n + 1))
        bg = bos_taban[st : st + clip_n].copy()
    else:
        bg = np.tile(bos_taban, (int(np.ceil(clip_n / max(1, bos_taban.shape[0]))), 1))[:clip_n].copy()
    bg = random_3d_rotation(bg, rng)

    imp = impulses[int(rng.integers(0, len(impulses)))]
    imp = random_3d_rotation(imp, rng)
    rate_hz = float(rng.uniform(0.8, 2.8))
    period_n = max(int(round(0.24 * fs)), int(round(fs / rate_hz)))
    target_pk = float(rng.uniform(0.032, 0.150))

    canvas = np.zeros((clip_n, 3), dtype=np.float32)
    pos = int(rng.integers(int(0.08 * fs), max(int(0.12 * fs), min(period_n, int(0.55 * fs)))))
    while pos < clip_n - int(0.12 * fs):
        avail = min(len(imp), clip_n - pos)
        amp = target_pk * float(rng.uniform(0.75, 1.25))
        canvas[pos : pos + avail] += amp * imp[:avail]
        jitter = int(round(period_n * float(rng.uniform(0.90, 1.10))))
        pos += max(int(0.22 * fs), jitter)

    return (bg + canvas).astype(np.float32)


def _kalibrasyon_ve_klip_kaydet(path: Path, accel: np.ndarray, fs: int = DEFAULT_FS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, accel=accel.astype(np.float32), fs=np.int32(fs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerçek Kart IMU CSV + open_real Birleşik Veri Seti")
    parser.add_argument("--kart-csv-dizini", default="veri/kart_imu_csv")
    parser.add_argument("--open-real-dizini", default="veri/gemstone-imu-sar/data/open_real")
    parser.add_argument("--cikti", default="veri/imu_birlesik_veri")
    parser.add_argument("--hedef-kart-pos", type=int, default=180)
    parser.add_argument("--hedef-kart-neg", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    kart_dir = Path(args.kart_csv_dizini)
    open_dir = Path(args.open_real_dizini)
    cikti = Path(args.cikti)
    if cikti.exists():
        shutil.rmtree(cikti)
    (cikti / "clips").mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    sayac: Counter[Tuple[str, str]] = Counter()

    # 1) Kart CSV'lerini sınıflandır ve 225 Hz'e çevir
    masa1_pos_raw: List[Tuple[str, np.ndarray]] = []
    masa1_neg_raw: List[Tuple[str, np.ndarray]] = []
    zemin1_pos_raw: List[Tuple[str, np.ndarray]] = []
    zemin1_neg_raw: List[Tuple[str, np.ndarray]] = []
    bos_taban: np.ndarray | None = None
    atlanan: List[str] = []

    for csv_p in sorted(kart_dir.glob("*.csv")):
        ad = csv_p.name.lower()
        acc_225, fs_orig, scale = csv_oku_225hz(csv_p, target_fs=DEFAULT_FS)
        print(f"[CSV] {csv_p.name:40s} -> {acc_225.shape[0]} orn ({acc_225.shape[0]/DEFAULT_FS:.1f}s) | orig_fs={fs_orig:.1f}Hz scale={scale:.0f}")

        if ad.startswith("darbe_zemin1_uzak"):
            atlanan.append(f"{csv_p.name} (taban gurultu seviyesinde: egite/val'e eklenmedi)")
            continue
        if ad.startswith("darbe_zemin1_yakin"):
            zemin1_pos_raw.append((csv_p.stem, acc_225))
        elif ad.startswith("gurultu_zemin1_"):
            zemin1_neg_raw.append((csv_p.stem, acc_225))
        elif ad.startswith("darbe_"):
            masa1_pos_raw.append((csv_p.stem, acc_225))
        elif ad.startswith("gurultu_"):
            masa1_neg_raw.append((csv_p.stem, acc_225))
            if ad.startswith("gurultu_179"):
                bos_taban = acc_225

    if bos_taban is None and masa1_neg_raw:
        bos_taban = masa1_neg_raw[0][1]

    # 2) Train kart masa1 pencereleri (4.0 sn = 900 örnek) + fiziksel çoğaltma
    win_train = DEFAULT_FS * 4
    hop_train = DEFAULT_FS * 1

    masa1_pos_wins: List[Tuple[str, np.ndarray]] = []
    for src_ad, acc in masa1_pos_raw:
        for w in _pencerelere_bol(acc, win_n=win_train, hop_n=hop_train, min_hp_peak_g=0.025, fs=DEFAULT_FS):
            masa1_pos_wins.append((src_ad, w))

    masa1_neg_wins: List[Tuple[str, np.ndarray]] = []
    for src_ad, acc in masa1_neg_raw:
        katsayi = 2 if "yurume" in src_ad.lower() else 1
        for w in _pencerelere_bol(acc, win_n=win_train, hop_n=hop_train, min_hp_peak_g=0.0, fs=DEFAULT_FS):
            for _ in range(katsayi):
                masa1_neg_wins.append((src_ad, w))

    impulses = _darbe_impulslari_cikar([acc for _, acc in masa1_pos_raw], fs=DEFAULT_FS, min_peak_g=0.04)
    if not impulses or bos_taban is None:
        raise RuntimeError("masa1 darbe impulsları veya boş taban kaydı bulunamadı.")

    # 2a) Train pozitifler: ~%50 gerçek masa1 rotasyon+ölçek, ~%50 zayıf/uzak ritmik sentez
    n_real_pos = min(args.hedef_kart_pos // 2, max(len(masa1_pos_wins) * 3, 180))
    for i in range(n_real_pos):
        src_ad, w = masa1_pos_wins[i % len(masa1_pos_wins)]
        aug = w.copy() if i < len(masa1_pos_wins) else random_3d_rotation(w, rng) * float(rng.uniform(0.5, 1.6))
        if i >= len(masa1_pos_wins):
            # Sadece HPF üstü salınımı ölçekleyip yerçekimini ~1g tutalım
            hp_w = highpass_filter(w, fs=DEFAULT_FS)
            dc_w = w - hp_w
            aug = random_3d_rotation(dc_w + hp_w * float(rng.uniform(0.5, 1.6)), rng)
        rel = f"clips/kart_masa1_pos_{i:04d}.npz"
        _kalibrasyon_ve_klip_kaydet(cikti / rel, aug)
        rows.append(
            {
                "filepath": rel,
                "label": "darbe_vurus",
                "split": "train",
                "location": "kart_masa1",
                "surface": "ahsap_masa",
                "distance_m": "1.0",
                "source": f"kart_t3:{src_ad}",
            }
        )
        sayac[("train", "darbe_vurus")] += 1

    n_weak_pos = args.hedef_kart_pos - n_real_pos
    for i in range(n_weak_pos):
        aug = _zayif_ritmik_darbe_sentezle(impulses, bos_taban, rng=rng, clip_n=win_train, fs=DEFAULT_FS)
        rel = f"clips/kart_masa1_zayif_pos_{i:04d}.npz"
        _kalibrasyon_ve_klip_kaydet(cikti / rel, aug)
        rows.append(
            {
                "filepath": rel,
                "label": "darbe_vurus",
                "split": "train",
                "location": "kart_masa1",
                "surface": "ahsap_masa",
                "distance_m": "2.0",
                "source": "kart_t3:zayif_ritmik_sentez",
            }
        )
        sayac[("train", "darbe_vurus")] += 1

    # 2b) Train negatifler: boş masa, yürüme, tek darbe, titreşim, hareket (rotasyon + ölçek)
    for i in range(args.hedef_kart_neg):
        src_ad, w = masa1_neg_wins[i % len(masa1_neg_wins)]
        if i < len(masa1_neg_wins):
            aug = w.copy()
        else:
            hp_w = highpass_filter(w, fs=DEFAULT_FS)
            dc_w = w - hp_w
            gain = float(rng.uniform(0.7, 1.35)) if "1796840458" in src_ad else float(rng.uniform(0.5, 1.6))
            aug = random_3d_rotation(dc_w + hp_w * gain, rng)
        rel = f"clips/kart_masa1_neg_{i:04d}.npz"
        _kalibrasyon_ve_klip_kaydet(cikti / rel, aug)
        rows.append(
            {
                "filepath": rel,
                "label": "arka_plan",
                "split": "train",
                "location": "kart_masa1",
                "surface": "ahsap_masa",
                "distance_m": "0.0",
                "source": f"kart_t3:{src_ad}",
            }
        )
        sayac[("train", "arka_plan")] += 1

    # 3) Val kart zemin1 pencereleri (2.0 sn = 450 örnek, ÇOĞALTMASIZ görülmemiş 2. yüzey)
    win_val = DEFAULT_FS * 2
    val_pos_idx = 0
    for src_ad, acc in zemin1_pos_raw:
        for w in _pencerelere_bol(acc, win_n=win_val, hop_n=int(round(1.25 * DEFAULT_FS)), min_hp_peak_g=0.025, fs=DEFAULT_FS):
            rel = f"clips/kart_zemin1_pos_{val_pos_idx:04d}.npz"
            _kalibrasyon_ve_klip_kaydet(cikti / rel, w)
            rows.append(
                {
                    "filepath": rel,
                    "label": "darbe_vurus",
                    "split": "val",
                    "location": "kart_zemin1",
                    "surface": "zemin_beton",
                    "distance_m": "0.5",
                    "source": f"kart_t3:{src_ad}",
                }
            )
            sayac[("val", "darbe_vurus")] += 1
            val_pos_idx += 1

    val_neg_idx = 0
    for src_ad, acc in zemin1_neg_raw:
        for w in _pencerelere_bol(acc, win_n=win_val, hop_n=DEFAULT_FS * 2, min_hp_peak_g=0.0, fs=DEFAULT_FS):
            rel = f"clips/kart_zemin1_neg_{val_neg_idx:04d}.npz"
            _kalibrasyon_ve_klip_kaydet(cikti / rel, w)
            rows.append(
                {
                    "filepath": rel,
                    "label": "arka_plan",
                    "split": "val",
                    "location": "kart_zemin1",
                    "surface": "zemin_beton",
                    "distance_m": "0.0",
                    "source": f"kart_t3:{src_ad}",
                }
            )
            sayac[("val", "arka_plan")] += 1
            val_neg_idx += 1

    # 4) Mevcut open_real (Zenodo 6813857 + CWRU) veri setini kendi split ve location'larıyla birleştir
    open_meta = open_dir / "metadata.csv"
    if not open_meta.is_file():
        raise FileNotFoundError(f"open_real metadata bulunamadı: {open_meta}")
    with open(open_meta, "r", encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            src_npz = open_dir / r["filepath"]
            dst_rel = f"clips/open_{Path(r['filepath']).name}"
            shutil.copy2(src_npz, cikti / dst_rel)
            rows.append(
                {
                    "filepath": dst_rel,
                    "label": r["label"],
                    "split": r["split"],
                    "location": r["location"],
                    "surface": r.get("surface", "open_real"),
                    "distance_m": r.get("distance_m", "0.5"),
                    "source": r.get("source", "open_real"),
                }
            )
            sayac[(r["split"].strip().lower(), r["label"].strip().lower())] += 1

    # Sızıntı denetimi ve metadata yazımı
    assert_no_location_leakage(rows, allow_shared=False)
    meta_out = cikti / "metadata.csv"
    fieldnames = ["filepath", "label", "split", "location", "surface", "distance_m", "source"]
    with open(meta_out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    ozet = {
        "toplam_klip": len(rows),
        "atlanan": atlanan,
        "impuls_sayisi": len(impulses),
        "splitler": {
            sp: {
                "arka_plan": sayac[(sp, "arka_plan")],
                "darbe_vurus": sayac[(sp, "darbe_vurus")],
                "toplam": sayac[(sp, "arka_plan")] + sayac[(sp, "darbe_vurus")],
            }
            for sp in ("train", "val", "test")
        },
        "sizinti_ortak_location": 0,
    }
    (cikti / "ozet.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== BIRLESIK IMU VERI SETI OZETI ===")
    print(json.dumps(ozet, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
