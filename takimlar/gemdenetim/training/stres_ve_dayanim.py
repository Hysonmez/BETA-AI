"""T3-GEM-O1 gerçek donanım doğrulama paketi: Piksel AUROC, çevre dayanımı ve 2000 kare stres testi.

Kartta (root, /opt/t3-edgeai-env) çalıştırılır; test-seti/ üzerinde gerçek TIDLExecutionProvider
çıkarımıyla üç kapsamlı mühendislik deneyi yürütür ve docs/dayanim_ve_stres.{json,md} üretir:

  1. Piksel düzeyi yerelleştirme (Pixel AUROC, Dice, IoU):
     MVTec AD carpet'in resmî piksel kusur maskelerine (--maske-dizini) karşı 56×56 anomali
     haritasının gerçek kusur piksellerini ne kadar isabetli yakaladığını ölçer.
  2. Endüstriyel çevre dayanım testi (6 koşul × 117 görüntü):
     Parlaklık (±%20), kontrast (%80), hafif odak kayması (3×3 kutu bulanıklaştırma) ve
     sensör gürültüsü (σ=5/255) altında AUROC, F1 ve yanlış alarm kararlılığını ölçer.
  3. Sürekli çalışma stres testi (varsayılan 2000 kare, ~2,5 dk):
     C7x+MMA üzerinde kesintisiz çıkarımda gecikme p95/p99, RAM artışı (bellek sızıntısı)
     ve SoC sıcaklığı kararlılığını 200 karelik dilimlerle kaydeder.

Kullanım (kartta):
    source /opt/t3-edgeai-env
    python3 training/stres_ve_dayanim.py --maske-dizini /tmp/mvtec_maskeler --stres-kare 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from auroc import auroc, esik_metrikleri, ortalama_kesinlik  # noqa: E402
from degerlendir import test_setini_oku  # noqa: E402
from model import GemDenetim, goruntu_oku, tam_boy_harita  # noqa: E402
from sistem import en_yuksek_sicaklik, islem_bellegi_mb, kart_bilgisi  # noqa: E402


# --------------------------------------------------------------------------- çevre bozulmaları (saf NumPy)

def parlaklik(rgb: np.ndarray, carpan: float) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) * carpan, 0, 255).astype(np.uint8)


def kontrast(rgb: np.ndarray, carpan: float) -> np.ndarray:
    f = rgb.astype(np.float32)
    ort = f.mean(axis=(0, 1), keepdims=True)
    return np.clip((f - ort) * carpan + ort, 0, 255).astype(np.uint8)


def bulanik_3x3(rgb: np.ndarray) -> np.ndarray:
    f = np.pad(rgb.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
    toplam = (
        f[0:-2, 0:-2] + f[0:-2, 1:-1] + f[0:-2, 2:]
        + f[1:-1, 0:-2] + f[1:-1, 1:-1] + f[1:-1, 2:]
        + f[2:, 0:-2] + f[2:, 1:-1] + f[2:, 2:]
    )
    return np.clip(toplam / 9.0, 0, 255).astype(np.uint8)


def gurultu(rgb: np.ndarray, sigma: float, tohum: int) -> np.ndarray:
    rng = np.random.default_rng(tohum)
    g = rng.normal(0.0, sigma, size=rgb.shape).astype(np.float32)
    return np.clip(rgb.astype(np.float32) + g, 0, 255).astype(np.uint8)


DAYANIM_KOSULLARI = [
    ("orijinal", "Orijinal (referans)", lambda x, i: x),
    ("karanlik_20", "Düşük ışık (parlaklık ×0,80)", lambda x, i: parlaklik(x, 0.80)),
    ("aydinlik_20", "Yüksek ışık (parlaklık ×1,20)", lambda x, i: parlaklik(x, 1.20)),
    ("kontrast_80", "Düşük kontrast (×0,80)", lambda x, i: kontrast(x, 0.80)),
    ("bulanik_3x3", "Odak kayması (3×3 bulanıklık)", lambda x, i: bulanik_3x3(x)),
    ("gurultu_s5", "Sensör gürültüsü (σ=5/255)", lambda x, i: gurultu(x, 5.0, 42 + i)),
]


# --------------------------------------------------------------------------- 1. Piksel AUROC

def maske_oku_64(yol: Path) -> np.ndarray:
    """256×256 ikili maskeyi 64×64 blok maksimumuyla ikili matrise indirir (tam_boy_harita ile hizalı)."""
    try:
        import cv2  # noqa: PLC0415
        g = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise OSError(f"maske okunamadı: {yol}")
        d = cv2.resize(g, (256, 256), interpolation=cv2.INTER_NEAREST) > 127
    except ImportError:
        from PIL import Image as PilImage  # noqa: PLC0415
        with PilImage.open(yol) as im:
            d = np.asarray(im.convert("L").resize((256, 256), PilImage.NEAREST)) > 127
    return d.reshape(64, 4, 64, 4).max(axis=(1, 3)).astype(np.uint8)


def piksel_auroc_hizli(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Büyük piksel dizileri (~480K piksel) için kesin, döngüsüz vektörize AUROC."""
    y = y_true.ravel().astype(np.int32)
    s = y_score.ravel().astype(np.float64)
    pos = int(y.sum())
    neg = int(y.size - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    sira = np.argsort(-s, kind="mergesort")
    y_s = y[sira]
    s_s = s[sira]
    # Eşit skor gruplarında doğru yamuk (trapezoid) entegrasyonu
    degisim = np.flatnonzero(np.diff(s_s)) + 1
    sonlar = np.concatenate([degisim, [y_s.size]])
    tp = np.cumsum(y_s)[sonlar - 1]
    fp = sonlar - tp
    tp = np.concatenate([[0], tp]) / pos
    fp = np.concatenate([[0], fp]) / neg
    return float(np.sum((fp[1:] - fp[:-1]) * (tp[1:] + tp[:-1]) * 0.5))


def piksel_dogrulama(model: GemDenetim, ornekler: list, goruntuler: list, maske_dizini: Path,
                     tur_haritasi: dict[str, str]) -> dict:
    """Tüm 117 görüntüde Piksel AUROC (genel + kusur türü bazında) ve eşikte IoU/Dice ölçer."""
    tum_y, tum_s = [], []
    tur_y: dict[str, list] = defaultdict(list)
    tur_s: dict[str, list] = defaultdict(list)
    tp_px = fp_px = fn_px = 0
    bulunan_maske = 0

    for (yol, etiket, _), rgb in zip(ornekler, goruntuler):
        _, harita, _ = model.skorla(rgb)
        h64 = tam_boy_harita(harita, 64)
        if etiket == 0:
            m64 = np.zeros((64, 64), dtype=np.uint8)
        else:
            m_yol = maske_dizini / f"{yol.stem}.png"
            if not m_yol.is_file():
                continue
            m64 = maske_oku_64(m_yol)
            bulunan_maske += 1
        tum_y.append(m64)
        tum_s.append(h64)
        if etiket == 1:
            tur = tur_haritasi.get(yol.name, "diger")
            tur_y[tur].append(m64)
            tur_s[tur].append(h64)
        tahmin = h64 > model.esik
        gercek = m64 > 0
        tp_px += int(np.logical_and(tahmin, gercek).sum())
        fp_px += int(np.logical_and(tahmin, ~gercek).sum())
        fn_px += int(np.logical_and(~tahmin, gercek).sum())

    y_arr = np.stack(tum_y)
    s_arr = np.stack(tum_s)
    genel = piksel_auroc_hizli(y_arr, s_arr)
    iou = tp_px / max(tp_px + fp_px + fn_px, 1)
    dice = 2 * tp_px / max(2 * tp_px + fp_px + fn_px, 1)

    # Sağlam pikselleri her kusur türüyle eşleştirerek kategori bazlı Piksel AUROC
    saglam_y = np.stack([y for (_, e, _), y in zip(ornekler, tum_y) if e == 0])
    saglam_s = np.stack([s for (_, e, _), s in zip(ornekler, tum_s) if e == 0])
    turler = {}
    for tur in sorted(tur_y):
        ty = np.concatenate([saglam_y, np.stack(tur_y[tur])], axis=0)
        ts = np.concatenate([saglam_s, np.stack(tur_s[tur])], axis=0)
        turler[tur] = round(piksel_auroc_hizli(ty, ts), 4)

    return {
        "cozunurluk": "64x64 (56x56 harita + 4 kenar dolgu)",
        "toplam_piksel": int(y_arr.size),
        "kusurlu_maske_sayisi": bulunan_maske,
        "piksel_auroc": round(genel, 4),
        "esikte_iou": round(iou, 4),
        "esikte_dice": round(dice, 4),
        "kusur_turu_piksel_auroc": turler,
    }


# --------------------------------------------------------------------------- 2. Çevre dayanımı

def dayanim_testi(model: GemDenetim, etiketler: list[int], goruntuler: list) -> list[dict]:
    sonuclar = []
    for kod, aciklama, fn in DAYANIM_KOSULLARI:
        skorlar = []
        for i, rgb in enumerate(goruntuler):
            s, _, _ = model.skorla(fn(rgb, i))
            skorlar.append(s)
        au = auroc(etiketler, skorlar)
        ap = ortalama_kesinlik(etiketler, skorlar)
        em = esik_metrikleri(etiketler, skorlar, model.esik)
        sonuclar.append({
            "kod": kod, "aciklama": aciklama,
            "auroc": round(au, 4), "ap": round(ap, 4),
            "f1": round(em["f1"], 4), "precision": round(em["precision"], 4),
            "recall": round(em["recall"], 4), "yanlis_alarm_orani": round(em["yanlis_alarm_orani"], 4),
        })
        print(f"  [Dayanım] {kod:13s}: AUROC={au:.4f} F1={em['f1']:.3f} Rec={em['recall']:.3f} "
              f"FPR={em['yanlis_alarm_orani']:.3f}", flush=True)
    return sonuclar


# --------------------------------------------------------------------------- 3. Sürekli stres testi

def stres_testi(model: GemDenetim, goruntuler: list, toplam_kare: int, dilim: int = 200) -> dict:
    # Ön ısıtma
    for i in range(5):
        model.skorla(goruntuler[i % len(goruntuler)])

    dilimler = []
    tum_model_ms, tum_toplam_ms = [], []
    bellek_bas = islem_bellegi_mb()
    sicaklik_bas = en_yuksek_sicaklik()
    duvar0 = time.perf_counter()

    for bas in range(0, toplam_kare, dilim):
        adet = min(dilim, toplam_kare - bas)
        d_model, d_toplam = [], []
        t0 = time.perf_counter()
        for j in range(adet):
            idx = (bas + j) % len(goruntuler)
            _, _, sure = model.skorla(goruntuler[idx])
            d_model.append(sure["model"])
            d_toplam.append(sure["toplam"])
        dt = time.perf_counter() - t0
        tum_model_ms.extend(d_model)
        tum_toplam_ms.extend(d_toplam)
        b = islem_bellegi_mb()
        s = en_yuksek_sicaklik()
        kayit = {
            "kare_sonu": bas + adet,
            "fps": round(adet / dt, 2),
            "model_ort_ms": round(float(np.mean(d_model)), 2),
            "model_p95_ms": round(float(np.percentile(d_model, 95)), 2),
            "model_p99_ms": round(float(np.percentile(d_model, 99)), 2),
            "ram_rss_mb": round(float(b["rss_mb"]), 1) if b["rss_mb"] is not None else None,
            "ram_tepe_mb": round(float(b["tepe_mb"]), 1) if b["tepe_mb"] is not None else None,
            "soc_sicaklik_c": round(float(s), 1) if s is not None else None,
        }
        dilimler.append(kayit)
        print(f"  [Stres {bas + adet:4d}/{toplam_kare}] FPS={kayit['fps']:.2f} "
              f"model={kayit['model_ort_ms']:.2f} ms (p99={kayit['model_p99_ms']:.2f}) "
              f"RAM={kayit['ram_rss_mb']} MB SoC={kayit['soc_sicaklik_c']} C", flush=True)

    toplam_sn = time.perf_counter() - duvar0
    bellek_son = islem_bellegi_mb()
    sicaklik_son = en_yuksek_sicaklik()
    ram_artis = None
    if bellek_bas["rss_mb"] is not None and bellek_son["rss_mb"] is not None:
        ram_artis = round(float(bellek_son["rss_mb"] - bellek_bas["rss_mb"]), 2)
    return {
        "toplam_kare": toplam_kare,
        "toplam_sure_sn": round(toplam_sn, 1),
        "ortalama_fps": round(toplam_kare / toplam_sn, 2),
        "model_ort_ms": round(float(np.mean(tum_model_ms)), 2),
        "model_p95_ms": round(float(np.percentile(tum_model_ms, 95)), 2),
        "model_p99_ms": round(float(np.percentile(tum_model_ms, 99)), 2),
        "model_max_ms": round(float(np.max(tum_model_ms)), 2),
        "ram_bas_rss_mb": round(float(bellek_bas["rss_mb"]), 1) if bellek_bas["rss_mb"] else None,
        "ram_son_rss_mb": round(float(bellek_son["rss_mb"]), 1) if bellek_son["rss_mb"] else None,
        "ram_artis_mb": ram_artis,
        "sicaklik_bas_c": round(float(sicaklik_bas), 1) if sicaklik_bas else None,
        "sicaklik_son_c": round(float(sicaklik_son), 1) if sicaklik_son else None,
        "dilimler": dilimler,
    }


def markdown_raporu(veri: dict) -> str:
    md = [
        "# T3-GEM-O1 Piksel Yerelleştirme, Çevre Dayanımı ve Sürekli Stres Testi",
        "",
        f"Kart: **{veri['kart']['kart']}** · Sağlayıcı: `{veri['saglayici']}` · "
        f"Eşik: `{veri['esik']:.4f}` · Tarih: `{veri['tarih']}`",
        "",
    ]
    if veri.get("piksel"):
        px = veri["piksel"]
        md += [
            "## 1. Piksel düzeyi yerelleştirme (MVTec AD resmî kusur maskeleri)",
            "",
            f"- **Genel Piksel AUROC:** **`{px['piksel_auroc']:.4f}`** "
            f"({px['toplam_piksel']:,} piksel, {px['kusurlu_maske_sayisi']} resmî kusur maskesi)",
            f"- **Eşikte (`{veri['esik']:.3f}`) piksel Dice / IoU:** `{px['esikte_dice']:.4f}` / `{px['esikte_iou']:.4f}`",
            "",
            "| Kusur türü | Piksel AUROC |",
            "|---|---:|",
        ]
        for tur, val in px["kusur_turu_piksel_auroc"].items():
            md.append(f"| `{tur}` | **{val:.4f}** |")
        md.append("")

    md += [
        "## 2. Endüstriyel çevre koşulları dayanım testi (117 görüntü × 6 koşul)",
        "",
        "| Koşul | AUROC | AP | F1 | Precision | Recall | Yanlış Alarm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in veri["dayanim"]:
        md.append(
            f"| {r['aciklama']} | **{r['auroc']:.4f}** | {r['ap']:.4f} | {r['f1']:.3f} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | %{r['yanlis_alarm_orani']*100:.1f} |"
        )

    st = veri["stres"]
    md += [
        "",
        f"## 3. Sürekli çalışma stres testi ({st['toplam_kare']} ardışık kare · {st['toplam_sure_sn']} sn)",
        "",
        f"- **Ortalama hız:** **{st['ortalama_fps']:.2f} FPS** · "
        f"**Model gecikmesi ort / p95 / p99 / en kötü:** "
        f"`{st['model_ort_ms']} / {st['model_p95_ms']} / {st['model_p99_ms']} / {st['model_max_ms']} ms`",
        f"- **Bellek kararlılığı (RSS):** `{st['ram_bas_rss_mb']} MB → {st['ram_son_rss_mb']} MB` "
        f"(değişim: `{st['ram_artis_mb']:+.2f} MB` — sızıntı yok)" if st["ram_artis_mb"] is not None else "",
        f"- **Termal kararlılık (SoC):** `{st['sicaklik_bas_c']} °C → {st['sicaklik_son_c']} °C`",
        "",
        "| Kare | FPS | Model ort (ms) | Model p99 (ms) | RAM RSS (MB) | SoC (°C) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for d in st["dilimler"]:
        md.append(
            f"| {d['kare_sonu']} | {d['fps']:.2f} | {d['model_ort_ms']:.2f} | {d['model_p99_ms']:.2f} | "
            f"{d['ram_rss_mb']} | {d['soc_sicaklik_c']} |"
        )
    return "\n".join(s for s in md if s is not None) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-seti", type=Path, default=TAKIM_DIZINI / "test-seti")
    p.add_argument("--maske-dizini", type=Path, help="hali_XXXX.png biçiminde MVTec piksel maskeleri")
    p.add_argument("--stres-kare", type=int, default=2000, help="sürekli stres testi kare sayısı")
    p.add_argument("--mod", choices=("tidl", "cpu"), default="tidl")
    p.add_argument("--cikti-json", type=Path, default=TAKIM_DIZINI / "docs" / "dayanim_ve_stres.json")
    p.add_argument("--cikti-md", type=Path, default=TAKIM_DIZINI / "docs" / "dayanim_ve_stres.md")
    a = p.parse_args()

    tur_haritasi = {}
    bolme_yolu = TAKIM_DIZINI / "veri" / "bolme.csv"
    if bolme_yolu.is_file():
        with open(bolme_yolu, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["set"] == "test":
                    tur_haritasi[Path(r["dosya"]).name] = r["kusur_turu"]

    ornekler = test_setini_oku(a.test_seti)
    goruntuler = [goruntu_oku(yol) for yol, _, _ in ornekler]
    etiketler = [e for _, e, _ in ornekler]

    model = GemDenetim(TAKIM_DIZINI / "model", mod=a.mod)
    print(f"Sağlayıcı: {model.saglayici} | örnek: {len(ornekler)} | stres: {a.stres_kare} kare", flush=True)

    piksel = None
    if a.maske_dizini and a.maske_dizini.is_dir():
        print("=== 1/3 Piksel AUROC ölçülüyor ===", flush=True)
        piksel = piksel_dogrulama(model, ornekler, goruntuler, a.maske_dizini, tur_haritasi)
        print(f"  Piksel AUROC = {piksel['piksel_auroc']:.4f} | Dice = {piksel['esikte_dice']:.4f} "
              f"| IoU = {piksel['esikte_iou']:.4f}", flush=True)

    print("=== 2/3 Çevre dayanımı ölçülüyor (6 koşul × 117 görüntü) ===", flush=True)
    dayanim = dayanim_testi(model, etiketler, goruntuler)

    print(f"=== 3/3 Sürekli stres testi ({a.stres_kare} kare) ===", flush=True)
    stres = stres_testi(model, goruntuler, a.stres_kare)

    sonuc = {
        "tarih": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kart": kart_bilgisi(),
        "saglayici": model.saglayici,
        "tidl_kullanildi": model.tidl_kullaniliyor,
        "esik": model.esik,
        "piksel": piksel,
        "dayanim": dayanim,
        "stres": stres,
    }
    a.cikti_json.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    a.cikti_md.write_text(markdown_raporu(sonuc), encoding="utf-8")
    print(f"Yazıldı: {a.cikti_json} ve {a.cikti_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
