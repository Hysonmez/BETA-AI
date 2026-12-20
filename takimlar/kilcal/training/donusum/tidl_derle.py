"""ONNX'i TIDL (AM67A / J722S, Edge AI SDK 11.0) için derler ve isteğe bağlı olarak FP32 ile karşılaştırır.

Araç sürümü: TexasInstruments/edgeai-tidl-tools etiketi **11_00_08_00** (rel_11_00 dalının ucu). SDK 11.0 ile
eşleşir: sürüm tablosunda AM67A için "Processor SDK LINUX 11.00.00.08", T3'ün edgeai-tensorlab çatalındaki
benchmark aracı da 11.0 için bu sürümü kullanır. Kartta yama ürün yazılımı olmadığı için
c7x_firmware_version=11_00_00_00 kullanılır (varsayılan değer, ama açıkça yazılır).

Ortam (x86 PC / WSL, Python 3.10):
    onnxruntime_tidl-1.15.0 (software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_08_00/OSRT_TOOLS/...)
    TIDL_TOOLS_PATH=.../tidl_tools (TIDL_TOOLS/AM67A/tidl_tools.tar.gz), LD_LIBRARY_PATH=$TIDL_TOOLS_PATH

    # INT8 (temel)
    python tidl_derle.py --onnx model/efficientad_s.onnx --kalibrasyon kalib/ --cikti model/tidl_int8
    # 16 bit / elle karma hassasiyet (fark, kare, kanal ortalaması ve normalizasyon 16 bit) / otomatik karma
    python tidl_derle.py ... --bit 16
    python tidl_derle.py ... --bit 8 --16bit fark
    python tidl_derle.py ... --bit 8 --mixed 1.2
    # derlenmiş klasörü PC emülasyonunda FP32 ONNX ile karşılaştır
    python tidl_derle.py --onnx model/efficientad_s.onnx --cikti model/tidl_int8 --karsilastir goruntuler/

Kalibrasyon için yalnız EĞİTİM normalleri verilmeli (test görüntüleri değil). Ön işlem cikarim.py ile aynıdır:
RGB, 256x256 bilinear, float32 0..255, NCHW.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

GIRIS = 256
UZANTI = (".jpg", ".jpeg", ".png", ".bmp")


def goruntu_yollari(klasor: Path, sayi: int | None = None):
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTI)
    return yollar[:sayi] if sayi else yollar


def oku(p: Path) -> np.ndarray:
    img = Image.open(p).convert("RGB").resize((GIRIS, GIRIS), Image.BILINEAR)
    return np.asarray(img, np.float32).transpose(2, 0, 1)[None]


def fark_katmanlari(onnx_yol: Path) -> list[str]:
    """Fark/kare zincirindeki katmanların çıkış adları: Sub, Mul(x, x), ardındaki kanal ortalaması Conv'u ve
    harita normalizasyonu (Mul/Add). INT8'de en çok bozulması beklenen yerler bunlar."""
    import onnx
    g = onnx.load(str(onnx_yol)).graph
    tuketen: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            tuketen.setdefault(i, []).append(n)
    secilen: list[str] = []

    def ekle(n):
        if n.output[0] not in secilen:
            secilen.append(n.output[0])

    for n in g.node:
        if n.op_type == "Sub":
            ekle(n)
        if n.op_type == "Mul" and len(n.input) == 2 and n.input[0] == n.input[1]:
            ekle(n)
            # kare -> kanal ortalaması (1x1 Conv) -> *a -> +b -> (0.5*.. + 0.5*..)
            kuyruk = [n.output[0]]
            for _ in range(5):
                sonraki = [m for t in kuyruk for m in tuketen.get(t, [])
                           if m.op_type in ("Conv", "Mul", "Add")]
                for m in sonraki:
                    ekle(m)
                kuyruk = [m.output[0] for m in sonraki]
    return secilen


def derle(o):
    import onnx
    import onnxruntime as ort

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar or not Path(araclar, "tidl_model_import.so").exists():
        raise SystemExit("TIDL_TOOLS_PATH ayarlı değil ya da tidl_tools eksik (AM67A tidl_tools.tar.gz)")
    if o.cikti.exists():
        shutil.rmtree(o.cikti)
    o.cikti.mkdir(parents=True)
    # TIDL içe aktarıcı şekil bilgisi ister; şekil çıkarımı yapılmış kopya derlenir
    model = o.cikti.parent / (o.cikti.name + "_girdi.onnx")
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(str(o.onnx))), str(model))

    secenek = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(o.cikti),
        "tensor_bits": o.bit,
        "accuracy_level": o.dogruluk,
        "debug_level": o.hata_ayiklama,
        "advanced_options:calibration_frames": o.kalib_sayi,
        # accuracy_level=0'da da araç verilen sayıda yineleme koşturuyor (16 bitte yineleme başına ~20 dk); 1 yeter
        "advanced_options:calibration_iterations": o.yineleme if o.dogruluk != 0 else 1,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
    }
    if o.olcek_turu is not None:
        secenek["advanced_options:quantization_scale_type"] = o.olcek_turu
    on_alti: list[str] = []
    if o.on_alti_bit:
        on_alti = fark_katmanlari(o.onnx) if o.on_alti_bit == "fark" else o.on_alti_bit.split(",")
        secenek["advanced_options:output_feature_16bit_names_list"] = ",".join(on_alti)
        secenek["advanced_options:params_16bit_names_list"] = ",".join(on_alti)
    if o.yasak_tur:
        secenek["deny_list:layer_type"] = o.yasak_tur
    if o.yasak_ad:
        secenek["deny_list:layer_name"] = o.yasak_ad
    for kv in filter(None, o.ek.split(";")):
        k, v = kv.split("=", 1)
        secenek[k] = v
    if o.mixed and o.mixed > 1:
        secenek["advanced_options:mixed_precision_factor"] = o.mixed

    yollar = goruntu_yollari(o.kalibrasyon, o.kalib_sayi)
    if len(yollar) < o.kalib_sayi:
        print(f"UYARI: {o.kalib_sayi} kalibrasyon görüntüsü istendi, {len(yollar)} bulundu")
        secenek["advanced_options:calibration_frames"] = len(yollar)
    t0 = time.time()
    so = ort.SessionOptions()
    with StdoutYakala() as y:
        oturum = ort.InferenceSession(str(model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                      provider_options=[secenek, {}], sess_options=so)
    giris = oturum.get_inputs()[0].name
    for p in yollar:
        oturum.run(None, {giris: oku(p)})
    del oturum
    ozet = ozetle(o.cikti, model)
    ozet.update(dugum_sayilari(y.metin))
    ozet.update(secenekler={k: v for k, v in secenek.items() if k != "tidl_tools_path"},
                on_alti_bit_katmanlar=on_alti, kalibrasyon_sayisi=len(yollar),
                derleme_sn=round(time.time() - t0, 1), onnx=str(o.onnx))
    (o.cikti / "derleme_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in ozet.items() if k not in ("secenekler", "katmanlar")},
                     ensure_ascii=False, indent=1))


class StdoutYakala:
    """TIDL C kütüphanesinin stdout'a yazdığı satırları (alt grafik / düğüm sayısı) yakalar ve yine basar."""

    def __init__(self):
        import tempfile
        self.dosya = tempfile.TemporaryFile(mode="w+b")
        self.metin = ""

    def __enter__(self):
        import sys
        sys.stdout.flush()
        self.eski = os.dup(1)
        os.dup2(self.dosya.fileno(), 1)
        return self

    def __exit__(self, *a):
        import sys
        sys.stdout.flush()
        os.dup2(self.eski, 1)
        os.close(self.eski)
        self.dosya.seek(0)
        self.metin = self.dosya.read().decode(errors="ignore")
        sys.stdout.write(self.metin)
        sys.stdout.flush()


def dugum_sayilari(metin: str) -> dict:
    m = re.findall(r"subgraphs created are : (\d+), - Offloaded Nodes - (\d+), Total Nodes - (\d+)", metin)
    if not m:
        return {}
    a, b, c = (int(x) for x in m[-1])
    return {"ort_alt_grafik": a, "tidl_dugum": b, "toplam_dugum": c, "cpu_dugum_sayisi": c - b}


def ozetle(klasor: Path, model: Path) -> dict:
    """Alt grafik sayısı, TIDL katman türleri (layer_info / netLog), allowedNode.txt."""
    a = klasor / "allowedNode.txt"
    izinli = a.read_text().split() if a.exists() else []
    netlog = sorted(klasor.rglob("*_netLog.txt"))
    katmanlar: list[dict] = []
    if netlog:
        for satir in netlog[0].read_text(errors="ignore").splitlines():
            p = [x.strip() for x in satir.split("|")]
            if len(p) > 10 and p[0].isdigit():
                katmanlar.append({"no": int(p[0]), "tur": p[1], "cikis": p[2],
                                  "cikis_nchw": p[9].split()[-4:], "macs": int(p[10] or 0)})
    turler: dict[str, int] = {}
    for k in katmanlar:
        turler[k["tur"]] = turler.get(k["tur"], 0) + 1
    return {
        "alt_grafik_sayisi": len(sorted(klasor.glob("*_tidl_net.bin"))),
        "allowed_node_sayisi": int(izinli[0]) if izinli and izinli[0].isdigit() else len(izinli),
        "tidl_katman_sayisi": len(katmanlar),
        "tidl_katman_turleri": turler,
        "toplam_gmac": round(sum(k["macs"] for k in katmanlar) / 1e9, 2),
        "katmanlar": katmanlar,
    }


def yan_dosya(onnx_yol: Path) -> dict | None:
    """onnx_aktar.py --cikis ozellikler'in yazdığı sabitler (fark/kare CPU'da yapılacaksa)."""
    y = onnx_yol.with_suffix(".json")
    return json.loads(y.read_text()) if y.exists() else None


def cpu_haritalar(t, s, a, yan: dict):
    """Birlesik.forward'ın son işlemi (ozellikler çıkışı için): [harita, harita_st, harita_ae], 1x1x64x64."""
    k = yan["kanal"]
    d_st = t - s[:, :k]
    d_ae = a - s[:, k:]
    h_st = np.mean(d_st * d_st, axis=1, keepdims=True) * yan["st_a"] + yan["st_b"]
    h_ae = np.mean(d_ae * d_ae, axis=1, keepdims=True) * yan["ae_a"] + yan["ae_b"]
    return [0.5 * h_st + 0.5 * h_ae, h_st, h_ae]


def auroc(skor, etiket):
    skor, etiket = np.asarray(skor, np.float64), np.asarray(etiket)
    pos, neg = skor[etiket == 1], skor[etiket == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def kor(u, v):
    return float(np.corrcoef(u, v)[0, 1]) if np.std(u) > 0 and np.std(v) > 0 else float("nan")


def karsilastir(o):
    """Aynı görüntülerde ONNX FP32 (CPU) ile TIDL (PC emülasyonu) çıkışlarını karşılaştırır.
    Çıkışlar özellikse (yan .json varsa) haritalar iki taraf için de aynı CPU son işlemiyle hesaplanır."""
    import onnxruntime as ort
    model = o.cikti.parent / (o.cikti.name + "_girdi.onnx")
    if not model.exists():
        model = o.onnx
    yan = yan_dosya(o.onnx)
    fp = ort.InferenceSession(str(o.onnx), providers=["CPUExecutionProvider"])
    secenek = {"artifacts_folder": str(o.cikti), "debug_level": 0}
    with StdoutYakala() as y:
        ti = ort.InferenceSession(str(model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                  provider_options=[secenek, {}])
    ham_adlar = [x.name for x in fp.get_outputs()]
    harita_adlar = ["harita", "harita_st", "harita_ae"] if yan else ham_adlar
    giris = fp.get_inputs()[0].name
    yollar = goruntu_yollari(o.karsilastir, o.karsilastir_sayi)
    if o.dengeli:  # n* ve a* görüntülerinden eşit sayıda
        yollar = goruntu_yollari(o.karsilastir)
        n = [p for p in yollar if p.name.startswith("n")][: o.karsilastir_sayi // 2]
        a_ = [p for p in yollar if not p.name.startswith("n")][: o.karsilastir_sayi // 2]
        yollar = n + a_
    ham = {ad: {"kor": [], "bagil_mae": []} for ad in ham_adlar}
    har = {ad: {"mae": [], "kor": [], "aralik": [], "skor_fp": [], "skor_ti": []} for ad in harita_adlar}
    ms = []
    for i, p in enumerate(yollar):
        x = oku(p)
        a = fp.run(None, {giris: x})
        t0 = time.time()
        b = ti.run(None, {giris: x})
        ms.append((time.time() - t0) * 1000)
        for ad, u, v in zip(ham_adlar, a, b):
            u, v = u.astype(np.float64).ravel(), v.astype(np.float64).ravel()
            ham[ad]["kor"].append(kor(u, v))
            ham[ad]["bagil_mae"].append(float(np.abs(u - v).mean() / max(np.abs(u).mean(), 1e-12)))
        if yan:
            a, b = cpu_haritalar(*a, yan), cpu_haritalar(*b, yan)
        for ad, u, v in zip(harita_adlar, a, b):
            u, v = u.astype(np.float64).ravel(), v.astype(np.float64).ravel()
            s = har[ad]
            s["mae"].append(float(np.abs(u - v).mean()))
            s["kor"].append(kor(u, v))
            s["aralik"].append(float(u.max() - u.min()))
            s["skor_fp"].append(float(u.max()))
            s["skor_ti"].append(float(v.max()))
        print(f"[{i + 1}/{len(yollar)}] {p.name} {ms[-1] / 1000:.1f} sn  harita kor {har[harita_adlar[0]]['kor'][-1]:.4f}"
              f"  skor fp {har[harita_adlar[0]]['skor_fp'][-1]:.4f} ti {har[harita_adlar[0]]['skor_ti'][-1]:.4f}",
              flush=True)
    etiket = np.array([0 if p.name.startswith("n") else 1 for p in yollar])  # n*: normal, a*: kusurlu
    rapor = {"artefakt": str(o.cikti), "onnx": str(o.onnx), "son_islem": "cpu" if yan else "ag_icinde",
             "goruntu": len(yollar), "normal": int((etiket == 0).sum()), "kusurlu": int((etiket == 1).sum()),
             "emulasyon_ms_ort": round(float(np.mean(ms)), 1), **dugum_sayilari(y.metin),
             "ham_cikislar": {ad: {"kor_ort": float(np.nanmean(v["kor"])), "kor_min": float(np.nanmin(v["kor"])),
                                   "bagil_mae_ort": float(np.mean(v["bagil_mae"]))} for ad, v in ham.items()},
             "haritalar": {}, "dosyalar": [p.name for p in yollar]}
    for ad, s in har.items():
        sfp, sti = np.array(s["skor_fp"]), np.array(s["skor_ti"])
        rapor["haritalar"][ad] = {
            "ort_mutlak_fark": float(np.mean(s["mae"])),
            "ort_mutlak_fark_bagil": float(np.mean(s["mae"]) / max(np.mean(s["aralik"]), 1e-12)),
            "harita_korelasyon_ort": float(np.nanmean(s["kor"])),
            "harita_korelasyon_min": float(np.nanmin(s["kor"])),
            "goruntu_skoru_kor": kor(sfp, sti),
            "auroc_fp32": auroc(sfp, etiket), "auroc_tidl": auroc(sti, etiket),
            "skor_fp32": [round(float(v), 5) for v in sfp], "skor_tidl": [round(float(v), 5) for v in sti],
        }
    ozet = {k: v for k, v in rapor.items() if k not in ("dosyalar",)}
    for v in ozet["haritalar"].values():
        v.pop("skor_fp32"), v.pop("skor_tidl")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    (o.cikti / o.rapor_adi).write_text(json.dumps(rapor, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--onnx", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True, help="TIDL derleme (artifacts) klasörü")
    a.add_argument("--kalibrasyon", type=Path, help="yalnız EĞİTİM normalleri (test değil)")
    a.add_argument("--bit", type=int, default=8, choices=[8, 16, 32])
    a.add_argument("--16bit", dest="on_alti_bit", default="",
                   help="'fark': fark/kare/kanal ort./normalizasyon katmanları 16 bit; ya da virgüllü çıkış adları")
    a.add_argument("--mixed", type=float, default=0, help=">1: otomatik karma hassasiyet (mixed_precision_factor)")
    a.add_argument("--dogruluk", type=int, default=1, help="accuracy_level: 0 basit, 1 bias kalibrasyonu, 9 elle")
    a.add_argument("--olcek-turu", type=int, default=None,
                   help="quantization_scale_type: 0 2'nin kuvveti olmayan (varsayılan), 1 2'nin kuvveti, "
                        "4 asimetrik kanal başına")
    a.add_argument("--kalib-sayi", type=int, default=64)
    a.add_argument("--yasak-tur", default="", help="deny_list:layer_type (ör. Pad) -> ARM'da koşar")
    a.add_argument("--yasak-ad", default="", help="deny_list:layer_name (virgülle, çıkış tensör adları)")
    a.add_argument("--ek", default="", help="ek TIDL seçenekleri: anahtar=deger;anahtar=deger")
    a.add_argument("--yineleme", type=int, default=50, help="calibration_iterations (accuracy_level=1)")
    a.add_argument("--hata-ayiklama", type=int, default=1, help="debug_level")
    a.add_argument("--karsilastir", type=Path, default=None,
                   help="derleme yerine: bu klasördeki görüntülerde FP32 ile TIDL emülasyonunu karşılaştır "
                        "(adı n* normal, a* kusurlu)")
    a.add_argument("--karsilastir-sayi", type=int, default=20)
    a.add_argument("--dengeli", action="store_true", help="karşılaştırmada n*/a* görüntülerinden eşit sayıda al")
    a.add_argument("--rapor-adi", default="karsilastirma.json")
    o = a.parse_args()
    if o.karsilastir:
        karsilastir(o)
    else:
        if not o.kalibrasyon:
            a.error("--kalibrasyon gerekli")
        derle(o)


if __name__ == "__main__":
    main()
