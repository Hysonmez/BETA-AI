"""modeller/ altındaki ONNX modellerini AM67A (C7x) için TIDL ile derler ve emülasyonda doğrular.

Her model için:
  1. Derleme + 8 bit kalibrasyon (TIDLCompilationProvider)
  2. Emülasyonda çıkarım (TIDLExecutionProvider) ve aynı girdide CPU (kayan nokta) çıkarımı
  3. İki çıktının karşılaştırması: kuantizasyonun modeli bozup bozmadığına dair ilk işaret

Ortam: edgeai-tidl-tools setup.sh sonrası (TIDL_TOOLS_PATH, SOC). Girdi: 0-255 BGR, NCHW float32
(YOLOX'un beklediği biçim). Kalibrasyon görüntüleri: kalibrasyon/ klasörü ya da TI'ın test görüntüleri.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as rt
from PIL import Image

KOK = Path(__file__).resolve().parent
TIDL = os.environ["TIDL_TOOLS_PATH"]
KALIBRASYON = int(os.environ.get("TIDL_KALIBRASYON") or 48)  # kare: 16 FRED + 16 DUT + 16 Halmstad eğitim karesi (hepsinde drone var)
# Yalnız hız denemesi için kısaltılabilir (TIDL_KALIBRASYON, TIDL_KALIB_TUR); doğruluk ölçülecekse 48 / 3.
DOGRULAMA = 64  # kare: 32 FRED val + 16 DUT test + 16 Halmstad val (dogrulama/, ad öneki kaynağı gösterir)


def kaynak(ad: str) -> str:
    return "dut" if ad.startswith("dut_") else "halmstad" if ad.startswith("halm_") else "fred"


def goruntuler(boyut: int, adet: int, klasor: str = "kalibrasyon", adlar: list | None = None) -> list[np.ndarray]:
    yollar = sorted(glob.glob(str(KOK / klasor / "*.jpg")))
    if adlar is not None:
        adlar.extend(Path(y).name for y in yollar[:adet])
    yollar += sorted(glob.glob(str(KOK / "edgeai-tidl-tools" / "test_data" / "*.jpg")))
    cikti = []
    for y in yollar[:adet]:
        im = Image.open(y).convert("RGB").resize((boyut, boyut))
        a = np.asarray(im, np.float32)[:, :, ::-1]  # RGB -> BGR
        cikti.append(np.ascontiguousarray(a.transpose(2, 0, 1)[None]))
    if not cikti:
        rng = np.random.default_rng(0)
        cikti = [rng.uniform(0, 255, (1, 3, boyut, boyut)).astype(np.float32) for _ in range(adet)]
    print(f"kalibrasyon görüntüsü: {len(cikti)} ({'gerçek' if yollar else 'rastgele'})")
    # Derleyici, calibration_frames kadar çalıştırma görmeden yapıtları yazmıyor: eksikse tekrarla
    while len(cikti) < adet:
        cikti.append(cikti[len(cikti) % max(1, len(cikti))])
    return cikti[:adet]


def kutular(cikis: np.ndarray, boyut: int, esik: float = 0.3) -> list:
    """YOLOX ham kafa çıktısını [N, 5+C] çözer: güveni eşiği geçen kutular (x1, y1, x2, y2), basit NMS."""
    izgaralar, adimlar = [], []
    for s in (8, 16, 32):
        n = boyut // s
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        izgaralar.append(np.stack([xv, yv], -1).reshape(-1, 2))
        adimlar.append(np.full((n * n, 1), s))
    g, st = np.concatenate(izgaralar), np.concatenate(adimlar)
    xy = (cikis[:, :2] + g) * st
    wh = np.exp(np.clip(cikis[:, 2:4], -10, 10)) * st
    skor = cikis[:, 4] * cikis[:, 5:].max(1)
    sec = skor >= esik
    b = np.concatenate([xy - wh / 2, xy + wh / 2], 1)[sec]
    sira = np.argsort(-skor[sec])
    kalan = []
    for i in sira:
        if all(iou(b[i], b[j]) < 0.65 for j in kalan):
            kalan.append(i)
    return [b[i] for i in kalan]


def birlestir(cikislar: list, logit: bool = False) -> np.ndarray:
    """Model çıkışlarını [N, 5+C]'ye çevirir. Desteklenen düzenler:
    tek çıkış [1, N, 5+C]; iki çıkış kutu [1, N, 4] + skor [1, N, 1+C];
    ayrı çıkışlar (her ölçek için kutu, güven, sınıf; logit=True ise güven/sınıf sigmoid'siz)."""
    if len(cikislar) == 1:
        return cikislar[0][0]
    if len(cikislar) == 2:
        return np.concatenate([cikislar[0][0], cikislar[1][0]], 1)
    sig = (lambda t: 1 / (1 + np.exp(-t))) if logit else (lambda t: t)
    parcalar = []
    for i in range(0, len(cikislar), 3):
        r, o, c = cikislar[i:i + 3]
        p = np.concatenate([r, sig(o), sig(c)], 1)  # [1, 5+C, H, W]
        parcalar.append(p.reshape(1, p.shape[1], -1).transpose(0, 2, 1)[0])
    return np.concatenate(parcalar)


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    k = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)


def katman_16bit(model: Path, onekler: str) -> str:
    """Elle karma hassasiyet (29.11.2026; otomatik karma TI aracında kayan nokta kalibrasyonunda çöküyor).
    onekler: virgüllü modül adları (ör. "stem,dark2,reg_preds"). Düğüm adında "/<önek>" geçen her Conv'un
    TIDL katman adı döner: Conv'u Relu izliyorsa (TIDL ikisini birleştirir) Relu çıkışı, yoksa Conv çıkışı."""
    import onnx
    g = onnx.load(str(model)).graph
    tuketen = {}
    for n in g.node:
        for i in n.input:
            tuketen.setdefault(i, []).append(n)
    secim = [o.strip() for o in onekler.split(",") if o.strip()]
    adlar = []
    for n in g.node:
        if n.op_type != "Conv" or not any(f"/{o}/" in n.name or n.name.startswith(f"/{o}.") or f"/{o}." in n.name
                                          for o in secim):
            continue
        sonraki = tuketen.get(n.output[0], [])
        adlar.append(sonraki[0].output[0] if len(sonraki) == 1 and sonraki[0].op_type == "Relu" else n.output[0])
    print(f"16 bit katman: {len(adlar)} ({onekler})")
    return ",".join(adlar)


def secenekler(artifacts: Path, model: Path | None = None) -> dict:
    """Ortam değişkenleri (iş akışı matrisinden): TIDL_BITS (8/16), TIDL_16BIT_CIKIS (virgüllü tensör adları:
    yalnızca bu katmanların çıkışı 16 bit, gerisi 8 bit), TIDL_16BIT_ONEK (elle karma: bu modüllerin hem
    ağırlıkları hem çıkışları 16 bit)."""
    ek = {}
    if os.environ.get("TIDL_16BIT_CIKIS"):
        ek["advanced_options:output_feature_16bit_names_list"] = os.environ["TIDL_16BIT_CIKIS"]
    if os.environ.get("TIDL_16BIT_ONEK") and model is not None:
        adlar = katman_16bit(model, os.environ["TIDL_16BIT_ONEK"])
        ek["advanced_options:params_16bit_names_list"] = adlar
        ek["advanced_options:output_feature_16bit_names_list"] = adlar
    # Otomatik karma hassasiyet (yalnız 8 bitte): TIDL hassas katmanları kendisi seçip 16 bit bırakır;
    # değer izin verilen yavaşlama oranı (1.2 = 8 bitin %20 fazlası). 25.11.2026.
    if os.environ.get("TIDL_KARMA"):
        ek["advanced_options:mixed_precision_factor"] = float(os.environ["TIDL_KARMA"])
    # Çok çekirdekli çıkarım (AM67A'da 2 C7x): inference_mode 0 varsayılan, 1 yüksek verim, 2 düşük gecikme.
    # Ek TIDL seçenekleri (29.11.2026, PTQ ayarları): TIDL_EK='{"accuracy_level": 9, "advanced_options:...": 1}'
    # Varsayılanların ve yukarıdakilerin üstüne yazılır.
    if os.environ.get("TIDL_EK"):
        ek["__ek__"] = json.loads(os.environ["TIDL_EK"])
    if os.environ.get("TIDL_KIP"):
        ek["advanced_options:inference_mode"] = int(os.environ["TIDL_KIP"])
        ek["advanced_options:num_cores"] = int(os.environ.get("TIDL_CEKIRDEK", "2"))
    ust = ek.pop("__ek__", {})
    return {
        **ek,
        "tidl_tools_path": TIDL,
        "artifacts_folder": str(artifacts),
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": int(os.environ.get("TIDL_BITS", "8")),
        "debug_level": 1,
        "max_num_subgraphs": 16,
        "deny_list": "",
        "accuracy_level": int(os.environ.get("TIDL_DOGRULUK") or 1),  # 0: sapma düzeltmesi yok
        "advanced_options:calibration_frames": KALIBRASYON,
        "advanced_options:calibration_iterations": int(os.environ.get("TIDL_KALIB_TUR") or 3),
        **ust,
    }


def derle(model: Path, cikti: Path):
    """TIDL derlemesi. TI'ın örneği gibi çıkarımdan AYRI bir süreçte çalıştırılmalı:
    aynı süreçte derlemeden sonra TIDLExecutionProvider açmak çöküyor (21.11.2026)."""
    artifacts = cikti / model.stem / "artifacts"
    if artifacts.exists():
        shutil.rmtree(artifacts)
    artifacts.mkdir(parents=True)
    shutil.copy(model, cikti / model.stem / model.name)
    girdi = rt.InferenceSession(str(model), providers=["CPUExecutionProvider"]).get_inputs()[0]
    veriler = goruntuler(girdi.shape[-1], KALIBRASYON)
    if girdi.type == "tensor(uint8)":  # uint8 girişli model (araclar/onnx_uint8_giris.py)
        veriler = [v.astype(np.uint8) for v in veriler]
    so = rt.SessionOptions()
    so.log_severity_level = 3
    print(f"\n===== {model.name}: derleme =====", flush=True)
    s = rt.InferenceSession(str(model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                            provider_options=[secenekler(artifacts, model), {}], sess_options=so)
    for v in veriler:
        s.run(None, {girdi.name: v})


def dogrula(model: Path, cikti: Path) -> dict:
    artifacts = cikti / model.stem / "artifacts"
    girdi = rt.InferenceSession(str(model), providers=["CPUExecutionProvider"]).get_inputs()[0]
    boyut = girdi.shape[-1]
    adlar: list = []
    veriler = goruntuler(boyut, DOGRULAMA, "dogrulama", adlar)
    if girdi.type == "tensor(uint8)":
        veriler = [v.astype(np.uint8) for v in veriler]
    so = rt.SessionOptions()
    so.log_severity_level = 3
    print(f"\n===== {model.name}: emülasyon ve CPU karşılaştırması =====", flush=True)
    s_tidl = rt.InferenceSession(str(model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                 provider_options=[secenekler(artifacts), {}], sess_options=so)
    s_cpu = rt.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    logit = "logit" in model.stem
    farklar, iliskiler = [], []
    eslesen = cpu_toplam = tidl_toplam = 0
    guven_fark = []
    kaynaklar: dict = {}
    for ad, v in zip(adlar, veriler):
        a = birlestir(s_tidl.run(None, {girdi.name: v}), logit)
        b = birlestir(s_cpu.run(None, {girdi.name: v}), logit)
        farklar.append(float(np.abs(a - b).max()))
        iliskiler.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
        guven_fark.append(float(np.abs(a[:, 4] - b[:, 4]).max()))
        ka, kb = kutular(a, boyut), kutular(b, boyut)
        e = sum(1 for x in kb if any(iou(x, y) >= 0.5 for y in ka))
        cpu_toplam += len(kb)
        tidl_toplam += len(ka)
        eslesen += e
        k = kaynaklar.setdefault(kaynak(ad), {"goruntu": 0, "cpu_tespit": 0, "tidl_tespit": 0, "eslesen": 0})
        k["goruntu"] += 1
        k["cpu_tespit"] += len(kb)
        k["tidl_tespit"] += len(ka)
        k["eslesen"] += e
    alt = sorted(p.name for p in artifacts.glob("subgraph_*_tidl_net.bin"))
    sonuc = {
        "model": model.name,
        "tensor_bits": int(os.environ.get("TIDL_BITS", "8")),
        "cikis_16bit": os.environ.get("TIDL_16BIT_CIKIS", ""),
        "karma": os.environ.get("TIDL_KARMA", ""),
        "onek_16bit": os.environ.get("TIDL_16BIT_ONEK", ""),
        "ek": os.environ.get("TIDL_EK", ""),
        "kip": os.environ.get("TIDL_KIP", ""),
        "girdi_boyutu": boyut,
        "tidl_alt_grafik_sayisi": len(alt),
        "en_buyuk_mutlak_fark": max(farklar),
        "ortalama_korelasyon": float(np.mean(iliskiler)),
        "guvende_en_buyuk_fark": max(guven_fark),
        "tespit_karsilastirma": {
            "goruntu": len(veriler),
            "cpu_tespit": cpu_toplam,
            "tidl_tespit": tidl_toplam,
            "cpu_tespitlerinden_tidlde_de_olan": eslesen,
        },
        "kaynak_bazinda": kaynaklar,
    }
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return sonuc


def main():
    """Kullanım: derle_ozel.py derle|dogrula [model_adı.onnx]  (her aşama ayrı süreçte çalıştırılır).
    Model adı verilmezse modeller/ altındaki hepsi."""
    asama = sys.argv[1] if len(sys.argv) > 1 else "derle"
    cikti = KOK / "ozel-artifacts"
    cikti.mkdir(exist_ok=True)
    modeller = sorted((KOK / "modeller").glob(sys.argv[2] if len(sys.argv) > 2 else "*.onnx"))
    if not modeller:
        sys.exit("modeller/ altında ONNX yok")
    if asama == "derle":
        for m in modeller:
            derle(m, cikti)
    else:
        sonuclar = [dogrula(m, cikti) for m in modeller]
        (cikti / "ozet.json").write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
