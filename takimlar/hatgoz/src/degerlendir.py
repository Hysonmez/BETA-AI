#!/usr/bin/env python3
"""
HATGOZ degerlendirme betigi.  Juri kendi T3 Gemstone O1 kartinda
olcum/calistir.py -> degerlendir.sh uzerinden bunu calistirir.

  - Modeli TIDL ile C7x + MMA uzerinde kosturur.
  - TIDL acilmazsa SESSIZCE CPU'ya DUSMEZ, hata verip cikar.  Sessiz
    dusus olsaydi sonuc dogru gorunur ama hizlandirici hic kullanilmamis
    olurdu ve bunu kimse fark etmezdi.
  - sonuc.json ve tahmin maskelerini $CIKTI_DIZINI altina yazar.

Metrikler (test-seti/ uzerinde, 512x512 model cozunurlugunde, TOPLU):
  mIoU            (boru IoU + arka plan IoU) / 2   -> metrik_degeri
  boru IoU        toplam kesisim / toplam birlesim
  arka plan IoU, boru Dice, piksel dogrulugu       -> ek_metrikler
  TOPLU: kesisim ve birlesim butun karelerde toplanip bir kez bolunur.
  Kare basina hesaplayip ortalamak yanlis olur: borusuz bir karede 0/0 cikar.
  Degeri 255 olan maske pikselleri yok sayilir (test seti bicimi).

Hiz:
  fps, gecikme    model cikarimi: hazir girdi tensoru -> cikti (C7x + MMA)
  uctan_uca_*     diskten 2704x1520 JPEG okuma + kucultme + normalizasyon
                  + cikarim + argmax (A53 + C7x)

CPU karsilastirmasi (HATGOZ_CPU_KARE, varsayilan 5; 0 kapatir):
  ayni ONNX modeli A53 uzerinde CPU ile kosar; hizlanma ve C7x/CPU maske
  uyumu ek_metrikler'e yazilir.  Basarisiz olursa degerlendirme etkilenmez.

ON ISLEME SOZLESMESI: ORT ve STD, egitimdeki training/veri.py ile BIREBIR
AYNI olmak zorunda.  Degistirirsen model hata vermez, maskeler sacmalar.
"""
import glob
import json
import os
import sys
import time

import numpy as np
from PIL import Image

GIRDI = 512
ORT_ = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD_ = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
BORU = 1
YOK_SAY = 255
UZANTILAR = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")

KOK = os.path.dirname(os.path.abspath(__file__))
TAKIM = os.path.dirname(KOK) if os.path.basename(KOK) == "src" else KOK

TEST_SETI = os.environ.get("TEST_SETI") or os.path.join(TAKIM, "test-seti")
CIKTI = os.environ.get("CIKTI_DIZINI") or os.path.join(TAKIM, "cikti")
MODEL = os.path.join(TAKIM, "model", "model.onnx")
ARTIFACTS = os.path.join(TAKIM, "model", "artifacts")


def on_isle(yol):
    im = Image.open(yol).convert("RGB").resize((GIRDI, GIRDI), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32) / 255.0
    g = (g - ORT_) / STD_
    return np.ascontiguousarray(g.transpose(2, 0, 1)[None], dtype=np.float32)


def maske_oku(yol):
    im = Image.open(yol)
    a = np.array(im if im.mode in ("L", "P") else im.convert("L"), dtype=np.uint8)
    if a.shape != (GIRDI, GIRDI):
        a = np.array(Image.fromarray(a).resize((GIRDI, GIRDI), Image.NEAREST))
    return a


def sonlu(x, basamak=6):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, basamak) if np.isfinite(f) else None


def oran(pay, payda, bos=1.0):
    # payda 0: ne gercekte ne tahminde o sinif var; kusursuz uyum.  NaN yazilamaz.
    return pay / payda if payda > 0 else bos


def main():
    os.makedirs(CIKTI, exist_ok=True)
    tahmin_dizini = os.path.join(CIKTI, "tahminler")
    os.makedirs(tahmin_dizini, exist_ok=True)

    for yol, ad in ((MODEL, "model/model.onnx"), (ARTIFACTS, "model/artifacts")):
        if not os.path.exists(yol):
            sys.exit(f"HATA: {ad} bulunamadi ({yol})")
    if not glob.glob(os.path.join(ARTIFACTS, "*tidl_net.bin")):
        sys.exit(f"HATA: {ARTIFACTS} icinde *_tidl_net.bin yok")

    g_dizin = os.path.join(TEST_SETI, "goruntuler")
    m_dizin = os.path.join(TEST_SETI, "maskeler")
    yollar = sorted(sum((glob.glob(os.path.join(g_dizin, u)) for u in UZANTILAR), []))
    if not yollar:
        sys.exit(f"HATA: test goruntusu yok ({g_dizin})")
    print(f"test seti : {len(yollar)} kare   ({TEST_SETI})")

    import onnxruntime as ort
    saglayicilar = ort.get_available_providers()
    print(f"saglayici : {saglayicilar}")
    if "TIDLExecutionProvider" not in saglayicilar:
        sys.exit("HATA: TIDLExecutionProvider yok. Hizlandirici olmadan olcum yapmiyoruz.")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    oturum = ort.InferenceSession(
        MODEL, sess_options=so,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"tidl_tools_path": "", "artifacts_folder": ARTIFACTS}, {}])
    if "TIDLExecutionProvider" not in oturum.get_providers():
        sys.exit("HATA: oturum TIDL'e baglanmadi, sessizce CPU'ya dustu.")
    ad_girdi = oturum.get_inputs()[0].name
    print(f"TIDL oturumu acildi: {oturum.get_providers()}\n")

    n_cpu = max(0, int(os.environ.get("HATGOZ_CPU_KARE", "5") or 0))
    cpu_ornekleri = []

    bk = bb = 0              # boru:     kesisim, birlesim
    ak = ab = 0              # arka plan: kesisim, birlesim
    dogru = gecerli = 0
    uctan_uca, saf = [], []
    eksik_maske = 0

    for i, yol in enumerate(yollar):
        t0 = time.perf_counter()
        x = on_isle(yol)
        t1 = time.perf_counter()
        y = oturum.run(None, {ad_girdi: x})[0]
        t2 = time.perf_counter()
        tahmin = y[0].argmax(axis=0).astype(np.uint8)
        t3 = time.perf_counter()

        if i > 0:                                   # ilk kare isinma
            uctan_uca.append((t3 - t0) * 1000.0)
            saf.append((t2 - t1) * 1000.0)
        if n_cpu and len(cpu_ornekleri) <= n_cpu:
            cpu_ornekleri.append((x, tahmin))

        kok = os.path.splitext(os.path.basename(yol))[0]
        Image.fromarray(tahmin).save(os.path.join(tahmin_dizini, kok + ".png"))

        m_yol = next((os.path.join(m_dizin, kok + u) for u in (".png", ".PNG")
                      if os.path.exists(os.path.join(m_dizin, kok + u))), None)
        if m_yol is None:
            eksik_maske += 1
            continue

        m = maske_oku(m_yol)
        gec = m != YOK_SAY
        tb, gb = (tahmin == BORU) & gec, (m == BORU) & gec
        ta, ga = (tahmin != BORU) & gec, (m != BORU) & gec
        bk += int((tb & gb).sum())
        bb += int((tb | gb).sum())
        ak += int((ta & ga).sum())
        ab += int((ta | ga).sum())
        dogru += int((((tahmin == BORU) == (m == BORU)) & gec).sum())
        gecerli += int(gec.sum())

        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(yollar)}")

    boru_iou = oran(bk, bb)
    arka_iou = oran(ak, ab)
    miou = (boru_iou + arka_iou) / 2.0
    dice = oran(2 * bk, bb + bk)
    piksel = oran(dogru, gecerli)

    s = np.asarray(saf if saf else [0.0])
    u = np.asarray(uctan_uca if uctan_uca else [0.0])
    saf_ort, saf_p95 = float(s.mean()), float(np.percentile(s, 95))
    u_ort, u_p95 = float(u.mean()), float(np.percentile(u, 95))

    # ---- isteğe bağlı CPU karşılaştırması (A53, aynı ONNX)
    cpu = {}
    if n_cpu and len(cpu_ornekleri) > 1:
        try:
            print(f"\nCPU karsilastirmasi: {len(cpu_ornekleri) - 1} kare, A53 uzerinde ...")
            oc = ort.InferenceSession(MODEL, sess_options=so, providers=["CPUExecutionProvider"])
            ad_cpu = oc.get_inputs()[0].name
            sureler, uyum = [], []
            for j, (x, t_c7x) in enumerate(cpu_ornekleri):
                t0 = time.perf_counter()
                yc = oc.run(None, {ad_cpu: x})[0]
                dt = (time.perf_counter() - t0) * 1000.0
                if j > 0:
                    sureler.append(dt)
                uyum.append(float(((yc[0].argmax(axis=0) == BORU) == (t_c7x == BORU)).mean()))
            cpu_ort = float(np.mean(sureler))
            cpu = {
                "cpu_cikarim_ort_ms": cpu_ort,
                "hizlanma_kat": cpu_ort / saf_ort if saf_ort > 0 else None,
                "cpu_c7x_maske_uyumu": float(np.mean(uyum)),
                "cpu_ornek_sayisi": float(len(sureler)),
            }
            del oc
        except Exception as e:  # noqa: BLE001  CPU karsilastirmasi asla degerlendirmeyi bozmamali
            print(f"UYARI: CPU karsilastirmasi yapilamadi: {e}")

    ek = {
        "boru_IoU": boru_iou,
        "arka_plan_IoU": arka_iou,
        "boru_Dice": dice,
        "piksel_dogrulugu": piksel,
        "uctan_uca_ort_ms": u_ort,
        "uctan_uca_p95_ms": u_p95,
        "uctan_uca_fps": 1000.0 / u_ort if u_ort > 0 else None,
        "toplam_kesisim_piksel": float(bk),
        "toplam_birlesim_piksel": float(bb),
        "hizlandirici_C7x": 1.0,
        **cpu,
    }
    if eksik_maske:
        ek["maskesi_eksik_kare"] = float(eksik_maske)
    ek = {k: sonlu(v) for k, v in ek.items() if sonlu(v) is not None}

    sonuc = {
        "metrik_adi": "mIoU",
        "metrik_degeri": sonlu(miou),
        "fps": sonlu(1000.0 / saf_ort if saf_ort > 0 else None, 3),
        "gecikme_ort_ms": sonlu(saf_ort, 3),
        "gecikme_p95_ms": sonlu(saf_p95, 3),
        "ornek_sayisi": len(yollar),
        "ek_metrikler": ek,
    }
    sonuc = {k: v for k, v in sonuc.items() if v is not None}

    hedef = os.path.join(CIKTI, "sonuc.json")
    with open(hedef, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 52}")
    print(f"  mIoU             {miou:.4f}   <-- bildirilen metrik")
    print(f"  boru IoU         {boru_iou:.4f}   ({bk} / {bb})")
    print(f"  arka plan IoU    {arka_iou:.4f}")
    print(f"  boru Dice        {dice:.4f}")
    print(f"  piksel dogrulugu {piksel:.4f}")
    print(f"  cikarim (C7x)    {saf_ort:.2f} ms   p95 {saf_p95:.2f}   {1000.0 / max(saf_ort, 1e-9):.2f} fps")
    print(f"  uctan uca        {u_ort:.2f} ms   p95 {u_p95:.2f}")
    if cpu:
        print(f"  CPU (A53)        {cpu['cpu_cikarim_ort_ms']:.1f} ms   "
              f"hizlanma {cpu['hizlanma_kat']:.1f}x   maske uyumu {100 * cpu['cpu_c7x_maske_uyumu']:.1f} %")
    print(f"{'=' * 52}")
    print(f"yazildi: {hedef}")


if __name__ == "__main__":
    main()
