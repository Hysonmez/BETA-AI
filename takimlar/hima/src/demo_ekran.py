import argparse, os, sys, time
from pathlib import Path

if os.path.exists("/opt/t3-edgeai-env") and not os.environ.get("_T3_ENV_LOADED"):
    os.environ["_T3_ENV_LOADED"] = "1"
    args_str = " ".join(f"\"{a}\"" for a in sys.argv)
    os.execvp("bash", ["bash", "-c", f"source /opt/t3-edgeai-env 2>/dev/null; exec {sys.executable} {args_str}"])

import cv2

KOK = Path("/home/gemstone/challenge-01/takimlar/hima/src")
sys.path.insert(0, str(KOK))

from cizim import ciz
from dedektor import Dedektor
from roi import roi_ciz, roi_maskesi, roi_oku
from takipci import Takipci, takip_ayarlari
from yogunluk import YogunlukOlcer

def kamera_ac(kaynak_str: str, genislik: int, yukseklik: int):
    if kaynak_str.isdigit():
        cap = cv2.VideoCapture(int(kaynak_str), cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(kaynak_str))
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, True
    return cv2.VideoCapture(kaynak_str), False

def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--kaynak", default="0")
    a.add_argument("--genislik", type=int, default=640)
    a.add_argument("--yukseklik", type=int, default=480)
    a.add_argument("--cihaz", choices=["otomatik", "tidl", "cpu"], default="tidl")
    a.add_argument("--roi", type=Path, default=KOK.parent / "model" / "roi.json")
    a.add_argument("--roi-adi", default="tumu")
    ay = a.parse_args()

    model_yolu = ay.model.expanduser().resolve()
    if not model_yolu.exists():
        print(f"HATA: Model bulunamadi: {model_yolu}", file=sys.stderr, flush=True)
        return 1

    model_klasor = model_yolu.parent if model_yolu.is_file() else model_yolu
    model_adi = model_klasor.name if model_yolu.name == "model.onnx" else model_yolu.stem

    dedektor = Dedektor(model_klasor, guven_esigi=0.1, cihaz=ay.cihaz)
    ozet = dedektor.ozet()
    print(f"[{model_adi}] {ozet}", flush=True)
    if "TIDL" not in ozet.upper():
        print("UYARI: TIDL aktif degil! Donanim hizlandirici baslatilamadi, cikiliyor...", file=sys.stderr, flush=True)
        return 1

    cokgenler = roi_oku(ay.roi).get(ay.roi_adi)
    takipci = Takipci(**takip_ayarlari(model_klasor, False))
    fb = open("/dev/fb0", "wb")

    aktif_kaynak = str(ay.kaynak)
    cap, canli_mi = kamera_ac(aktif_kaynak, ay.genislik, ay.yukseklik)
    if not cap.isOpened() and canli_mi:
        for idx in (1, 2):
            cap, canli_mi = kamera_ac(str(idx), ay.genislik, ay.yukseklik)
            if cap.isOpened():
                aktif_kaynak = str(idx)
                break
    if not cap.isOpened():
        print(f"HATA: Kamera/kaynak acilamadi: {ay.kaynak}", file=sys.stderr, flush=True)
        fb.close()
        return 1

    print(f"[{model_adi}] Kaynak acildi: {aktif_kaynak} ({int(cap.get(3))}x{int(cap.get(4))})", flush=True)
    olcer = YogunlukOlcer(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0)
    son = time.perf_counter()
    anlik_fps = 0.0
    i = 0

    try:
        while True:
            ok, g = cap.read()
            if not ok:
                if canli_mi:
                    time.sleep(0.01)
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, g = cap.read()
                if not ok:
                    break
            H, W = g.shape[:2]
            tespit = dedektor(g)
            tespit = tespit[roi_maskesi(tespit, cokgenler, W, H)]
            izler = takipci.guncelle(tespit)
            yog = olcer.olc(takipci.gorunen_izler(), W, H)

            simdi = time.perf_counter()
            anlik_fps = 0.9 * anlik_fps + 0.1 * (1.0 / max(simdi - son, 1e-6)) if anlik_fps else 1.0 / max(simdi - son, 1e-6)
            son = simdi

            out = ciz(g, izler, yog, anlik_fps)
            roi_ciz(out, cokgenler)

            etiket = f"MODEL: {model_adi}"
            (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            x0 = max(10, out.shape[1] - tw - 24)
            cv2.rectangle(out, (x0 - 8, 10), (x0 + tw + 8, 18 + th + 8), (0, 0, 0), -1)
            cv2.putText(out, etiket, (x0, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

            fb_out = cv2.cvtColor(cv2.resize(out, (1024, 600)), cv2.COLOR_BGR2BGRA)
            fb.seek(0)
            fb.write(fb_out.tobytes())
            fb.flush()

            if i % 30 == 0:
                arac_s = yog["arac_sayisi"]
                durum_s = yog["durum"]
                print(f"[{model_adi}] kare {i}: {arac_s} arac, durum {durum_s}, {anlik_fps:.1f} FPS", flush=True)
            i += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        fb.close()
    return 0

if __name__ == "__main__":
    sys.exit(main())
