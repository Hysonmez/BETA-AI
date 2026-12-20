"""Sağlamlık + eşik ölçümü (Pi CPU), paket [e] tidl16 grafı CPUExecutionProvider ile (TIDL'siz, FP32).
Aşama 1: doğrulama 90 normal (egitim_dogrulama_ayir 0.1 tohum 0, 512 px q92) -> asama 'dogrulama'
Aşama 2: test-seti/ 60 görüntü (dosyalar birebir) temiz -> 'testseti_temiz'
Aşama 3: bozulmalar; görüntüler dengeli sırada (dahil N, hariç N, dahil A, hariç A, ...), her görüntüde tüm koşullar.
Ön işlem: orijinal -> uzun kenar 512 bilinear -> bozulma -> JPEG q92 (jpeg koşulunda q50/q30) -> 256 bilinear."""
import argparse, csv, os, io, json, random, sys, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import onnxruntime as ort

PAKET = Path(os.environ.get("PAKET", "."))  # takım klasörü
TS = PAKET / "test-seti"
sys.path.insert(0, str(PAKET / "src"))
from cikarim import HibritOturum, cpu_harita, buyut, GIRIS  # noqa
VISA = Path(os.environ.get("VISA", "visa"))  # VisA kökü
KOSUL = ["temiz", "parlak+20", "parlak-20", "parlak+40", "parlak-40", "kontrast0.7", "kontrast1.3",
         "bulanik1", "bulanik2", "gurultu10", "jpeg50", "jpeg30", "don+2", "don-2", "otele+8", "otele-8"]

def kucult(img):
    o = 512 / max(img.size)
    return img.resize((round(img.width * o), round(img.height * o)), Image.BILINEAR)

def jpeg(img, q):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")

def yansit(img, f):
    p = 48; a = np.pad(np.asarray(img), ((p, p), (p, p), (0, 0)), mode="reflect")
    return f(Image.fromarray(a)).crop((p, p, p + img.width, p + img.height))

def boz(img, k, rng):
    q = 92
    if k.startswith("parlak"): img = ImageEnhance.Brightness(img).enhance(1 + int(k[6:]) / 100)
    elif k.startswith("kontrast"): img = ImageEnhance.Contrast(img).enhance(float(k[8:]))
    elif k.startswith("bulanik"): img = img.filter(ImageFilter.GaussianBlur(float(k[7:])))
    elif k.startswith("gurultu"):
        a = np.asarray(img, np.float32) + rng.normal(0, float(k[7:]), (img.height, img.width, 3))
        img = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
    elif k.startswith("jpeg"): q = int(k[4:])
    elif k.startswith("don"):
        d = float(k[3:]); img = yansit(img, lambda x: x.rotate(d, Image.BILINEAR))
    elif k.startswith("otele"):
        s = int(k[5:]); img = yansit(img, lambda x: x.transform(x.size, Image.AFFINE, (1, 0, -s, 0, 1, -s), Image.BILINEAR))
    return jpeg(img, q)

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pcb", required=True); a.add_argument("--isp", type=int, default=1)
    a.add_argument("--cikti", type=Path, required=True); a.add_argument("--sinir", type=int, default=0)
    o = a.parse_args()
    md = PAKET / "model" / f"tidl16_{o.pcb}"
    yan = json.loads((md / "efficientad_s.json").read_text())
    so = ort.SessionOptions(); so.intra_op_num_threads = o.isp; so.inter_op_num_threads = 1
    ac = lambda f: ort.InferenceSession(str(md / f), so, providers=["CPUExecutionProvider"])
    parca = json.loads((md / "efficientad_s_parcalar.json").read_text())
    ot = HibritOturum([ac("efficientad_s.onnx")] + [ac(p[0]) for p in parca], ac("efficientad_s_arm.onnx"),
                      [1] + [p[2] if len(p) > 2 else 1 for p in parca])
    giris = ot.get_inputs()[0].name
    def skor(img):
        x = np.asarray(img.resize((GIRIS, GIRIS), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None]
        return float(buyut(np.asarray(cpu_harita(*ot.run(None, {giris: x}), yan), np.float32)).max())
    yapilan = set()
    if o.cikti.exists():
        yapilan = {(r[0], r[1], r[5]) for r in csv.reader(o.cikti.open())}
    f = o.cikti.open("a", newline=""); w = csv.writer(f)
    def kaydet(asama, ad, kaynak, etiket, dahil, kosul, s):
        w.writerow([asama, ad, kaynak, etiket, dahil, kosul, round(s, 5)]); f.flush()
    tum = list(csv.DictReader(open(VISA / "split_csv/1cls.csv")))
    t0 = time.time()
    # 1) doğrulama
    normal = [r for r in tum if r["object"] == o.pcb and r["split"] == "train" and r["label"] == "normal"]
    r_ = list(normal); random.Random(0).shuffle(r_); dogr = sorted(r_[:max(1, int(len(r_) * 0.1))], key=lambda r: r["image"])
    for i, r in enumerate(dogr):
        ad = f"{o.pcb}_v{i:03d}"
        if ("dogrulama", ad, "temiz") in yapilan: continue
        kaydet("dogrulama", ad, r["image"], 0, 0, "temiz", skor(jpeg(kucult(Image.open(VISA / r["image"]).convert("RGB")), 92)))
    print(o.pcb, "dogrulama bitti", f"{time.time()-t0:.0f}s", flush=True)
    # 2) test-seti temiz (dosyalar birebir)
    kaynaklar = json.loads((TS / "kaynak.json").read_text())["ornekler"]
    ts_kaynak = {}
    for e in kaynaklar:
        ad = e.get("ad") or e.get("dosya") or e.get("goruntu")
        ts_kaynak[Path(str(ad)).stem] = e["kaynak"]
    for q in sorted((TS / "goruntuler").glob(f"{o.pcb}_*.jpg")):
        if ("testseti_temiz", q.stem, "temiz") in yapilan: continue
        et = int((np.asarray(Image.open(TS / "maskeler" / f"{q.stem}.png")) == 1).any())
        kaydet("testseti_temiz", q.stem, ts_kaynak.get(q.stem, "?"), et, 1, "temiz", skor(Image.open(q).convert("RGB")))
    print(o.pcb, "testseti bitti", f"{time.time()-t0:.0f}s", flush=True)
    # 3) bozulmalar
    ts_set = set(ts_kaynak.values())
    test = [r for r in tum if r["object"] == o.pcb and r["split"] == "test"]
    rnd = random.Random(2026)
    gr = {}
    for d in (1, 0):
        for l in ("normal", "anomaly"):
            g = [r for r in test if (r["image"] in ts_set) == bool(d) and r["label"] == l]; rnd.shuffle(g); gr[(d, l)] = g
    sira = []
    for i in range(100):
        for key in ((1, "normal"), (0, "normal"), (1, "anomaly"), (0, "anomaly")):
            if i < len(gr[key]): sira.append((key[0], gr[key][i]))
    if o.sinir: sira = sira[:o.sinir]
    for i, (d, r) in enumerate(sira):
        img = kucult(Image.open(VISA / r["image"]).convert("RGB"))
        rng = np.random.default_rng(zlib.crc32(r["image"].encode()))
        for k in KOSUL:
            if ("bozulma", r["image"], k) in yapilan: continue
            kaydet("bozulma", r["image"], r["image"], int(r["label"] == "anomaly"), d, k, skor(boz(img, k, rng)))
        if i % 4 == 3: print(o.pcb, "bozulma", i + 1, len(sira), f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
