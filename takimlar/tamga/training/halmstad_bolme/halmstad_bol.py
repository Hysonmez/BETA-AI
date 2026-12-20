"""Halmstad (Svanström) görünür ışık videolarını VİDEO bazında ikiye böler (A seçeneği, 18 Ara 2026).
- test yarısı: eski test-seti kuralıyla (dron videosundan etiketli karelerin %20/%50/%80'i, diğerlerinden orta kare) → YOLO test-seti/
- eğitim yarısı: dron videolarından her 5. etiketli kare, kuş/uçak/helikopterden her 10. kare (boş etiket) → COCO json + jpg
Bölme sınıf bazında ELLE TANIMLI BLOKLAR (aşağıda BLOK). Hiçbir video iki tarafta birden yoktur; doğrulama bloğu tur seçimi içindir.
Kullanım: halmstad_bol.py <Video_V klasörü> <çıktı> [--yalniz-liste]"""
import os, sys, json, random
from pathlib import Path
V, CIK = Path(sys.argv[1]), Path(sys.argv[2]); YALNIZ = "--yalniz-liste" in sys.argv
ETIKETSIZ = {"V_DRONE_106", "V_DRONE_107"}  # dron görünüyor, etiket yok (eski kurulumda da atlanmıştı)
videolar = {}
for f in sorted(V.glob("V_*.mp4")):
    ad = f.stem; s = ad.split("_")[1]
    if ad in ETIKETSIZ: continue
    videolar.setdefault(s, []).append(ad)
# BLOK bölmesi (Buğra şartları, 18 Ara): ardışık numaralar ve aynı YouTube kanalı (SK678387: uçak 38–48, helikopter
# 19–56) aynı tarafta; sınırlarda 1 video atılır; dron tipi (F450 / Hubsan / Phantom) iki tarafta da var.
# Kaynak: Data/Video_dataset_description.xlsx (konum/tarih yok; tip, mesafe, internet kaynağı var).
def ar(a, b): return list(range(a, b + 1))
BLOK = {  # Buğra (Aracı B) SIFT + homografi sahne eşleştirmesiyle düzeltilmiş bölme, #5 18 Ara 09:47Z
    "DRONE":      {"egitim": ar(1, 44) + [102], "dogrulama": ar(45, 53), "test": ar(54, 101) + ar(103, 105) + ar(108, 114), "atilan": [106, 107]},
    "AIRPLANE":   {"egitim": [1, 3, 4, 5, 6, 8, 14] + ar(38, 48), "dogrulama": [2, 7] + ar(9, 13), "test": ar(15, 37) + ar(49, 59), "atilan": []},
    "BIRD":       {"egitim": ar(1, 19) + [48], "dogrulama": ar(20, 23), "test": ar(25, 47) + ar(49, 51), "atilan": [24]},
    "HELICOPTER": {"egitim": ar(19, 49), "dogrulama": ar(50, 56), "test": ar(1, 18) + ar(57, 61), "atilan": []},
}
bolme = {}
for s, d in BLOK.items():
    for yer, nolar in d.items():
        for n in nolar:
            ad = f"V_{s}_{n:03d}"
            if yer != "atilan" and ad in sum(videolar.values(), []): bolme[ad] = yer
CIK.mkdir(parents=True, exist_ok=True)
(CIK / "bolme.json").write_text(json.dumps(bolme, indent=0, sort_keys=True))
for s, l in sorted(videolar.items()):
    print(s, {y: sum(bolme.get(a) == y for a in l) for y in ("egitim", "dogrulama", "test")}, "atılan", sum(a not in bolme for a in l))
if YALNIZ: sys.exit()
import av
from mcos_decoder import load_groundtruth
def kareler(yol, istenen):
    c = av.open(str(yol)); out = {}
    for i, f in enumerate(c.decode(video=0)):
        if i in istenen: out[i] = f.to_image()
        if i > max(istenen): break
    c.close(); return out
ts = CIK / "test-seti"; (ts / "goruntuler").mkdir(parents=True, exist_ok=True); (ts / "etiketler").mkdir(exist_ok=True)
(ts / "siniflar.txt").write_text("dron\n")
eg = CIK / "egitim_kareler"; eg.mkdir(exist_ok=True)
coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "dron"}]}
say = {"test": 0, "egitim": 0, "egitim_kutu": 0}
for ad, yer in sorted(bolme.items()):
    hedef = "test" if yer == "test" else "egitim"
    s = ad.split("_")[1]; c = av.open(str(V / f"{ad}.mp4")); n = c.streams.video[0].frames; c.close()
    b = load_groundtruth(str(V / f"{ad}_LABELS.mat")) if s == "DRONE" else None
    etiketli = [i for i in range(min(n, len(b))) if b[i] is not None] if b is not None else []
    if yer == "test":
        sec = [etiketli[int(len(etiketli) * p)] for p in (0.2, 0.5, 0.8)] if s == "DRONE" else [n // 2]
    elif yer == "dogrulama":  # tur seçimi için daha çok kare (bu videolar testte değil)
        sec = etiketli[::10] if s == "DRONE" else list(range(0, n, 20))
    else:
        sec = etiketli[::5] if s == "DRONE" else list(range(0, n, 10))
    for i, im in kareler(V / f"{ad}.mp4", set(sec)).items():
        W, H = im.size; isim = f"{ad.lower()}_k{i:04d}"
        kutu = None
        if s == "DRONE":
            x, y, w, h = b[i]; x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h); kutu = (x0, y0, x1, y1)
        if yer in ("test", "dogrulama"):
            ts = CIK / ("test-seti" if yer == "test" else "dogrulama-seti"); (ts / "goruntuler").mkdir(parents=True, exist_ok=True); (ts / "etiketler").mkdir(exist_ok=True); (ts / "siniflar.txt").write_text("dron\n")
            im.save(ts / "goruntuler" / f"{isim}.jpg", quality=95)
            (ts / "etiketler" / f"{isim}.txt").write_text(f"0 {(kutu[0]+kutu[2])/2/W:.6f} {(kutu[1]+kutu[3])/2/H:.6f} {(kutu[2]-kutu[0])/W:.6f} {(kutu[3]-kutu[1])/H:.6f}\n" if kutu else "")
            say[yer] = say.get(yer, 0) + 1
        else:
            im.save(eg / f"{isim}.jpg", quality=95); iid = len(coco["images"]) + 1
            coco["images"].append({"id": iid, "file_name": f"egitim_kareler/{isim}.jpg", "width": W, "height": H})
            if kutu:
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": iid, "category_id": 1,
                                            "bbox": [kutu[0], kutu[1], kutu[2] - kutu[0], kutu[3] - kutu[1]],
                                            "area": (kutu[2] - kutu[0]) * (kutu[3] - kutu[1]), "iscrowd": 0}); say["egitim_kutu"] += 1
            say["egitim"] += 1
(CIK / "halmstad_egitim.json").write_text(json.dumps(coco))
print(say)
