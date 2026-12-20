"""CVAT'ta insan tarafından düzeltilmiş kampüs karelerini bir veri seti klasörüne yeni kaynak (KAMPUS) olarak ekler.

Girdi:
  <paket>/goruntuler/*.jpg, <paket>/secim.json      (cesitli_alt_kume.py çıktısı; CVAT kare sırası = secim.json sırası)
  <cvat_etiket.json>  GET /api/tasks/<id>/annotations çıktısı (çokgenler)
  <cvat_siniflar.json> GET /api/labels?task_id=<id> çıktısı
Çıktı (veri seti klasörüne):
  images/<bolum>/kampus_<ad>.jpg (960x600), masks/<bolum>/kampus_<ad>.png (0-7, etiketsiz = 255)
  meta/kayitlar_kampus.jsonl, meta/kampus_raporu.json
Maske: çokgenler büyükten küçüğe boyanır (CVAT'taki tüm şekillerin z_order'ı 0; içteki parçalar üste gelir).
Bölünme: kareler zaman sırasında 10'luk bloklara ayrılır, --val-bloklar doğrulamaya gider. Blok = sızıntı grubu.
Sonrasında: sonlandir.py <veri_seti> ve kontrol.py çalıştırılmalı.

Kullanım:
  python kampus_ekle.py <veri_seti> <paket> <cvat_etiket.json> <cvat_siniflar.json>
         --cikar 8,44,45 --val-bloklar 3,8 --video kayit_15-53-25 --cvat-gorev 5
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from siniflar import BELIRSIZ, N, SINIFLAR  # noqa: E402

W, H = 960, 600


def alan(p):
    x, y = np.array(p[0::2]), np.array(p[1::2])
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("veri_seti")
    ap.add_argument("paket")
    ap.add_argument("cvat_etiket")
    ap.add_argument("cvat_siniflar")
    ap.add_argument("--cikar", default="", help="veri setine alınmayacak CVAT kare numaraları")
    ap.add_argument("--cikar-neden", default="{}", help='JSON: {"8": "yüz görünüyor", ...}')
    ap.add_argument("--val-bloklar", default="3,8")
    ap.add_argument("--blok", type=int, default=10)
    ap.add_argument("--video", required=True)
    ap.add_argument("--cvat-gorev", type=int, required=True)
    arg = ap.parse_args()

    vs, paket = Path(arg.veri_seti), Path(arg.paket)
    jsonl = vs / "meta" / "kayitlar_kampus.jsonl"
    if jsonl.exists():
        raise SystemExit(f"zaten var: {jsonl} (iki kez eklenmesin)")
    adlar = json.loads((paket / "secim.json").read_text())["secilen"]
    sinif_no = {l["id"]: SINIFLAR.index(l["name"]) for l in json.load(open(arg.cvat_siniflar))["results"]}
    sekiller = json.load(open(arg.cvat_etiket))["shapes"]
    if any(s["type"] != "polygon" for s in sekiller):
        raise SystemExit(f"çokgen olmayan şekil var: {Counter(s['type'] for s in sekiller)}")
    if len({s["z_order"] for s in sekiller}) != 1:
        raise SystemExit("z_order farklı şekiller var: boyama sırası yeniden düşünülmeli")
    cikar = {int(x) for x in arg.cikar.split(",") if x}
    val_blok = {int(x) for x in arg.val_bloklar.split(",") if x}

    kayitlar, sayim = [], Counter()
    for i, ad in enumerate(adlar):
        if i in cikar:
            continue
        bolum = "val" if i // arg.blok in val_blok else "train"
        rgb = Image.open(paket / "goruntuler" / f"{ad}.jpg").convert("RGB")
        m = Image.new("L", rgb.size, BELIRSIZ)
        dr = ImageDraw.Draw(m)
        for s in sorted((s for s in sekiller if s["frame"] == i), key=lambda s: -alan(s["points"])):
            dr.polygon(list(zip(s["points"][0::2], s["points"][1::2])), fill=sinif_no[s["label_id"]])
        m = np.array(m.resize((W, H), Image.NEAREST))
        img = rgb.resize((W, H), Image.LANCZOS)
        yeni = f"kampus_{ad}"
        (vs / "images" / bolum).mkdir(parents=True, exist_ok=True)
        (vs / "masks" / bolum).mkdir(parents=True, exist_ok=True)
        img.save(vs / "images" / bolum / f"{yeni}.jpg", quality=95)
        Image.fromarray(m).save(vs / "masks" / bolum / f"{yeni}.png")
        gri = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
        hist = np.bincount(m.ravel(), minlength=256)
        kayitlar.append({
            "ad": yeni, "bolum": bolum, "genislik": W, "yukseklik": H, "derinlik_var": False,
            "kaynak_maske": False, "keskinlik": round(float(cv2.Laplacian(gri, cv2.CV_64F).var()), 1),
            "hist": [int(x) for x in hist[:N]] + [int(hist[BELIRSIZ])],
            "kaynak": "KAMPUS", "lisans": "Ekip kaydı (proje lisansı MIT ile)",
            "sekans": f"{arg.video}_blok{i // arg.blok}",
            "etiket_turu": "MODEL_ON_ETIKET_INSAN_DUZELTMESI",
            "cvat_gorev": arg.cvat_gorev, "cvat_kare": i})
        sayim[bolum] += 1
    with open(jsonl, "w") as f:
        for k in kayitlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    toplam = np.sum([k["hist"] for k in kayitlar], 0)
    rapor = {
        "video": arg.video, "cvat_gorev": arg.cvat_gorev, "paket": str(paket), "aday_kare": len(adlar),
        "eklenen": dict(sayim), "cikarilan": sorted(cikar), "cikarma_nedeni": json.loads(arg.cikar_neden),
        "val_bloklar": sorted(val_blok), "blok_boyu": arg.blok,
        "piksel_orani": {ad: round(float(v) / toplam.sum(), 4) for ad, v in zip(SINIFLAR + ["belirsiz"], toplam)}}
    (vs / "meta" / "kampus_raporu.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False))
    print(json.dumps(rapor, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
