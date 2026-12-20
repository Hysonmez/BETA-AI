"""Sahin - puanlama. konum.py'nin yazdigi tahminleri test-seti/etiketler.csv'deki GERCEK konumlarla karsilastirir
ve juri duzeneginin istedigi sonuc.json'u yazar. Cevap sutunlarini (x_m, y_m) yalniz bu program okur.

Metrik: 10 m icinde bulma orani = (kabul edilen VE hatasi < 10 m olan kare) / (butun kareler).
"Bilmiyorum" denen ya da islenemeyen kare basarisiz sayilir. Ek metrikler: yanlis ama emin orani (kabul edildi ama
hata >= 20 m: seyrusefer icin en tehlikeli durum), 5/20 m oranlari, medyan hata, yil bazinda dokum.
"""
import argparse, csv, json, math, pathlib, statistics


def oran(sayi, n):
    return round(sayi / n, 4) if n else 0.0


def ozet(satirlar):
    n = len(satirlar)
    kab = [s for s in satirlar if s["kabul"]]
    hatalar = sorted(s["hata_m"] for s in kab)
    return dict(n=n, kabul=oran(len(kab), n),
                bulma_5m=oran(sum(h < 5 for h in hatalar), n), bulma_10m=oran(sum(h < 10 for h in hatalar), n),
                bulma_20m=oran(sum(h < 20 for h in hatalar), n), yanlis_ama_emin=oran(sum(h >= 20 for h in hatalar), n),
                medyan_hata_m=round(statistics.median(hatalar), 3) if hatalar else None)


def main():
    an = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    an.add_argument("--test-seti", required=True)
    an.add_argument("--cikti", required=True, help="konum.py'nin cikti klasoru; sonuc.json buraya yazilir")
    a = an.parse_args()
    cikti = pathlib.Path(a.cikti)
    with open(pathlib.Path(a.test_seti) / "etiketler.csv", newline="") as f:
        gercek = {s["dosya_adi"]: (float(s["x_m"]), float(s["y_m"])) for s in csv.DictReader(f)}
    with open(cikti / "tahminler.csv", newline="") as f:
        tahmin = {s["dosya_adi"]: s for s in csv.DictReader(f)}
    calisma = json.loads((cikti / "calisma.json").read_text())

    satirlar, sureler = [], []
    for ad, (gx, gy) in gercek.items():
        t = tahmin.get(ad)
        islendi = bool(t) and t["islendi"] == "1"
        kabul = islendi and t["kabul"] == "1"
        hata = math.hypot(float(t["bulunan_x_m"]) - gx, float(t["bulunan_y_m"]) - gy) if kabul else None
        satirlar.append(dict(dosya_adi=ad, kabul=kabul, hata_m=hata))
        if islendi:
            sureler.append(float(t["sure_ms"]))
    if len(tahmin) != len(gercek):
        print(f"UYARI: {len(gercek)} etiket var, {len(tahmin)} tahmin var; eksikler bulunamadi sayildi")

    genel = ozet(satirlar)
    yillar = sorted({s["dosya_adi"].split("_")[0] for s in satirlar})
    yil_ozet = {y: ozet([s for s in satirlar if s["dosya_adi"].startswith(y + "_")]) for y in yillar}
    sureler.sort()
    ek = dict(yanlis_ama_emin_orani=genel["yanlis_ama_emin"], bulma_5m=genel["bulma_5m"], bulma_20m=genel["bulma_20m"],
              kabul_orani=genel["kabul"], hizlandirici=1 if calisma["hizlandirici"] else 0,
              islenmeyen_kare=calisma["islenmeyen"], toplam_sure_sn=round(calisma["toplam_sn"], 1))
    if genel["medyan_hata_m"] is not None:
        ek["medyan_hata_m"] = genel["medyan_hata_m"]
    for y, o in yil_ozet.items():
        ek[f"{y}_bulma_10m"] = o["bulma_10m"]
        ek[f"{y}_yanlis_ama_emin"] = o["yanlis_ama_emin"]
    sonuc = dict(metrik_adi="10m_icinde_bulma_orani", metrik_degeri=genel["bulma_10m"], ornek_sayisi=genel["n"],
                 ek_metrikler=ek)
    if sureler:
        ort = sum(sureler) / len(sureler)
        sonuc.update(fps=round(1000 / ort, 3), gecikme_ort_ms=round(ort, 1),
                     gecikme_p95_ms=round(sureler[min(len(sureler) - 1, int(math.ceil(0.95 * len(sureler))) - 1)], 1))
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    (cikti / "kare_hatalari.csv").write_text("dosya_adi,kabul,hata_m\n" + "".join(
        f"{s['dosya_adi']},{int(s['kabul'])},{'' if s['hata_m'] is None else round(s['hata_m'], 3)}\n" for s in satirlar))
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
