"""16.12 olcumlerini karsilastirir (deney/sonuclar/s5/*). Her kosu: <ad>/tahminler.csv + test setinin etiketler.csv.
Kullanim: python3 deney/s5_karsilastir.py esdeger A_onnx_genis_e15 onnx      (eski konum_np sonuclariyla kare kare)
          python3 deney/s5_karsilastir.py ozet <test_seti> <kosu1> [<kosu2> ...]   (esik 15 ve 60'ta metrikler)
          python3 deney/s5_karsilastir.py fark <test_seti> <kosu1> <kosu2> [esik]   (kare kare kabul/hata farki)
          kosu adi '<ad>:yedeksiz' -> ayni kosu, yedek arama kapali sayilarak
"""
import csv, json, math, pathlib, statistics, sys

KOK = pathlib.Path(__file__).resolve().parent.parent
S5 = KOK / "deney/sonuclar/s5"


def yukle(kosu, test_seti):
    """kosu adinin sonuna ':yedeksiz' eklenirse: yedek (genis) aramaya donulen kareler bulunamadi sayilir
    = ayni kosunun --yedek kapali ile verecegi sonuc (on elemeli deneme ayni, yalniz yedek yapilmaz)."""
    if kosu.endswith(":yedeksiz"):
        k = yukle(kosu[:-len(":yedeksiz")], test_seti)
        for r in k.values():
            if r["yontem"] == "genis":
                r.update(var=False, hata=None, inlier=0, olcek=0.0)
        return k
    with open(pathlib.Path(test_seti) / "etiketler.csv", newline="") as f:
        gercek = {s["dosya_adi"]: (float(s["x_m"]), float(s["y_m"])) for s in csv.DictReader(f)}
    with open(S5 / kosu / "tahminler.csv", newline="") as f:
        t = {s["dosya_adi"]: s for s in csv.DictReader(f)}
    k = {}
    eksik = [ad for ad in gercek if ad not in t]
    if eksik:
        print(f"UYARI: {kosu}: {len(eksik)} kare tahminlerde yok (--n ile kisa kosu?), yalniz olanlar sayiliyor", file=sys.stderr)
    for ad, (gx, gy) in gercek.items():
        if ad not in t:
            continue
        s = t[ad]
        var = s["bulunan_x_m"] != ""
        k[ad] = dict(inlier=int(s["inlier"] or 0), olcek=float(s["olcek"] or 0), var=var, yontem=s["yontem"],
                     hata=math.hypot(float(s["bulunan_x_m"]) - gx, float(s["bulunan_y_m"]) - gy) if var else None,
                     esle_ms=float(s["esle_ms"] or 0), sure_ms=float(s["sure_ms"] or 0))
    return k


def kabul(r, esik):
    return r["var"] and r["inlier"] >= esik and 0.6 < r["olcek"] < 1.6


def metrik(k, esik, onek=""):
    sec = {a: r for a, r in k.items() if a.startswith(onek)}
    n = len(sec)
    kab = [r for r in sec.values() if kabul(r, esik)]
    return dict(n=n, b10=sum(r["hata"] < 10 for r in kab) / n, yae=sum(r["hata"] >= 20 for r in kab) / n,
                medyan=statistics.median([r["hata"] for r in kab]) if kab else None,
                esle_ms=statistics.median([r["esle_ms"] for r in sec.values()]),
                yedek=sum(r["yontem"] == "genis" for r in sec.values()) / n)


def ozet(test_seti, kosular):
    k0 = yukle(kosular[0], test_seti)
    onekler = sorted({a.split("_")[0] + "_" for a in k0}) if len({a.split("_")[0] for a in k0}) > 1 else [""]
    for kosu in kosular:
        k = yukle(kosu, test_seti)
        for esik in (15, 60):
            for onek in onekler + ([""] if len(onekler) > 1 else []):
                m = metrik(k, esik, onek)
                print(f"{kosu:28s} esik {esik:2d} {onek or 'HEPSI':7s} n={m['n']:3d} | <10m %{m['b10']*100:5.1f} | "
                      f"yanlis-ama-emin %{m['yae']*100:4.1f} | medyan hata {m['medyan'] and round(m['medyan'], 2)} m | "
                      f"eslestirme medyan {m['esle_ms']:.0f} ms | genis'e donen %{m['yedek']*100:.0f}")


def fark(test_seti, k1, k2, esik):
    a, b = yukle(k1, test_seti), yukle(k2, test_seti)
    sinif = {}
    for ad in a:
        ra, rb = a[ad], b[ad]
        da = "dogru" if kabul(ra, esik) and ra["hata"] < 10 else ("YANLIS" if kabul(ra, esik) and ra["hata"] >= 20 else "yok")
        db = "dogru" if kabul(rb, esik) and rb["hata"] < 10 else ("YANLIS" if kabul(rb, esik) and rb["hata"] >= 20 else "yok")
        if da != db:
            sinif.setdefault(f"{da} -> {db}", []).append(f"{ad}({ra['inlier']}->{rb['inlier']})")
    print(f"{k1} -> {k2}, esik {esik}: degisen kareler")
    for s, l in sorted(sinif.items()):
        print(f"  {s}: {len(l)}  {' '.join(l[:12])}{' ...' if len(l) > 12 else ''}")


def esdeger(kosu, arka):
    """Yeni program (on eleme kapali) eski deney/konum_np.py sonuclarini kare kare veriyor mu."""
    with open(S5 / kosu / "tahminler.csv", newline="") as f:
        t = {s["dosya_adi"]: s for s in csv.DictReader(f)}
    ayni = farkli = 0
    for yil in ("2018", "2024"):
        eski = json.loads((KOK / f"deney/sonuclar/np_{arka}_t1024_2021_{yil}_iz300-500_n150.json").read_text())["kayitlar"]
        for r in eski:
            s = t[f"y{yil}_{r['dosya_adi']}"]
            b = r["bulunan_m"]
            esit = int(s["inlier"] or 0) == r["inlier"] and (
                (b is None and s["bulunan_x_m"] == "") or
                (b is not None and s["bulunan_x_m"] != "" and abs(float(s["bulunan_x_m"]) - b[0]) < 1e-3 and abs(float(s["bulunan_y_m"]) - b[1]) < 1e-3))
            ayni += esit; farkli += not esit
            if not esit and farkli <= 10:
                print(f"  FARK {yil} {r['dosya_adi']}: eski inlier {r['inlier']} {b} | yeni {s['inlier']} {s['bulunan_x_m']},{s['bulunan_y_m']}")
    print(f"{kosu} vs eski np_{arka}: {ayni} kare birebir ayni, {farkli} farkli")


def birlesik(test_seti, yerel, genis):
    """'On eleme + bulunamazsa genis pencere' sonucunu iki ayri kosudan hesaplar (konum.py --yedek acik ile ayni mantik):
    on elemeli sonuc kabul edilirse o, edilmezse genis pencere sonucu. Genis (eski yontem) ve yalniz yerel ile yan yana."""
    y, g = yukle(yerel, test_seti), yukle(genis, test_seti)
    for esik in (15, 60):
        b = {a: (y[a] if kabul(y[a], esik) else g[a]) for a in y}
        for ad, k in (("genis (eski)", g), ("yalniz on eleme", y), ("on eleme + yedek", b)):
            m = metrik(k, esik)
            print(f"  esik {esik:2d} {ad:17s} n={m['n']:3d} | <10m %{m['b10']*100:5.1f} | yanlis-ama-emin %{m['yae']*100:4.1f} | "
                  f"medyan hata {m['medyan'] and round(m['medyan'], 2)} m")
        yedege = sum(not kabul(y[a], esik) for a in y) / len(y)
        print(f"  esik {esik:2d} on eleme bulamadi -> genis'e donulen kare %{yedege*100:.0f}")


if __name__ == "__main__":
    if sys.argv[1] == "birlesik":
        birlesik(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "esdeger":
        esdeger(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "ozet":
        ozet(sys.argv[2], sys.argv[3:])
    else:
        fark(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 60)
