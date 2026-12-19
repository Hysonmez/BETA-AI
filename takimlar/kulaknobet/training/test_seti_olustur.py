#!/usr/bin/env python3
"""Build test-seti/ from HELD-OUT data only (docs/03, docs/05). Provisional until our own recordings (Friday).

Sources (test split only, CC BY 4.0, attributed in test-seti/atif.md):
  * ITU ARIS  (veri_hazirla_itu.py output: manifest.csv + pencereler.csv)
  * DJI Flip  (01_dji_flip.ipynb output: manifest.csv; loudspeaker replays of FSD50K clips are never used)
  * own       (later: manifest.csv with source=own, split=test)
Never: FSD50K, DADS, Al-Emadi, DroneAudioSet, training/val data, speech.

Layout written:
  siniflar.txt                  arka_plan / drone   (model output order)
  ornekler/<sinif>/*.wav        0.96 s non-overlapping windows, 16 kHz mono int16
  surekli/*.wav + etiketler.csv continuous clips from groups NOT used in ornekler/
  kaynaklar.csv                 every file -> source, group, licence, origin file + offset
  atif.md, README.md            attribution + format description (Turkish)

ITU ARIS has no real continuous background around its drone intervals, so the provisional `surekli/` clips are
CONSTRUCTED: background snippets + one complete held-out drone interval + background snippets, joined with 20 ms
crossfades. This is stated in README/atif.md and replaced by real continuous recordings of our own on Friday.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ozellik  # noqa: E402

W = ozellik.PENCERE
YASAK_KAYNAK = {"fsd50k", "dads", "al_emadi", "droneaudioset", "own_rerecord", "hall_a", "icsalon_dji",
                "icsalon_iphone", "acikhava_dji_far", "acikhava_iphone_far"}  # + training-only own data
AD = re.compile(r"^[a-z0-9_-]+$")


def guvenli(s: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "_", s.lower())


def oku_csv(yol: Path) -> list[dict]:
    with open(yol, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def esit_aralikli(liste: list, n: int) -> list:
    if n >= len(liste):
        return list(liste)
    return [liste[i] for i in np.linspace(0, len(liste) - 1, n).round().astype(int)]


class Yazici:
    def __init__(self, kok: Path):
        self.kok, self.kayit, self.onbellek = kok, [], {}

    def ses(self, yol: Path) -> np.ndarray:
        if yol not in self.onbellek:
            x, sr = ozellik.wav_oku(yol)
            self.onbellek[yol] = ozellik.yeniden_ornekle(x, sr) if sr != ozellik.SR else x
        return self.onbellek[yol]

    def pencere(self, sinif: str, ad: str, kaynak_dosya: Path, bas: int, meta: dict) -> None:
        x = self.ses(kaynak_dosya)[bas:bas + W]
        assert len(x) == W, (kaynak_dosya, bas)
        assert AD.match(ad), ad
        rel = f"ornekler/{sinif}/{ad}.wav"
        ozellik.wav_yaz(self.kok / rel, x)
        self.kayit.append({"dosya": rel, "sinif": sinif, "kaynak_dosya": kaynak_dosya.name, "baslangic_ornek": bas, **meta})


def itu_ekle(y: Yazici, itu: Path, n_drone: int, n_arka: int, surekli_drone_grup: int, surekli_arka_grup: int):
    pen = [r for r in oku_csv(itu / "pencereler.csv") if r["split"] == "test"]
    gruplar = defaultdict(list)
    for r in pen:
        gruplar[(r["label"], r["group"])].append(r)
    d_gr = sorted(g for (e, g) in gruplar if e == "drone")
    a_gr = sorted(g for (e, g) in gruplar if e == "arka_plan")
    # reserve whole groups for surekli/: spread over the session (every k-th group)
    s_d = esit_aralikli(d_gr, surekli_drone_grup) if surekli_drone_grup else []
    s_a = esit_aralikli(a_gr, surekli_arka_grup) if surekli_arka_grup else []
    meta = {"kaynak": "itu_aris", "lisans": "CC BY 4.0"}
    for etiket, grup_listesi, n in (("drone", [g for g in d_gr if g not in s_d], n_drone),
                                    ("arka_plan", [g for g in a_gr if g not in s_a], n_arka)):
        adaylar = sorted((r for g in grup_listesi for r in gruplar[(etiket, g)]),
                         key=lambda r: (r["group"], r["file"], int(r["start_sample"])))
        for r in esit_aralikli(adaylar, n):
            bas = int(r["start_sample"])
            ad = f"itu_{guvenli(r['group'].replace('itu_', ''))}_{Path(r['file']).stem[-2:]}_{bas:07d}"
            y.pencere(etiket, ad, itu / r["file"], bas, {**meta, "grup": r["group"]})
    return s_d, s_a, gruplar


def dji_ekle(y: Yazici, dji: Path, n_drone: int, n_arka: int) -> None:
    satirlar = [r for r in oku_csv(dji / "manifest.csv")
                if r["split"] == "test" and str(r.get("train_only", "False")).lower() not in ("true", "1")]
    # one channel per recording: two mics of the same recording would be near-duplicate test windows
    ilk = {}
    for r in sorted(satirlar, key=lambda r: (r.get("recording", r["group"]), int(r.get("channel", 0) or 0))):
        ilk.setdefault(r.get("recording", r["group"]), r)
    satirlar = list(ilk.values())
    for etiket, n in (("drone", n_drone), ("arka_plan", n_arka)):
        adaylar = []
        for r in sorted(satirlar, key=lambda r: r["file"]):
            if r["label"] != etiket:
                continue
            uz = len(y.ses(dji / r["file"]))
            adaylar += [(r, k * W) for k in range(uz // W)]
        for r, bas in esit_aralikli(adaylar, n):
            ad = f"dji_{guvenli(Path(r['file']).stem.replace('dji_', ''))}_{bas:07d}"
            y.pencere(etiket, ad, dji / r["file"], bas, {"kaynak": "dji_flip", "lisans": "CC BY 4.0", "grup": r["group"]})


def own_ekle(y: Yazici, kayit: Path, n_drone: int, n_arka: int, mekan: str = "hall-b") -> list[list]:
    """Our own HALL B recordings (raw kayit_oturumu*.py folder; never training). type 'continuous' takes with drone
    events become real continuous clips (surekli/, true labels); every other take of that venue gives 0.96 s windows
    (drone: fully inside an edge-trimmed interval; background: >= 2 s away from any interval). The two never share a
    recording (group), so the surekli/ leak guard holds."""
    from kendi_veri_hazirla import drone_araliklari, sessions_oku
    satirlar = [r for r in sessions_oku(kayit / "sessions.csv") if r.get("venue", "").lower().startswith(mekan)]
    if not satirlar:
        raise SystemExit(f"no {mekan}* recordings in {kayit / 'sessions.csv'}")
    kenar, guvenlik = 0.5, 2.0
    adaylar = {"drone": [], "arka_plan": []}
    etiketler = []
    for r in sorted(satirlar, key=lambda r: r["id"]):
        yol = kayit / r["file"]
        x = y.ses(yol)
        sure = len(x) / ozellik.SR
        ar = drone_araliklari(r, kayit, sure) or []
        meta = {"kaynak": "hall_b", "lisans": "MIT", "grup": f"hall_b_{guvenli(r['id'])}"}
        if r.get("type") == "continuous" and ar:
            ad = f"hallb_{guvenli(r['id'])}.wav"
            ozellik.wav_yaz(y.kok / "surekli" / ad, x)
            etiketler += [[ad, round(a, 3), round(b, 3), "drone"] for a, b in ar]
            y.kayit.append({"dosya": f"surekli/{ad}", "sinif": "surekli", "kaynak_dosya": yol.name,
                            "baslangic_ornek": 0, **meta})
            continue
        for k in range(len(x) // W):
            bas, bit = k * W / ozellik.SR, (k + 1) * W / ozellik.SR
            if any(a + kenar <= bas and bit <= b - kenar for a, b in ar):
                adaylar["drone"].append((yol, k * W, meta))
            elif all(bit <= a - guvenlik or bas >= b + guvenlik for a, b in ar):
                adaylar["arka_plan"].append((yol, k * W, meta))
    for etiket, n in (("drone", n_drone), ("arka_plan", n_arka)):
        for yol, bas, meta in esit_aralikli(adaylar[etiket], n):
            y.pencere(etiket, f"hallb_{guvenli(yol.stem)}_{bas:08d}", yol, bas, meta)
    return etiketler


def own18_ekle(y: Yazici, kok: Path, n_drone: int, n_arka: int) -> None:
    """18 Dec OUTDOOR session (acikhava_*; test-only, never training / threshold) from manifest_yap.py output. Both
    devices recorded the same moments: on the shared 0.96 s grid of the reference (DJI) clock the DJI takes even and
    the iPhone odd slots, so no two test windows cover the same moment. Far-range slice (*_far) is excluded."""
    satirlar = [r for r in oku_csv(kok / "manifest.csv") if r["split"] == "test" and r["source"].startswith("acikhava")
                and not r["source"].endswith("_far")]
    adaylar = defaultdict(list)
    for r in sorted(satirlar, key=lambda r: (r["source"], float(r["ref_start_s"]))):
        uz = len(y.ses(kok / r["file"]))
        r0 = float(r["ref_start_s"])
        g0 = int(np.ceil(r0 / (W / ozellik.SR)))          # first grid slot fully inside the clip
        tek = r["source"].endswith("iphone")
        for g in range(g0, g0 + uz // W + 1):
            if (g % 2 == 1) != tek:
                continue
            bas = int(round((g * W / ozellik.SR - r0) * ozellik.SR))
            if 0 <= bas and bas + W <= uz:
                adaylar[(r["source"], r["label"])].append((r, bas))
    for (src, etiket), liste in sorted(adaylar.items()):
        n = n_drone if etiket == "drone" else n_arka
        for r, bas in esit_aralikli(liste, n):
            ad = f"{src}_{guvenli(Path(r['file']).stem)}_{bas:07d}"
            y.pencere(etiket, ad, kok / r["file"], bas, {"kaynak": src, "lisans": "MIT", "grup": r["group"]})


def surekli_olustur(y: Yazici, itu: Path, s_d: list, s_a: list, gruplar: dict, on_arka_s: float = 8.0) -> list[list]:
    """Constructed continuous clips: bg snippets + full drone interval + bg snippets (20 ms crossfades)."""
    arka = [itu / r["file"] for g in s_a for r in sorted(gruplar[("arka_plan", g)], key=lambda r: r["file"])]
    arka = list(dict.fromkeys(arka))
    capraz = int(0.02 * ozellik.SR)
    rampa = np.linspace(0, 1, capraz, dtype=np.float32)

    def birlestir(parcalar):
        out = parcalar[0].copy()
        for p in parcalar[1:]:
            out[-capraz:] = out[-capraz:] * (1 - rampa) + p[:capraz] * rampa
            out = np.concatenate([out, p[capraz:]])
        return out

    etiketler, ai = [], 0
    n_on = int(np.ceil(on_arka_s))
    for j, g in enumerate(s_d):
        dosyalar = sorted({r["file"] for r in gruplar[("drone", g)]})
        drone = birlestir([y.ses(itu / f) for f in dosyalar])
        if ai + 2 * n_on > len(arka):
            raise SystemExit(f"not enough reserved background snippets ({len(arka)}) for {len(s_d)} clips x "
                             f"{2 * n_on}; raise --surekli-arka-grup or lower on_arka_s (no reuse allowed)")
        on = [y.ses(p) for p in arka[ai:ai + n_on]]
        son = [y.ses(p) for p in arka[ai + n_on:ai + 2 * n_on]]
        kullanilan = arka[ai:ai + 2 * n_on]
        ai += 2 * n_on
        on_x = birlestir(on)
        klip = birlestir([on_x, drone] + son)
        bas_s = (len(on_x) - capraz / 2) / ozellik.SR
        bit_s = bas_s + (len(drone) - capraz) / ozellik.SR
        ad = f"itu_surekli_{j:02d}.wav"
        ozellik.wav_yaz(y.kok / "surekli" / ad, klip)
        etiketler.append([ad, round(bas_s, 3), round(bit_s, 3), "drone"])
        y.kayit.append({"dosya": f"surekli/{ad}", "sinif": "surekli", "kaynak": "itu_aris", "lisans": "CC BY 4.0",
                        "grup": g + "+" + "+".join(s_a), "kaynak_dosya": f"{len(dosyalar)} drone segs + "
                        f"{len(kullanilan)} bg snippets (constructed)", "baslangic_ornek": 0})
    return etiketler


README_TR = """# test-seti/

KulakNöbet test verisi (ses; resmî biçimlerden "Diğer" kapsamında, biçim burada açıklanır).

- `siniflar.txt`: modelin çıktı sırası (0 `arka_plan`, 1 `drone`).
- `ornekler/<sinif>/*.wav`: 0,96 s (15.360 örnek), 16 kHz, mono, 16 bit PCM pencereler; birbiriyle örtüşmez.
- `surekli/*.wav` + `surekli/etiketler.csv` (`dosya_adi,baslangic_s,bitis_s,sinif`): olay düzeyi değerlendirme
  (alarm mantığı, saat başı yanlış alarm, tespit gecikmesi). `ornekler/` ile aynı kaynak grubunu paylaşmaz.
- `kaynaklar.csv`: her dosyanın kaynağı, lisansı ve özgün dosyadaki konumu. `atif.md`: atıflar.

Bütün veri eğitimde ve doğrulamada KULLANILMAYAN bölümlerden gelir (ITU ARIS `split_interval_disjoint.json`
test bölümü; DJI Flip kayıt bazında ayrılmış test kayıtları, kayıt başına tek mikrofon kanalı; kendi açık hava
oturumumuz `acikhava`: 18.12.2026, DJI Mini 5 Pro, DJI kablosuz mikrofon + iPhone 14 Pro; eğitimde ve eşik
seçiminde hiç kullanılmadı; iki cihaz aynı anları kaydettiği için DJI çift, iPhone tek sıradaki 0,96 s yuvalarından
seçildi). Konuşma/insan sesi içermez. FSD50K kullanılmaz.
{gecici}
"""

ATIF = """# Atıflar ve lisanslar (test-seti/)

Bu klasördeki ses dosyalarının lisansı, deponun MIT lisansından bağımsız olarak kaynağın lisansıdır (CC BY 4.0
dosyalar CC BY 4.0 olarak kalır). Değişiklikler: yeniden örnekleme (16 kHz), 0,96 s pencerelere kesme
{surekli_notu}.

| Kaynak | Atıf | Lisans | Dosyalar |
|---|---|---|---|
{satirlar}
"""

ATIF_SATIR = {
    "itu_aris": ("Muhacıroğlu, İ. M. ve Akgül, T. (2026). *ITU ARIS Lab. Acoustic Drone Dataset* (v1.0.0). Zenodo. "
                 "https://doi.org/10.5281/zenodo.22682339", "CC BY 4.0"),
    "dji_flip": ("Wang, H., Chen, P., Chen, Z. ve Liu, Y. (2026). *A 16-Channel Acoustic Dataset for Passive "
                 "Ground-Based Monitoring of Small Drones* (v1.1.0). Zenodo. https://doi.org/10.5281/zenodo.23613504",
                 "CC BY 4.0"),
    "own": ("KulakNöbet takımı kayıtları", "MIT"),
    "hall_b": ("KulakNöbet takımı kayıtları: eğitimde hiç kullanılmayan salon B oturumu", "MIT"),
    "acikhava_dji": ("KulakNöbet takımı kayıtları: açık hava oturumu 18.12.2026, DJI kablosuz mikrofon (gürültü "
                     "engelleme kapalı), DJI Mini 5 Pro; eğitimde ve eşik seçiminde hiç kullanılmadı", "MIT"),
    "acikhava_iphone": ("KulakNöbet takımı kayıtları: aynı açık hava oturumu, iPhone 14 Pro Sesli Notlar (Kayıpsız, "
                        "Mono); eğitimde ve eşik seçiminde hiç kullanılmadı", "MIT"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--itu", type=Path, required=True, help="veri_hazirla_itu.py output folder")
    ap.add_argument("--dji", type=Path, help="01_dji_flip output folder (optional)")
    ap.add_argument("--cikis", type=Path, required=True, help="takimlar/kulaknobet/test-seti")
    ap.add_argument("--itu-drone", type=int, default=90)
    ap.add_argument("--itu-arka", type=int, default=100)
    ap.add_argument("--dji-drone", type=int, default=40)
    ap.add_argument("--dji-arka", type=int, default=80)
    ap.add_argument("--surekli-drone-grup", type=int, default=3, help="ITU test drone intervals reserved for surekli/")
    ap.add_argument("--surekli-arka-grup", type=int, default=1, help="ITU test background blocks reserved for surekli/")
    ap.add_argument("--own-kayit", type=Path, help="raw recordings folder (sessions.csv) holding HALL B takes")
    ap.add_argument("--own-drone", type=int, default=60)
    ap.add_argument("--own-arka", type=int, default=60)
    ap.add_argument("--own18", type=Path, help="manifest_yap.py output (own18/): adds the OUTDOOR acikhava_* windows")
    ap.add_argument("--own18-drone", type=int, default=35, help="per device")
    ap.add_argument("--own18-arka", type=int, default=35, help="per device")
    ap.add_argument("--sil", action="store_true", help="replace an existing generated test-seti (asks nothing)")
    args = ap.parse_args()

    kok = args.cikis
    if kok.exists() and any(kok.iterdir()):
        if not args.sil:
            raise SystemExit(f"{kok} is not empty; re-run with --sil to regenerate it")
        for alt in ("ornekler", "surekli"):
            shutil.rmtree(kok / alt, ignore_errors=True)
    kok.mkdir(parents=True, exist_ok=True)
    (kok / "siniflar.txt").write_text("arka_plan\ndrone\n", encoding="utf-8", newline="\n")
    y = Yazici(kok)
    s_d, s_a, gruplar = itu_ekle(y, args.itu, args.itu_drone, args.itu_arka, args.surekli_drone_grup,
                                 args.surekli_arka_grup)
    if args.dji and (args.dji / "manifest.csv").is_file():
        dji_ekle(y, args.dji, args.dji_drone, args.dji_arka)
    etiketler = surekli_olustur(y, args.itu, s_d, s_a, gruplar) if s_d and s_a else []
    if args.own18:
        own18_ekle(y, args.own18, args.own18_drone, args.own18_arka)
    if args.own_kayit:
        etiketler += own_ekle(y, args.own_kayit, args.own_drone, args.own_arka)
    if etiketler:
        with open(kok / "surekli" / "etiketler.csv", "w", encoding="utf-8", newline="\n") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["dosya_adi", "baslangic_s", "bitis_s", "sinif"])
            w.writerows(etiketler)

    # guards
    assert not {r["kaynak"] for r in y.kayit} & YASAK_KAYNAK
    ornek_gr = {r["grup"] for r in y.kayit if r["sinif"] != "surekli"}
    assert not ornek_gr & (set(s_d) | set(s_a)), "surekli/ groups leaked into ornekler/"
    surekli_gr = {r["grup"] for r in y.kayit if r["sinif"] == "surekli"}
    assert not ornek_gr & surekli_gr, "a recording is in both surekli/ and ornekler/"

    alanlar = ["dosya", "sinif", "kaynak", "lisans", "grup", "kaynak_dosya", "baslangic_ornek"]
    with open(kok / "kaynaklar.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(y.kayit, key=lambda r: r["dosya"]))
    kaynaklar = sorted({r["kaynak"] for r in y.kayit})
    sayim = defaultdict(int)
    for r in y.kayit:
        sayim[(r["kaynak"], r["sinif"])] += 1
    satirlar = "\n".join(f"| {k} | {ATIF_SATIR[k][0]} | {ATIF_SATIR[k][1]} | " +
                         ", ".join(f"{s}: {n}" for (kk, s), n in sorted(sayim.items()) if kk == k) + " |"
                         for k in kaynaklar)
    surekli_notu = (" ve `surekli/` için ITU ARIS test bölümündeki arka plan parçaları ile tam bir drone aralığının "
                    "20 ms geçişlerle birleştirilmesi (kurgulanmış sürekli klip)") if etiketler else ""
    (kok / "atif.md").write_text(ATIF.format(satirlar=satirlar, surekli_notu=surekli_notu), encoding="utf-8", newline="\n")
    gecici = ("\n**Geçici sürüm:** kendi kayıtlarımız eklenene kadar yalnızca kamuya açık veriler; `surekli/` klipleri "
              "kurgulanmıştır (bkz. `atif.md`).\n") if not any(k == "hall_b" or k.startswith("acikhava") for k in kaynaklar) else ""
    (kok / "README.md").write_text(README_TR.format(gecici=gecici), encoding="utf-8", newline="\n")

    n_d = sum(1 for r in y.kayit if r["sinif"] == "drone")
    n_a = sum(1 for r in y.kayit if r["sinif"] == "arka_plan")
    boyut = sum(p.stat().st_size for p in kok.rglob("*") if p.is_file())
    print(f"ornekler: {n_d + n_a} windows (drone {n_d}, arka_plan {n_a}, prevalence {n_d / max(n_d + n_a, 1):.2f}); "
          f"surekli: {len(etiketler)} clips; size {boyut / 1e6:.1f} MB")
    for (k, s), n in sorted(sayim.items()):
        print(f"  {k:9} {s:10} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
