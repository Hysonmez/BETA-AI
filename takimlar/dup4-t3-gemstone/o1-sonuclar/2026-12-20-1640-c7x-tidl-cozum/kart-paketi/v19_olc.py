"""V19'u tek modda (cpu veya tidl) kayitli goruntulerde olcer. Ayni betik PC emulasyonunda ve O1'de calisir.

Her mod ayri surecte calisir; bellek degerleri karismaz. Ham cikti .npz olarak yazilir,
CPU-TIDL karsilastirmasi v19_karsilastir.py ile yapilir. Urun dosyalari degismez:
on/son isleme teslimdeki src/vision/runtime.py kopyasindan import edilir.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--aktarim", type=Path, required=True, help="o1-aktarim klasoru (salt okunur)")
p.add_argument("--mod", choices=["cpu", "tidl"], required=True)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--artifacts", type=Path)
p.add_argument("--cekirdek", type=int, default=0, help="TIDL core_number; 0 ise verilmez")
p.add_argument("--debug", type=int, default=0)
p.add_argument("--test-seti", type=Path, action="append", required=True)
p.add_argument("--cikti", type=Path, required=True)
p.add_argument("--esik", type=float, default=0.5)
p.add_argument("--isinma", type=int, default=3)
p.add_argument("--uctan", action="store_true", help="uctan uca sureyi ayri detect cagrisiyla olc")
p.add_argument("--tek", action="store_true", help="yalniz bir goruntu, saglik denemesi")
p.add_argument("--tespit", action="store_true",
               help="juri yolu: degerlendir.py ile ayni runtime.tespit(); bazi karelerde model 2-4 kez calisir")
a = p.parse_args()

sys.path.insert(0, str(a.aktarim / "olcum"))
sys.path.insert(0, str(a.aktarim / "src"))
import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from ortak import bellek_bayt, esle, etiket_oku, goruntuleri_listele, kart_izi, p95  # noqa: E402
from vision.runtime import detect, prep, tespit  # noqa: E402

T0 = time.perf_counter()


def adim(metin):
    print("[adim {0:.1f}s] {1}".format(time.perf_counter() - T0, metin), flush=True)


def meminfo():
    yol = Path("/proc/meminfo")
    if not yol.is_file():
        return None
    alanlar = {}
    for satir in yol.read_text().splitlines():
        ad, _, deger = satir.partition(":")
        if ad in ("MemTotal", "MemAvailable", "CmaTotal", "CmaFree"):
            alanlar[ad + "_kB"] = int(deger.split()[0])
    return alanlar


def alt_graf_sayisi(allowed):
    return int(Path(allowed).read_text().split()[0])


def vm():
    yol = Path("/proc/self/status")
    if not yol.is_file():
        return {"tepe_bayt": bellek_bayt()}
    sonuc = {}
    for satir in yol.read_text().splitlines():
        if satir.startswith(("VmHWM:", "VmRSS:")):
            sonuc[satir.split(":")[0]] = int(satir.split()[1]) * 1024
    return sonuc


class Onbellek:
    """detect() son islemesini ikinci model calistirmasi olmadan uygular."""

    def __init__(self, oturum, ham):
        self._o, self._ham = oturum, ham

    def get_inputs(self):
        return self._o.get_inputs()

    def run(self, _cikis, _girdi):
        return [self._ham]


class Sayacli:
    """tespit() icindeki her model cagrisini sayar; ilk cagrinin ham ciktisi CPU-TIDL karsilastirmasina gider."""

    def __init__(self, oturum):
        self._o, self.cagri, self.ilk, self.sure = oturum, 0, None, 0.0

    def get_inputs(self):
        return self._o.get_inputs()

    def run(self, cikis, girdi):
        t = time.perf_counter()
        sonuc = self._o.run(cikis, girdi)
        self.sure += time.perf_counter() - t
        if self.ilk is None:
            self.ilk = sonuc[0]
        self.cagri += 1
        return sonuc


sha = hashlib.sha256(a.model.read_bytes()).hexdigest()
rapor = {"mod": a.mod, "model": str(a.model), "model_sha256": sha, "kart": kart_izi(),
         "ort_surum": ort.__version__, "mevcut_saglayicilar": ort.get_available_providers(),
         "meminfo_once": meminfo(), "esik": a.esik, "iou": 0.5}
so = ort.SessionOptions()
so.intra_op_num_threads = 2
saglayicilar = ["CPUExecutionProvider"]
if a.mod == "tidl":
    beklenen = (a.artifacts / "sha256.txt").read_text().strip()
    if beklenen != sha:
        raise SystemExit("artifact sha256 model ile uyusmuyor: {0} != {1}".format(beklenen, sha))
    secenek = {"artifacts_folder": str(a.artifacts.resolve()), "debug_level": a.debug}
    if os.getenv("TIDL_TOOLS_PATH"):
        secenek["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
    if a.cekirdek:
        secenek["core_number"] = a.cekirdek
    rapor["tidl_secenek"] = secenek
    saglayicilar.insert(0, ("TIDLExecutionProvider", secenek))
    so.enable_profiling = True
    so.profile_file_prefix = str(a.cikti / "ort_profil")
a.cikti.mkdir(parents=True, exist_ok=True)
adim("oturum olusturuluyor {0}".format(a.mod))
t = time.perf_counter()
s = ort.InferenceSession(str(a.model), sess_options=so, providers=saglayicilar)
rapor["oturum_s"] = time.perf_counter() - t
rapor["oturum_saglayicilar"] = s.get_providers()
if a.mod == "tidl" and "TIDLExecutionProvider" not in s.get_providers():
    raise SystemExit("TIDL saglayicisi oturumda yok")
ad = s.get_inputs()[0].name
rapor["meminfo_oturum"] = meminfo()
rapor["vm_oturum"] = vm()
adim("oturum hazir {0} {1:.2f}s".format(rapor["oturum_saglayicilar"], rapor["oturum_s"]))

ornekler = []
for kok in a.test_seti:
    listedekiler, etiket_kok = goruntuleri_listele(kok)
    ornekler += [(kok.name, y, etiket_kok) for y in listedekiler]
if a.tek:
    ornekler = ornekler[:1]
ilk = cv.imread(str(ornekler[0][1]))
veri, _ = prep(ilk)
t = time.perf_counter()
s.run(None, {ad: veri})
rapor["ilk_cagri_ms"] = (time.perf_counter() - t) * 1000.0
adim("ilk cagri tamam {0:.1f} ms".format(rapor["ilk_cagri_ms"]))
for _ in range(max(0, a.isinma - 1)):
    s.run(None, {ad: veri})
calistirma = 1 + max(0, a.isinma - 1) + len(ornekler)
ek_cagri = 0

setler, hamlar, tahminler = {}, {}, {}
for set_adi, yol, etiket_kok in ornekler:
    g = cv.imread(str(yol))
    if a.tespit:
        sayacli = Sayacli(s)
        t0 = time.perf_counter()
        dets = tespit(sayacli, g, a.esik)
        uctan = time.perf_counter() - t0
        ham, model_s = sayacli.ilk, sayacli.sure
        calistirma += sayacli.cagri - 1
        ek_cagri += sayacli.cagri - 1
    else:
        t0 = time.perf_counter()
        veri, _ = prep(g)
        t1 = time.perf_counter()
        ham = s.run(None, {ad: veri})[0]
        t2 = time.perf_counter()
        dets = detect(Onbellek(s, ham), g, a.esik)
        t3 = time.perf_counter()
        uctan, model_s = (t1 - t0) + (t2 - t1) + (t3 - t2), t2 - t1
        if a.uctan:
            t4 = time.perf_counter()
            dets = detect(s, g, a.esik)
            uctan = time.perf_counter() - t4
            calistirma += 1
    h, w = g.shape[:2]
    d, f, k = esle(etiket_oku(etiket_kok / (yol.stem + ".txt"), w, h), dets)
    kayit = setler.setdefault(set_adi, {"dogru": 0, "fazla": 0, "kacan": 0, "model_ms": [], "uctan_ms": []})
    kayit["dogru"] += d
    kayit["fazla"] += f
    kayit["kacan"] += k
    kayit["model_ms"].append(model_s * 1000.0)
    kayit["uctan_ms"].append(uctan * 1000.0)
    anahtar = set_adi + "/" + yol.name
    hamlar[anahtar] = ham[0].astype(np.float32)
    tahminler[anahtar] = dets
    if len(tahminler) % 50 == 0:
        adim("{0}/{1} goruntu".format(len(tahminler), len(ornekler)))
adim("{0} goruntu bitti".format(len(ornekler)))

for set_adi, kayit in setler.items():
    payda = 2 * kayit["dogru"] + kayit["fazla"] + kayit["kacan"]
    mm, um = kayit.pop("model_ms"), kayit.pop("uctan_ms")
    kayit.update({
        "ornek": len(mm),
        "kutu_f1": 2 * kayit["dogru"] / payda if payda else 0.0,
        "precision": kayit["dogru"] / (kayit["dogru"] + kayit["fazla"]) if kayit["dogru"] + kayit["fazla"] else 0.0,
        "recall": kayit["dogru"] / (kayit["dogru"] + kayit["kacan"]) if kayit["dogru"] + kayit["kacan"] else 0.0,
        "model_ort_ms": statistics.fmean(mm),
        "model_p50_ms": statistics.median(mm),
        "model_p95_ms": p95(mm),
        "uctan_ort_ms": statistics.fmean(um),
        "uctan_p95_ms": p95(um),
        "fps_model": 1000.0 / statistics.fmean(mm),
        "fps_uctan": 1000.0 / statistics.fmean(um),
    })
rapor["setler"] = setler
if a.tespit:
    rapor["uctan_olcumu"] = "tespit_cagrisi"
    rapor["tespit_ek_model_cagrisi"] = ek_cagri
else:
    rapor["uctan_olcumu"] = "ayri_detect_cagrisi" if a.uctan else "prep+model+son_isleme_toplami"
rapor["vm_son"] = vm()
rapor["meminfo_son"] = meminfo()
if a.mod == "tidl":
    profil = s.end_profiling()
    sayac = {}
    for kayit in json.loads(Path(profil).read_text(encoding="utf-8")):
        if isinstance(kayit, dict) and kayit.get("cat") == "Node":
            ad_ = str((kayit.get("args") or {}).get("provider") or "yok")
            sayac[ad_] = sayac.get(ad_, 0) + 1
    rapor["profil"] = Path(profil).name
    rapor["profil_dugum_saglayici"] = sayac
    cekirdek_cagri = {}
    for kayit in json.loads(Path(profil).read_text(encoding="utf-8")):
        if (isinstance(kayit, dict) and kayit.get("cat") == "Node" and str(kayit.get("name", "")).endswith("_kernel_time")
                and (kayit.get("args") or {}).get("provider") == "TIDLExecutionProvider"):
            cekirdek_cagri[kayit["name"]] = cekirdek_cagri.get(kayit["name"], 0) + 1
    beklenen = alt_graf_sayisi(a.artifacts / "allowedNode.txt")
    # Kismi CPU donusu de basarisizliktir: her alt graf her cagrida TIDL'de kosmali.
    rapor["tidl_dogrulama"] = {"beklenen_alt_graf": beklenen, "gorulen_alt_graf": len(cekirdek_cagri),
                               "calistirma": calistirma, "alt_graf_cagri": cekirdek_cagri}
    rapor["tidl_aktif"] = (beklenen > 0 and len(cekirdek_cagri) == beklenen
                           and all(v == calistirma for v in cekirdek_cagri.values()))
np.savez_compressed(a.cikti / "ham_{0}.npz".format(a.mod), **{k.replace("/", "|"): v for k, v in hamlar.items()})
(a.cikti / "tahmin_{0}.json".format(a.mod)).write_text(json.dumps(tahminler, default=float) + "\n", encoding="utf-8")
(a.cikti / "olcum_{0}.json".format(a.mod)).write_text(json.dumps(rapor, ensure_ascii=False, indent=2, default=str) + "\n",
                                                     encoding="utf-8")
print(json.dumps({"mod": a.mod, "setler": {k: {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()}
                                          for k, v in setler.items()},
                  "vm_son": rapor["vm_son"], "tidl_aktif": rapor.get("tidl_aktif"),
                  "tidl_dogrulama": rapor.get("tidl_dogrulama")}, ensure_ascii=False, indent=2))
adim("bitti")
if a.mod == "tidl" and not rapor["tidl_aktif"]:
    raise SystemExit("TIDL dogrulanmadi: CPU donusu var veya alt graf eksik")
