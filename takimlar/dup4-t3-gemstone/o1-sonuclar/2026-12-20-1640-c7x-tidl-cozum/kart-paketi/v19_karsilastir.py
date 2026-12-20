"""v19_olc.py ciktilarindan CPU ile TIDL'i ayni goruntulerde karsilastirir.

Kullanim: python3 v19_karsilastir.py <cpu_klasoru> <tidl_klasoru> <cikti.json>
"""

import json
import sys
from pathlib import Path

import numpy as np


def iou(a, b):
    sol, ust, sag, alt = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    k = max(0.0, sag - sol) * max(0.0, alt - ust)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k
    return k / u if u else 0.0


cpu_kok, tidl_kok, cikti = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
oc = json.loads((cpu_kok / "olcum_cpu.json").read_text(encoding="utf-8"))
ot = json.loads((tidl_kok / "olcum_tidl.json").read_text(encoding="utf-8"))
tc = json.loads((cpu_kok / "tahmin_cpu.json").read_text(encoding="utf-8"))
tt = json.loads((tidl_kok / "tahmin_tidl.json").read_text(encoding="utf-8"))
hc = np.load(cpu_kok / "ham_cpu.npz")
ht = np.load(tidl_kok / "ham_tidl.npz")
if oc.get("mod") != "cpu" or ot.get("mod") != "tidl":
    raise SystemExit("mod uyusmuyor: cpu={0} tidl={1}".format(oc.get("mod"), ot.get("mod")))
if ot.get("tidl_aktif") is not True:
    raise SystemExit("TIDL dogrulanmadi; CPU donusu TIDL sonucu diye karsilastirilmaz")
if oc.get("esik") != ot.get("esik"):
    raise SystemExit("esik farkli")
if oc.get("uctan_olcumu") != ot.get("uctan_olcumu"):
    raise SystemExit("olcum yolu farkli: cpu={0} tidl={1}".format(oc.get("uctan_olcumu"), ot.get("uctan_olcumu")))
if set(tc) != set(tt):
    raise SystemExit("goruntu kumeleri farkli")

setler = {}
for anahtar in sorted(tc):
    set_adi = anahtar.split("/")[0]
    u = setler.setdefault(set_adi, {"goruntu": 0, "ayni_sayi": 0, "cpu_kutu": 0, "tidl_kutu": 0, "eslesen": 0,
                                     "iou_toplam": 0.0, "guven_fark": [], "kutu_max_abs": 0.0,
                                     "skor_max_abs": 0.0, "skor_ort_abs": [], "farkli": []})
    c, t = tc[anahtar], tt[anahtar]
    u["goruntu"] += 1
    u["cpu_kutu"] += len(c)
    u["tidl_kutu"] += len(t)
    u["ayni_sayi"] += len(c) == len(t)
    kalan = list(t)
    for kc in c:
        en, sec = 0.0, None
        for i, kt in enumerate(kalan):
            if kt["name"] == kc["name"] and iou(kc["bbox"], kt["bbox"]) > en:
                en, sec = iou(kc["bbox"], kt["bbox"]), i
        if sec is not None and en >= 0.5:
            u["eslesen"] += 1
            u["iou_toplam"] += en
            u["guven_fark"].append(abs(kc["confidence"] - kalan[sec]["confidence"]))
            kalan.pop(sec)
    if len(c) != len(t) or kalan:
        u["farkli"].append({"goruntu": anahtar, "cpu": len(c), "tidl": len(t)})
    a, b = hc[anahtar.replace("/", "|")], ht[anahtar.replace("/", "|")]
    u["kutu_max_abs"] = max(u["kutu_max_abs"], float(np.abs(a[:4] - b[:4]).max()))
    u["skor_max_abs"] = max(u["skor_max_abs"], float(np.abs(a[4:] - b[4:]).max()))
    u["skor_ort_abs"].append(float(np.abs(a[4:] - b[4:]).mean()))
    guclu = a[4:].max(0) >= 0.5
    if guclu.any():
        u["guclu_capa"] = u.get("guclu_capa", 0) + int(guclu.sum())
        u["guclu_skor_max_abs"] = max(u.get("guclu_skor_max_abs", 0.0), float(np.abs(a[4:, guclu] - b[4:, guclu]).max()))
        u["guclu_kutu_max_abs"] = max(u.get("guclu_kutu_max_abs", 0.0), float(np.abs(a[:4, guclu] - b[:4, guclu]).max()))
        u.setdefault("_gs", []).append(np.abs(a[4:, guclu] - b[4:, guclu]).max(0))
        u.setdefault("_gk", []).append(np.abs(a[:4, guclu] - b[:4, guclu]).max(0))

rapor = {"cpu_kaynak": str(cpu_kok), "tidl_kaynak": str(tidl_kok), "kart": ot.get("kart"),
         "tidl_saglayicilar": ot.get("oturum_saglayicilar"), "tidl_secenek": ot.get("tidl_secenek"),
         "tidl_aktif": ot.get("tidl_aktif"), "tidl_dogrulama": ot.get("tidl_dogrulama"),
         "profil_dugum_saglayici": ot.get("profil_dugum_saglayici"),
         "model_sha256": {"cpu": oc["model_sha256"], "tidl": ot["model_sha256"]}, "setler": {}}
for set_adi, u in setler.items():
    sc, st = oc["setler"][set_adi], ot["setler"][set_adi]
    gf, so = u.pop("guven_fark"), u.pop("skor_ort_abs")
    if "_gs" in u:
        gs, gk = np.concatenate(u.pop("_gs")), np.concatenate(u.pop("_gk"))
        u["guclu_skor_p95_abs"] = float(np.percentile(gs, 95))
        u["guclu_kutu_p95_abs_px"] = float(np.percentile(gk, 95))
    u["ort_iou"] = u.pop("iou_toplam") / u["eslesen"] if u["eslesen"] else None
    u["guven_ort_abs_fark"] = float(np.mean(gf)) if gf else None
    u["skor_ort_abs"] = float(np.mean(so))
    u["eslesme_orani"] = u["eslesen"] / max(u["cpu_kutu"], u["tidl_kutu"], 1)
    rapor["setler"][set_adi] = {
        "cpu": sc,
        "tidl": st,
        "kutu_f1_fark": st["kutu_f1"] - sc["kutu_f1"],
        "hizlanma_model": sc["model_ort_ms"] / st["model_ort_ms"],
        "hizlanma_uctan": sc["uctan_ort_ms"] / st["uctan_ort_ms"],
        "uyum": u,
    }
def cma_fark(o):
    once, oturum = o.get("meminfo_once") or {}, o.get("meminfo_oturum") or {}
    if "CmaFree_kB" in once and "CmaFree_kB" in oturum:
        return once["CmaFree_kB"] - oturum["CmaFree_kB"]
    return None


rapor["bellek"] = {
    "not": "VmHWM ARM surecinin tepe bellegidir; C7x tarafindaki DMA/CMA ayrimi cma_oturum_kB ile gozlenir",
    "cpu": {"vm_oturum": oc.get("vm_oturum"), "vm_son": oc.get("vm_son"), "cma_oturum_kB": cma_fark(oc),
            "meminfo_once": oc.get("meminfo_once"), "meminfo_son": oc.get("meminfo_son")},
    "tidl": {"vm_oturum": ot.get("vm_oturum"), "vm_son": ot.get("vm_son"), "cma_oturum_kB": cma_fark(ot),
             "meminfo_once": ot.get("meminfo_once"), "meminfo_son": ot.get("meminfo_son")},
}
cikti.parent.mkdir(parents=True, exist_ok=True)
cikti.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
for set_adi, r in rapor["setler"].items():
    u = r["uyum"]
    print("{0}: n={1} F1 cpu={2:.4f} tidl={3:.4f} fark={4:+.4f} | eslesen {5}/{6}/{7} ort_iou={8} | "
          "guclu capa skor_p95={9:.4f} kutu_p95_px={10:.2f} | model ms cpu={11:.1f} tidl={12:.1f} x{13:.2f} | "
          "uctan p95 ms cpu={14:.1f} tidl={15:.1f} | fps uctan cpu={16:.2f} tidl={17:.2f}".format(
              set_adi, u["goruntu"], r["cpu"]["kutu_f1"], r["tidl"]["kutu_f1"], r["kutu_f1_fark"], u["eslesen"],
              u["cpu_kutu"], u["tidl_kutu"], None if u["ort_iou"] is None else round(u["ort_iou"], 4),
              u.get("guclu_skor_p95_abs", float("nan")), u.get("guclu_kutu_p95_abs_px", float("nan")),
              r["cpu"]["model_ort_ms"], r["tidl"]["model_ort_ms"], r["hizlanma_model"],
              r["cpu"]["uctan_p95_ms"], r["tidl"]["uctan_p95_ms"], r["cpu"]["fps_uctan"], r["tidl"]["fps_uctan"]))
b = rapor["bellek"]
print("bellek VmHWM MiB cpu={0} tidl={1} | CMA oturum kB cpu={2} tidl={3}".format(
    round((b["cpu"]["vm_son"] or {}).get("VmHWM", 0) / 2 ** 20, 1), round((b["tidl"]["vm_son"] or {}).get("VmHWM", 0) / 2 ** 20, 1),
    b["cpu"]["cma_oturum_kB"], b["tidl"]["cma_oturum_kB"]))
