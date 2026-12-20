"""Tek modeli tek C7x cekirdeginde sinirli sayida calistirir. Saglik denemesi icindir.

Her adim aninda yazilir; takilan adim logdan okunur. Girdi sabit tohumlu rastgele veridir,
dogruluk olcumu degildir.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

p = argparse.ArgumentParser()
p.add_argument("--model", type=Path, required=True)
p.add_argument("--artifacts", type=Path, required=True)
p.add_argument("--cekirdek", type=int, required=True)
p.add_argument("--debug", type=int, default=1)
p.add_argument("--tekrar", type=int, default=20)
p.add_argument("--cikti", type=Path, required=True)
a = p.parse_args()
T0 = time.perf_counter()


def adim(metin):
    print("[adim {0:.1f}s] {1}".format(time.perf_counter() - T0, metin), flush=True)


cpu = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
g = cpu.get_inputs()[0]
sekil = [d if isinstance(d, int) else 1 for d in g.shape]
rng = np.random.default_rng(0)
girdi = rng.random(sekil, dtype=np.float32) if "float" in g.type else rng.integers(0, 255, size=sekil).astype(np.uint8)
adim("girdi {0} {1} {2}".format(g.name, sekil, g.type))
secenek = {"artifacts_folder": str(a.artifacts), "debug_level": a.debug, "core_number": a.cekirdek}
sonuc = {"model": str(a.model), "artifacts": str(a.artifacts), "tidl_secenek": secenek, "girdi_turu": g.type}
adim("oturum olusturuluyor")
so = ort.SessionOptions()
so.enable_profiling = True
so.profile_file_prefix = str(a.cikti.parent / (a.cikti.stem + "_profil"))
a.cikti.parent.mkdir(parents=True, exist_ok=True)
s = ort.InferenceSession(str(a.model), sess_options=so,
                         providers=[("TIDLExecutionProvider", secenek), "CPUExecutionProvider"])
sonuc["saglayicilar"] = s.get_providers()
adim("oturum hazir {0}".format(sonuc["saglayicilar"]))
if "TIDLExecutionProvider" not in sonuc["saglayicilar"]:
    raise SystemExit("TIDL saglayicisi oturumda yok")
t = time.perf_counter()
cikti_tidl = s.run(None, {g.name: girdi})
sonuc["ilk_cagri_ms"] = (time.perf_counter() - t) * 1000.0
adim("ilk cagri tamam {0:.1f} ms".format(sonuc["ilk_cagri_ms"]))
sureler = []
for _ in range(a.tekrar):
    t = time.perf_counter()
    cikti_tidl = s.run(None, {g.name: girdi})
    sureler.append((time.perf_counter() - t) * 1000.0)
adim("{0} tekrar tamam".format(a.tekrar))
sureler.sort()
sonuc["tidl_ort_ms"] = statistics.fmean(sureler)
sonuc["tidl_p95_ms"] = sureler[min(len(sureler) - 1, int(len(sureler) * 0.95))]
cikti_cpu = cpu.run(None, {g.name: girdi})
sonuc["cikti_sekil"] = {"tidl": [list(x.shape) for x in cikti_tidl], "cpu": [list(x.shape) for x in cikti_cpu]}
sonuc["cpu_tidl_max_abs_fark"] = [float(np.abs(x.astype(np.float32) - y.astype(np.float32)).max())
                                  if x.shape == y.shape else None for x, y in zip(cikti_tidl, cikti_cpu)]
cagri = {}
for kayit in json.loads(Path(s.end_profiling()).read_text(encoding="utf-8")):
    if (isinstance(kayit, dict) and kayit.get("cat") == "Node" and str(kayit.get("name", "")).endswith("_kernel_time")
            and (kayit.get("args") or {}).get("provider") == "TIDLExecutionProvider"):
        cagri[kayit["name"]] = cagri.get(kayit["name"], 0) + 1
izin = a.artifacts / "allowedNode.txt"
beklenen = int(izin.read_text().split()[0]) if izin.is_file() else None
sonuc["tidl_dogrulama"] = {"beklenen_alt_graf": beklenen, "gorulen_alt_graf": len(cagri),
                           "calistirma": 1 + a.tekrar, "alt_graf_cagri": cagri}
sonuc["tidl_aktif"] = (len(cagri) > 0 and (beklenen is None or len(cagri) == beklenen)
                       and all(v == 1 + a.tekrar for v in cagri.values()))
a.cikti.write_text(json.dumps(sonuc, indent=2) + "\n", encoding="utf-8")
print(json.dumps(sonuc, indent=2), flush=True)
adim("bitti")
if not sonuc["tidl_aktif"]:
    raise SystemExit("TIDL dogrulanmadi: CPU donusu var veya alt graf eksik")
