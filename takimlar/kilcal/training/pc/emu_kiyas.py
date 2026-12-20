"""TIDL tam parça (öğretmen/öğrenci) PC emülatör kıyası: aynı görüntülerde CPU FP32 ONNX ile TIDL EP çıkışları + harita.
    python emu_kiyas.py <N> <ttf_artefakt> <stf_artefakt> [sayi=10]   (artefakt: ${TIDL_KOK}/kart18/pcbN_ttf_16_06)
Harita: cpu_haritalar (kenar_bant uygulanmadan ve uygulanarak). AE her iki tarafta CPU FP32."""
import sys, json, time
from pathlib import Path
import numpy as np, onnxruntime as ort
sys.path.insert(0, "${DEPO}/proje-efficientad/donusum")
from tidl_derle import oku, cpu_haritalar, kor, auroc
N, TA, SA = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); S = int(sys.argv[4]) if len(sys.argv) > 4 else 10
M = Path("${TIDL_KOK}/model"); yan = json.loads((M / f"temel_pcb{N}_ttf.json").read_text()); kb = yan.get("kenar_bant", 6)
T = Path(f"${TIDL_KOK}/veri_pcb{N}/test" if N != "1" else "${TIDL_KOK}/veri2/test")
ys = sorted(T.glob("*.png")); ys = [p for p in ys if p.name[0] == "n"][:S // 2] + [p for p in ys if p.name[0] != "n"][:S // 2]
cpu = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
def tidl(a):
    m = a.parent / (a.name + "_girdi.onnx")
    return ort.InferenceSession(str(m), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"artifacts_folder": str(a), "debug_level": 0}, {}])
ct, cs, ca = cpu(M / f"temel_pcb{N}_ttf.onnx"), cpu(M / f"temel_pcb{N}_stf.onnx"), cpu(M / f"temel_pcb{N}_atf.onnx")
tt, ts = tidl(TA), tidl(SA)
def kes(h): h = h.copy(); h[..., :kb, :] = h[..., -kb:, :] = h[..., :, :kb] = h[..., :, -kb:] = 0; return h
ic = lambda a: a[..., kb:-kb, kb:-kb].ravel()
r = {k: [] for k in ("t", "s", "ti", "si", "h", "hi", "h_t", "h_s")}; sf, sti = [], []
for p in ys:
    x = oku(p); t0 = time.time()
    a_t, a_s, a_a = ct.run(None, {"goruntu": x})[0], cs.run(None, {"goruntu": x})[0], ca.run(None, {"goruntu": x})[0]
    b_t, b_s = tt.run(None, {"goruntu": x})[0], ts.run(None, {"goruntu": x})[0]
    H = lambda t, s: cpu_haritalar(t, s, a_a, yan)[0]
    hf, hb = H(a_t, a_s), H(b_t, b_s)
    v = dict(t=kor(a_t.ravel(), b_t.ravel()), s=kor(a_s.ravel(), b_s.ravel()), h=kor(hf.ravel(), hb.ravel()),
             hi=kor(ic(hf), ic(hb)), ti=kor(ic(a_t), ic(b_t)), si=kor(ic(a_s), ic(b_s)), h_t=kor(ic(hf), ic(H(b_t, a_s))), h_s=kor(ic(hf), ic(H(a_t, b_s))))
    for k in r: r[k].append(v[k])
    sf.append(kes(hf).max()); sti.append(kes(hb).max())
    print(p.name, " ".join(f"{k} {v[k]:.4f}" for k in v), f"| maks|t| cpu {np.abs(a_t).max():.1f} ti {np.abs(b_t).max():.1f} s cpu {np.abs(a_s).max():.1f} ti {np.abs(b_s).max():.1f} | {time.time()-t0:.0f}s", flush=True)
e = [0 if p.name[0] == "n" else 1 for p in ys]
print("SONUC", N, TA.name, SA.name, " ".join(f"{k} {np.nanmean(v):.4f}/{np.nanmin(v):.4f}" for k, v in r.items()),
      "auroc", auroc(sf, e), "->", auroc(sti, e))
