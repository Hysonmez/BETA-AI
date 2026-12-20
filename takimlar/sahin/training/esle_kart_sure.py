"""Kartta: ayni blok (Qg x Hg) icin cip (TIDL) ile numpy eslestirme suresi. Kartta root + /opt/t3-edgeai-env ile calistir.
python3 esle_kart_sure.py <model.onnx> <artifacts_klasoru> <Qg> <Hg> [tekrar]"""
import sys, time, numpy as np, onnxruntime as rt
m, art, qg, hg = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = int(sys.argv[5]) if len(sys.argv) > 5 else 30
print("saglayicilar", rt.get_available_providers())
s = rt.InferenceSession(m, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                        provider_options=[{"artifacts_folder": art}, {}])
r = np.random.default_rng(0)
Q = r.normal(size=(qg, 64)).astype(np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
H = r.normal(size=(hg, 64)).astype(np.float32); H /= np.linalg.norm(H, axis=1, keepdims=True)
def hazirla():
    return {"hk": H[None, :, None, :], "qt": np.ascontiguousarray(Q.T)[None, None],
            "qk": Q[None, :, None, :], "ht": np.ascontiguousarray(H.T)[None, None]}
try:
    print("ilk calistirma basliyor", flush=True); t0 = time.perf_counter(); s.run(None, hazirla()); print(f"ilk calistirma bitti {(time.perf_counter()-t0)*1000:.0f} ms", flush=True)
    for _ in range(2): s.run(None, hazirla())
    t = time.perf_counter()
    for _ in range(n): out = s.run(None, hazirla())
    tc = (time.perf_counter() - t) / n * 1000
    t = time.perf_counter()
    for _ in range(n):
        c = Q @ H.T; j = c.argmax(1); i = c.argmax(0)
    tn = (time.perf_counter() - t) / n * 1000
    print(f"Qg {qg} Hg {hg}: cip {tc:.2f} ms | numpy {tn:.2f} ms | satir ayni {np.mean(out[0].reshape(-1) == j):.3f} sutun ayni {np.mean(out[1].reshape(-1) == i):.3f}")
finally:
    s = None
    import gc; gc.collect()
