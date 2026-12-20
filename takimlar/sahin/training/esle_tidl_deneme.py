"""Eslestirme cipe gider mi? (18.12, plan adim 0-1 fizibilite)

Kucuk ONNX modeli: kare tarifleri q [1,1,Qg,64] x harita tarifleri h [1,1,64,Hg] (IKISI DE degisken giris)
-> puan tablosu S [1,1,Qg,Hg] -> satir en iyisi (deger + yer) ve sutun en iyisi (deger + yer).
TIDL kisitlari (docs/supported_ops_rts_versions.md, 11_00_06_00): ArgMax yalniz axis=-3, ReduceMax yalniz yukseklik
(axis=-2) -> tablo Transpose ile dondurulup istenen eksen oraya getiriliyor.

Kullanim (ortam degiskenleri tidl_derle.py'deki gibi):
  python deney/esle_tidl_deneme.py yap   --qg 64 --hg 2048          -> model/esle_deneme.onnx
  python deney/esle_tidl_deneme.py derle --cikti model/tidl_esle_deneme
  python deney/esle_tidl_deneme.py kiyasla --cikti model/tidl_esle_deneme  (TIDL taklidi vs numpy)
"""
import argparse, os, pathlib, shutil, sys, time
import numpy as np

KOK = pathlib.Path(__file__).resolve().parent.parent


def model_yap_b(qg, hg, yol):
    """Dondurmesiz duzen: azaltilacak eksen dogrudan kanal (-3) eksenine gelecek sekilde yayinli MatMul.
    satir: hk [1,Hg,1,64] x qt [1,1,64,Qg] -> [1,Hg,1,Qg] -> ArgMax(1) -> [1,1,1,Qg]
    sutun: qk [1,Qg,1,64] x ht [1,1,64,Hg] -> [1,Qg,1,Hg] -> ArgMax(1) -> [1,1,1,Hg]"""
    import onnx
    from onnx import helper as h, TensorProto as T
    d = [h.make_node("MatMul", ["hk", "qt"], ["Sa"]),
         h.make_node("ArgMax", ["Sa"], ["satir_yer"], axis=1, keepdims=1),
         h.make_node("MatMul", ["qk", "ht"], ["Sb"]),
         h.make_node("ArgMax", ["Sb"], ["sutun_yer"], axis=1, keepdims=1)]
    g = h.make_graph(d, "esle_b",
                     [h.make_tensor_value_info("hk", T.FLOAT, [1, hg, 1, 64]),
                      h.make_tensor_value_info("qt", T.FLOAT, [1, 1, 64, qg]),
                      h.make_tensor_value_info("qk", T.FLOAT, [1, qg, 1, 64]),
                      h.make_tensor_value_info("ht", T.FLOAT, [1, 1, 64, hg])],
                     [h.make_tensor_value_info("satir_yer", T.INT64, [1, 1, 1, qg]),
                      h.make_tensor_value_info("sutun_yer", T.INT64, [1, 1, 1, hg])])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, yol)
    print("yazildi (b)", yol, "dugum", len(d))


def girdi(duzen, q, hh):
    """q [1,1,Qg,64], hh [1,1,64,Hg] -> modele giden sozluk"""
    if duzen == "a":
        return {"q": q, "h": hh}
    Q, H = q[0, 0], hh[0, 0]
    return {"hk": np.ascontiguousarray(H.T)[None, :, None, :], "qt": np.ascontiguousarray(Q.T)[None, None],
            "qk": Q[None, :, None, :].copy(), "ht": H[None, None].copy()}


def model_yap(qg, hg, yol):
    import onnx
    from onnx import helper as h, TensorProto as T
    d = []
    d.append(h.make_node("MatMul", ["q", "h"], ["S"]))                               # [1,1,Qg,Hg]
    # satir (her kare noktasi icin en iyi harita noktasi): Hg ekseni -3'e
    d.append(h.make_node("Transpose", ["S"], ["S_hq"], perm=[0, 3, 2, 1]))          # [1,Hg,Qg,1]
    d.append(h.make_node("ArgMax", ["S_hq"], ["satir_yer"], axis=1, keepdims=1))    # [1,1,Qg,1]
    d.append(h.make_node("Transpose", ["S"], ["S_t"], perm=[0, 1, 3, 2]))           # [1,1,Hg,Qg]
    d.append(h.make_node("ReduceMax", ["S_t"], ["satir_max"], axes=[2], keepdims=1))  # [1,1,1,Qg]
    # sutun (her harita noktasi icin en iyi kare noktasi): Qg ekseni -3'e
    d.append(h.make_node("Transpose", ["S"], ["S_qh"], perm=[0, 2, 1, 3]))          # [1,Qg,1,Hg]
    d.append(h.make_node("ArgMax", ["S_qh"], ["sutun_yer"], axis=1, keepdims=1))    # [1,1,1,Hg]
    d.append(h.make_node("ReduceMax", ["S"], ["sutun_max"], axes=[2], keepdims=1))  # [1,1,1,Hg]
    g = h.make_graph(d, "esle",
                     [h.make_tensor_value_info("q", T.FLOAT, [1, 1, qg, 64]),
                      h.make_tensor_value_info("h", T.FLOAT, [1, 1, 64, hg])],
                     [h.make_tensor_value_info("satir_yer", T.INT64, [1, 1, qg, 1]),
                      h.make_tensor_value_info("satir_max", T.FLOAT, [1, 1, 1, qg]),
                      h.make_tensor_value_info("sutun_yer", T.INT64, [1, 1, 1, hg]),
                      h.make_tensor_value_info("sutun_max", T.FLOAT, [1, 1, 1, hg])])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, yol)
    print("yazildi", yol, "dugum", len(d))


def ornek_veri(qg, hg, n, tohum=0):
    """Gercek harita tariflerinden: kare tarifleri = harita tarifi + gurultu (gercege benzesin diye)."""
    r = np.random.default_rng(tohum)
    z = np.load(KOK / "challenge-01/takimlar/sahin/model/harita_2021_0.5m.npz")
    ad = [k for k in z.files if z[k].ndim == 2 and z[k].shape[1] == 64][0]
    tanim = z[ad]
    cift = []
    for _ in range(n):
        hs = tanim[r.choice(len(tanim), hg, replace=False)].astype(np.float32)
        sec = r.choice(hg, qg, replace=False)
        qs = hs[sec] + r.normal(0, 0.08, (qg, 64)).astype(np.float32)
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        cift.append((qs[None, None], hs.T[None, None].copy(), sec))
    return cift


def oturum(model, cikti, derle, ayar=None, bit=8, katman16=""):
    import onnxruntime as rt
    tt = os.environ["TIDL_TOOLS_PATH"]
    s = {"tidl_tools_path": tt, "artifacts_folder": str(cikti), "debug_level": 1}
    if derle:
        s.update({"tensor_bits": bit, "max_num_subgraphs": 16, "accuracy_level": 1,
                  "advanced_options:calibration_frames": len(ayar), "advanced_options:calibration_iterations": 5,
                  "advanced_options:add_data_convert_ops": 3,
                  "advanced_options:c7x_firmware_version": "11_00_00_00"})
        if katman16:
            s["advanced_options:output_feature_16bit_names_list"] = katman16
        p = ["TIDLCompilationProvider", "CPUExecutionProvider"]
    else:
        p = ["TIDLExecutionProvider", "CPUExecutionProvider"]
    return rt.InferenceSession(model, providers=p, provider_options=[s, {}])


def main():
    an = argparse.ArgumentParser()
    an.add_argument("is_", choices=["yap", "derle", "kiyasla"])
    an.add_argument("--qg", type=int, default=64)
    an.add_argument("--hg", type=int, default=2048)
    an.add_argument("--bit", type=int, default=8)
    an.add_argument("--katman16", default="")
    an.add_argument("--duzen", choices=["a", "b"], default="a")
    an.add_argument("--model", default=str(KOK / "model/esle_deneme.onnx"))
    an.add_argument("--cikti", default=str(KOK / "model/tidl_esle_deneme"))
    a = an.parse_args()
    if a.is_ == "yap":
        return (model_yap_b if a.duzen == "b" else model_yap)(a.qg, a.hg, a.model)
    cikti = pathlib.Path(a.cikti)
    if a.is_ == "derle":
        if cikti.exists():
            shutil.rmtree(cikti)
        cikti.mkdir(parents=True)
        ayar = ornek_veri(a.qg, a.hg, 8, tohum=1)
        t0 = time.time()
        s = oturum(a.model, cikti, True, ayar, a.bit, a.katman16)
        for q, hh, _ in ayar:
            s.run(None, girdi(a.duzen, q, hh))
        del s
        print(f"DERLEME BITTI {time.time() - t0:.0f} sn")
        for b in sorted(cikti.rglob("*_tidl_net.bin")):
            print(b.name, f"ilk 4 bayt 0x{int.from_bytes(b.read_bytes()[:4], 'little'):08x}")
        if not list(cikti.rglob("*_tidl_net.bin")):
            print("UYARI: tidl_net.bin YOK -> hicbir sey cipe gitmedi")
        iz = cikti / "allowedNode.txt"
        print("allowedNode:", iz.read_text().split() if iz.exists() else "YOK")
        return
    # kiyasla: TIDL taklidi vs numpy
    s = oturum(a.model, cikti, False)
    veri = ornek_veri(a.qg, a.hg, 6, tohum=5)
    for i, (q, hh, sec) in enumerate(veri):
        r = dict(zip([o.name for o in s.get_outputs()], s.run(None, girdi(a.duzen, q, hh))))
        sy, uy = r["satir_yer"], r["sutun_yer"]
        S = q[0, 0] @ hh[0, 0]
        ny, nm, ky, km = S.argmax(1), S.max(1), S.argmax(0), S.max(0)
        sy, uy = sy.reshape(-1), uy.reshape(-1)
        # karsilikli en iyi esler (MNN): satir en iyisinin sutun en iyisi geri ayni satir mi
        mnn_n = {(i_, ny[i_]) for i_ in range(len(ny)) if ky[ny[i_]] == i_}
        mnn_t = {(i_, int(sy[i_])) for i_ in range(len(sy)) if 0 <= sy[i_] < len(uy) and uy[sy[i_]] == i_}
        print(f"ornek {i}: satir yer ayni {np.mean(sy == ny):.3f}, sutun yer ayni {np.mean(uy == ky):.3f}, "
              f"MNN numpy {len(mnn_n)} tidl {len(mnn_t)} ortak {len(mnn_n & mnn_t)}, "
              f"dogru es (numpy) {sum(ny[j] == sec[j] for j in range(len(sec)))}/{len(sec)}")


if __name__ == "__main__":
    main()
