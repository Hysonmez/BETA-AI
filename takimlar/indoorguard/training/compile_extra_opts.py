#!/usr/bin/env python3
"""Quick experiment driver: compile an ONNX model with extra TIDL provider options.

Usage: python3 compile_extra_opts.py <model.onnx> <outdir> <frames> <iters> <calib_dir> '<json options>'
"""
import glob, json, os, pathlib, shutil, sys
import cv2, numpy as np, onnxruntime as ort

model_path, outdir, frames, iters, calib, opts_json = sys.argv[1:7]
outdir = pathlib.Path(outdir)
artifacts_dir = outdir / "tidl_artifacts"
shutil.rmtree(artifacts_dir, ignore_errors=True)
artifacts_dir.mkdir(parents=True)

model_link = outdir / "model.onnx"
if model_link.exists() or model_link.is_symlink():
    model_link.unlink()
shutil.copyfile(model_path, model_link)

images = sorted(glob.glob(os.path.join(calib, "*.*")))[: int(frames)]
assert images, "missing calib images"

compile_options = {
    "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
    "artifacts_folder": str(artifacts_dir),
    "tensor_bits": 8,
    "accuracy_level": 1,
    "advanced_options:calibration_frames": len(images),
    "advanced_options:calibration_iterations": int(iters),
    "debug_level": 1,
}
compile_options.update(json.loads(opts_json))

sess = ort.InferenceSession(str(model_link), providers=["TIDLCompilationProvider"], provider_options=[compile_options])
inp = sess.get_inputs()[0]
_, _, ih, iw = inp.shape
for idx, img_path in enumerate(images, 1):
    frame = cv2.imread(img_path)
    if frame is None:
        continue
    h, w = frame.shape[:2]
    scale = min(iw / w, ih / h)
    nw, nh = round(w * scale), round(h * scale)
    left, top = (iw - nw) // 2, (ih - nh) // 2
    canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))
    x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    sess.run(None, {inp.name: x})
    print(f"Calibrated {idx}/{len(images)}: {img_path}")
print("Compilation complete!")
