import glob, os, shutil, cv2, numpy as np, onnxruntime as ort

model_path = 'merged_best.onnx'
artifacts_dir = './tidl_artifacts'
shutil.rmtree(artifacts_dir, ignore_errors=True)
os.makedirs(artifacts_dir)

images = sorted(glob.glob('calib_images/*.*'))[:25]
assert len(images) >= 1, 'Missing images in calib_images/'

compile_options = {
    'tidl_tools_path': os.environ['TIDL_TOOLS_PATH'],
    'artifacts_folder': artifacts_dir,
    'tensor_bits': 16,
    'accuracy_level': 1,
    'advanced_options:calibration_frames': len(images),
    'advanced_options:calibration_iterations': 25,
    'debug_level': 1,
}

sess = ort.InferenceSession(model_path, providers=['TIDLCompilationProvider'], provider_options=[compile_options])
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
    print(f'Calibrated {idx}/{len(images)}: {img_path}')

print('Compilation complete!')
