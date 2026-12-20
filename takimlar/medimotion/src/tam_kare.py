"""Letterbox ve kareye ölçeklenmiş görünümü özgün koordinatlarda birleştir."""
import cv2
import numpy as np

from yolox_algilayici import on_isleme, nchw_float32


def infer_full_frame(model, image, input_name='images', mode='dual', score_threshold=.05):
    if mode not in ('letterbox', 'stretch', 'dual'):
        raise ValueError(f'Bilinmeyen görünüm: {mode}')
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError('Üç kanallı, boş olmayan BGR görüntü gerekli.')
    h, w = image.shape[:2]
    views = ['letterbox', 'stretch'] if mode == 'dual' and h != w else [
        'stretch' if mode == 'stretch' else 'letterbox']
    found = []
    for view in views:
        if view == 'letterbox':
            tensor, _ = on_isleme(image, giris_tipi='tensor(float)')
            sx = sy = 416 / max(h, w)
        else:
            resized = cv2.resize(image, (416, 416), interpolation=cv2.INTER_LINEAR)
            tensor = nchw_float32(resized)
            sx, sy = 416 / w, 416 / h
        rows = np.asarray(model.run(None, {input_name: tensor})[0]).reshape(-1, 6)
        # Filter padded detections in one NumPy operation, preserving row order.
        valid = np.isfinite(rows).all(axis=1)
        rows = rows[valid]
        labels = np.trunc(rows[:, 5])
        rows = rows[np.isin(labels, (0, 1, 2)) & (rows[:, 4].astype(np.float64) >= score_threshold)]
        # The original scalar float32 / Python-float operations use float64
        # under the supported NumPy 1.26 runtime. Keep their exact coordinates.
        coords = rows[:, :4].astype(np.float64) / np.array([sx, sy, sx, sy])
        coords = np.clip(coords, 0, [w, h, w, h])
        valid = (coords[:, 2] > coords[:, 0]) & (coords[:, 3] > coords[:, 1])
        for box, row in zip(coords[valid], rows[valid]):
            found.append([*box.tolist(), float(row[4]), int(row[5])])
    keep = []
    for label in (0, 1, 2):
        rows = [r for r in found if r[5] == label]
        if not rows:
            continue
        indices = cv2.dnn.NMSBoxes([[a, b, x-a, y-b] for a, b, x, y, _, _ in rows],
                                   [r[4] for r in rows], 0.0, .65)
        keep.extend(rows[int(i)] for i in np.asarray(indices).ravel())
    return sorted(keep, key=lambda r: r[4], reverse=True)
