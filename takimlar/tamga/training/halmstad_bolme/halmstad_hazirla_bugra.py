"""Halmstad (Svanström, CC0) videolarından YALNIZ eğitim + doğrulama karelerini çıkarır; test videolarına hiç dokunmaz.
Bölme: a/halmstad-bolme dalındaki bolme.json. Kare seçimi Aracı A'nın halmstad_bol.py'siyle aynı:
  eğitim: dron her 5. etiketli kare, diğerleri her 10. kare | doğrulama: dron her 10. etiketli kare, diğerleri her 20. kare
Kullanım: halmstad_hazirla.py <Video_V> <bolme.json> <çıktı>"""
import io, json, sys
from pathlib import Path
import cv2, numpy as np, scipy.io as sio

def etiket_oku(yol):
    """MATLAB groundTruth (MCOS) → kare başına DRONE kutusu [x, y, w, h] ya da None."""
    b = sio.loadmat(yol)['__function_workspace__'].tobytes(); n = int.from_bytes(b[12:16], 'little')
    r = sio.matlab._mio5.MatFile5Reader(io.BytesIO(b'MATLAB 5.0 MAT-file'.ljust(124) + b'\x00\x01IM' + b[8:16 + n]))
    r.initialize_read(); r.mat_stream.seek(128); hd, _ = r.read_var_header()
    for x in r.read_var_array(hd, process=False).ravel()[0]['MCOS'].ravel()[0]['arr'].ravel():
        if isinstance(x, np.ndarray) and x.dtype.names and 'LabelData' in x.dtype.names:
            k = [np.asarray(s, float).reshape(-1, 4) for s in x.ravel()[0]['LabelData']['DRONE'].ravel()]
            cok = sum(len(s) > 1 for s in k)
            if cok: print('  birden çok kutulu kare:', Path(yol).name, cok)
            return [s if len(s) else None for s in k]
    raise ValueError(f'etiket bulunamadı: {yol}')

def kutu(satir, W, H):
    x, y, w, h = satir; x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    return x0, y0, x1 - x0, y1 - y0

def main(V, bolme, cik):
    V, cik = Path(V), Path(cik); kat = [{'id': 1, 'name': 'dron'}]
    for yer, klasor, cikti, ad_d, ad_o in (('egitim', 'egitim', 'halmstad_egitim.json', 5, 10), ('dogrulama', 'dogrulama', 'halmstad_dogrulama.json', 10, 20)):
        (cik / klasor).mkdir(parents=True, exist_ok=True); img, ann = [], []
        for ad in sorted(a for a, y in json.load(open(bolme)).items() if y == yer):
            dron = ad.split('_')[1] == 'DRONE'; c = cv2.VideoCapture(str(V / f'{ad}.mp4')); n = int(c.get(7))
            e = etiket_oku(V / f'{ad}_LABELS.mat') if dron else None
            sec = set([i for i in range(min(n, len(e))) if e[i] is not None][::ad_d] if dron else range(0, n, ad_o)); i = 0
            while sec:
                ok, k = c.read()
                if not ok: print('  okunamayan kare', ad, sorted(sec)[:5]); break
                if i in sec:
                    sec.discard(i); H, W = k.shape[:2]; p = f'{klasor}/{ad.lower()}_k{i:04d}.jpg'
                    cv2.imwrite(str(cik / p), k, [cv2.IMWRITE_JPEG_QUALITY, 95]); img.append(dict(id=len(img) + 1, file_name=p, width=W, height=H))
                    for s in (e[i] if dron else []):
                        x, y, w, h = kutu(s, W, H)
                        ann.append(dict(id=len(ann) + 1, image_id=len(img), category_id=1, bbox=[x, y, w, h], area=w * h, iscrowd=0))
                i += 1
        json.dump(dict(images=img, annotations=ann, categories=kat), open(cik / cikti, 'w')); print(yer, len(img), 'kare,', len(ann), 'kutu')

if __name__ == '__main__': main(*sys.argv[1:4])
