"""Test setinde mAP@0.5 + gecikme ölçümü; sonuc.json yazar.

Ana metrik: mAP@0.5 (COCO 101 nokta enterpolasyonu, IoU 0,5), hassas kipte.
Ek metrikler: canlı kip mAP@0.5, sınıf AP'leri, küçük nesne AP'si,
0,25 güvende kesinlik/duyarlılık, uçtan uca ve yalnız hızlandırıcı gecikmesi.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tespit import Tespitci  # noqa: E402
import goruntu  # noqa: E402


def yolo_oku(p, W, H):
    k, c = [], []
    if os.path.exists(p):
        for l in open(p):
            s = l.split()
            if len(s) == 5:
                ci, x, y, w, h = int(s[0]), *map(float, s[1:])
                k.append([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
                c.append(ci)
    return np.array(k, np.float32).reshape(-1, 4), np.array(c, np.int64)


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / (aa[:, None] + bb[None, :] - kes + 1e-9)


def ap_hesapla(kayitlar, gt, sinif, esik=0.5, filtre=None):
    """kayitlar: [(goruntu, kutular, skorlar, siniflar)], gt: {goruntu: (kutular, siniflar)}.
    filtre(kutu) -> bool: yalnız bu gt'ler sayılır (ör. küçük nesne); filtre dışı gt ile
    eşleşen tespitler yok sayılır (COCO'daki alan aralığı mantığı)."""
    npos, tespit = 0, []
    gt_s = {}
    for g, (k, c) in gt.items():
        k = k[c == sinif]
        say = np.array([filtre(x) for x in k], bool) if filtre else np.ones(len(k), bool)
        gt_s[g] = (k, say, np.zeros(len(k), bool))
        npos += say.sum()
    for g, k, s, c in kayitlar:
        for kk, ss in zip(k[c == sinif], s[c == sinif]):
            tespit.append((ss, g, kk))
    if npos == 0:
        return float('nan'), 0, 0
    tespit.sort(key=lambda t: -t[0])
    tp, fp = [], []
    for ss, g, kk in tespit:
        gk, say, kullan = gt_s[g]
        if len(gk):
            o = iou(kk[None], gk)[0]
            o[kullan] = -1
            j = int(o.argmax())
            if o[j] >= esik:
                kullan[j] = True
                if say[j]:
                    tp.append(1); fp.append(0)
                continue
        if filtre and not filtre(kk):
            continue
        tp.append(0); fp.append(1)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / npos
    prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    noktalar = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, noktalar, side='left')
    ap = np.mean([prec[i] if i < len(prec) else 0.0 for i in idx])
    return float(ap), int(tp[-1]) if len(tp) else 0, int(npos)


def pr_hesapla(kayitlar, gt, guven, esik=0.5):
    tp = fp = fn = 0
    for g, k, s, c in kayitlar:
        gk, gc = gt[g]
        m = s >= guven
        k, c = k[m], c[m]
        kullan = np.zeros(len(gk), bool)
        for kk, cc in zip(k, c):
            if len(gk):
                o = iou(kk[None], gk)[0]
                o[(gc != cc) | kullan] = -1
                j = int(o.argmax())
                if o[j] >= esik:
                    kullan[j] = True; tp += 1; continue
            fp += 1
        fn += int((~kullan).sum())
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-seti', required=True)
    ap.add_argument('--sonuc', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--artifacts', default=None)
    ap.add_argument('--cpu', action='store_true', help='TIDL yerine CPU (karşılaştırma için)')
    ap.add_argument('--isinma', type=int, default=5)
    ap.add_argument('--cekirdekler', default='1,2', help="TIDL C7x çekirdekleri (AM67A'da iki tane); '1' = tek")
    ap.add_argument('--kesitler', default='2', help="hassas kip kesit ızgaraları: '2' = 2x2, '2,3' = 2x2 + 3x3")
    ap.add_argument('--birlestirme', default='nms', choices=['nms', 'wbf'])
    ap.add_argument('--cok-olcekli-ek', type=int, default=1,
                    help='1: ek metrik olarak çok ölçekli kip (2x2 + 3x3, 13 geçiş) de ölçülür; 0: atla')
    a = ap.parse_args()
    kesitler = tuple(int(x) for x in a.kesitler.split(','))

    det = Tespitci(a.model, a.artifacts, tidl=not a.cpu, guven=0.01, nms_esik=0.5,
                   cekirdekler=[int(x) for x in a.cekirdekler.split(',')])
    print(f'çalıştırıcı: {det.arka}, görüntü kütüphanesi: {goruntu.ARKA}', flush=True)
    gdir = os.path.join(a.test_seti, 'goruntuler')
    adlar = sorted(f for f in os.listdir(gdir) if f.lower().endswith(('.jpg', '.png')))
    gt, canli, hassas = {}, [], []
    uc_uca, hizlandirici, hassas_ms = [], [], []
    cok_ek = a.cok_olcekli_ek and kesitler == (2,)
    cok, cok_ms = [], []
    for i, f in enumerate(adlar):
        bgr = goruntu.oku(os.path.join(gdir, f))
        H, W = bgr.shape[:2]
        gt[f] = yolo_oku(os.path.join(a.test_seti, 'etiketler', os.path.splitext(f)[0] + '.txt'), W, H)
        t = time.perf_counter()
        k, s, c = det.tespit(bgr)
        sure = (time.perf_counter() - t) * 1000
        if i >= a.isinma:
            uc_uca.append(sure); hizlandirici.append(det.son_cikarim_ms)
        canli.append((f, k, s, c))
        t = time.perf_counter()
        hassas.append((f, *det.tespit_hassas(bgr, kesitler=kesitler, birlestirme=a.birlestirme)))
        hassas_ms.append((time.perf_counter() - t) * 1000)
        if i % 50 == 0:
            print(f'{i}/{len(adlar)} uçtan uca {sure:.1f} ms', flush=True)

    # Çok ölçekli ek ölçüm ayrı döngüde: ana kiplerin süre ölçümlerine karışmasın.
    for f in (adlar if cok_ek else []):
        bgr = goruntu.oku(os.path.join(gdir, f))
        t = time.perf_counter()
        cok.append((f, *det.tespit_hassas(bgr, kesitler=(2, 3), birlestirme=a.birlestirme)))
        cok_ms.append((time.perf_counter() - t) * 1000)

    def map50(kay, filtre=None):
        aps = [ap_hesapla(kay, gt, c, 0.5, filtre)[0] for c in range(2)]
        return float(np.nanmean(aps)), aps

    kucuk = lambda k: (k[2] - k[0]) * (k[3] - k[1]) < 32 * 32  # noqa: E731  (COCO "small")
    m_h, ap_h = map50(hassas)
    m_c, _ = map50(canli)
    m_k, _ = map50(hassas, kucuk)
    p, r = pr_hesapla(hassas, gt, 0.25)
    sonuc = {
        'metrik_adi': 'mAP@0.5',
        'metrik_degeri': round(m_h, 4),
        'fps': round(1000 / np.mean(uc_uca), 2) if uc_uca else None,
        'gecikme_ort_ms': round(float(np.mean(uc_uca)), 2) if uc_uca else None,
        'gecikme_p95_ms': round(float(np.percentile(uc_uca, 95)), 2) if uc_uca else None,
        'ornek_sayisi': len(adlar),
        'ek_metrikler': {
            'mAP50_canli_kip': round(m_c, 4),
            'AP50_tasit': round(ap_h[0], 4),
            'AP50_insan': round(ap_h[1], 4),
            'mAP50_kucuk_nesne': round(m_k, 4),
            'kesinlik_0.25': round(p, 4),
            'duyarlilik_0.25': round(r, 4),
            'hizlandirici_ms_ort': round(float(np.mean(hizlandirici)), 2) if hizlandirici else None,
            'hassas_kip_ms_ort': round(float(np.mean(hassas_ms)), 2),
            'hassas_kip_fps': round(1000 / float(np.mean(hassas_ms[a.isinma:] or hassas_ms)), 2),
            'hizlandirici_cekirdek_sayisi': len(det.oturumlar),
            'hassas_kip_parca_sayisi': sum(n * n for n in kesitler),
        },
    }
    if cok_ek:  # doğruluk öncelikli kip: 2x2 + 3x3 (13 geçiş); ana metrik gerçek zamanlı hassas kipte kalır
        m_o, ap_o = map50(cok)
        sonuc['ek_metrikler'].update({
            'mAP50_cok_olcekli': round(m_o, 4),
            'AP50_insan_cok_olcekli': round(ap_o[1], 4),
            'cok_olcekli_fps': round(1000 / float(np.mean(cok_ms[a.isinma:] or cok_ms)), 2),
        })
    # calistir.py: ek_metrikler değerleri ve isteğe bağlı alanlar sayı olmalı; NaN/None atılır.
    sonuc['ek_metrikler'] = {k: v for k, v in sonuc['ek_metrikler'].items() if v is not None and v == v}
    sonuc = {k: v for k, v in sonuc.items() if v is not None and v == v}
    os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
    if 'CIKTI_DIZINI' not in os.environ:  # geliştirme: tahminleri sakla (güven aralığı, boyut analizi)
        import pickle
        pickle.dump({'gt': gt, 'canli': canli, 'hassas': hassas},
                    open(os.path.join(os.path.dirname(os.path.abspath(a.sonuc)), 'tahminler.pkl'), 'wb'))
    json.dump(sonuc, open(a.sonuc, 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
