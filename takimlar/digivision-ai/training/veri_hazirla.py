"""Veri hazırlama: video düzeyinde sızıntısız bölme + eğitim önbelleği.

Kaynak yalnızca OKUNUR (veri_kopya). Çıktı yeni klasöre yazılır.
- Her kare bir "video grubuna" atanır; bir grup yalnız tek bölmeye girer.
- Kimliği belirsiz numaralı diziler (teknofest_2021_p (N), 000123.jpg ...) N//200
  dilimlerine ayrılır ve yalnız train/val'e girer; test bunlardan hiç almaz.
- Tam kareler uzun kenarı 1920 olacak şekilde küçültülür.
- Eğitim için 4K karelerden 2x2 kesit (1920x1080 civarı) üretilir: küçük nesneler.
"""
import argparse, csv, os, random, re, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
BELIRSIZ = re.compile(r'^(teknofest_2021_p|tekno-\d+|tekno_ornek|holy_v2|holy_images|frame|frame_post_\d+|[a-z]+_posta_\d*|posta_\d+_frame|teknofest_on\w*|\d+)$', re.I)


def grup_anahtari(stem):
    m = re.match(r'^(.*?)[\s_-]*\((\d+)\)$', stem)
    if m:
        on, n = m.group(1), int(m.group(2))
    else:
        m = re.match(r'^(.*?)[-_ ]?(\d+)$', stem)
        on, n = (m.group(1), int(m.group(2))) if m else (stem, 0)
    on = on.strip(' -_')
    if on == '' or BELIRSIZ.match(on) or BELIRSIZ.match(on.split('-')[0]):
        return f'{on or "sayi"}#{n // 200}', True
    return on, False


def etiket_oku(p):
    out = []
    if os.path.exists(p):
        for l in open(p):
            s = l.split()
            if len(s) == 5:
                out.append((int(s[0]), *map(float, s[1:])))
    return out


def yaz_etiket(p, kutular):
    with open(p, 'w') as f:
        for c, x, y, w, h in kutular:
            f.write(f'{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n')


def kesit_etiketleri(kutular, W, H, x0, y0, cw, ch, min_gorunur=0.5):
    out = []
    for c, x, y, w, h in kutular:
        bx0, by0, bx1, by1 = (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H
        ix0, iy0 = max(bx0, x0), max(by0, y0)
        ix1, iy1 = min(bx1, x0 + cw), min(by1, y0 + ch)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        alan = (bx1 - bx0) * (by1 - by0)
        if alan <= 0 or (ix1 - ix0) * (iy1 - iy0) / alan < min_gorunur:
            continue
        out.append((c, ((ix0 + ix1) / 2 - x0) / cw, ((iy0 + iy1) / 2 - y0) / ch, (ix1 - ix0) / cw, (iy1 - iy0) / ch))
    return out


def isle(is_):
    img_p, lbl_p, bolme, ad, cikti, uzun = is_
    kutular = etiket_oku(lbl_p)
    with Image.open(img_p) as im:
        im = im.convert('RGB')
        W, H = im.size
        s = min(1.0, uzun / max(W, H))
        tam = im.resize((round(W * s), round(H * s)), Image.BILINEAR) if s < 1 else im
        tam.save(f'{cikti}/images/{bolme}/{ad}.jpg', quality=92)
        yaz_etiket(f'{cikti}/labels/{bolme}/{ad}.txt', kutular)
        n = 1
        if bolme == 'train' and max(W, H) >= 3000:
            cw, ch = int(W * 0.55), int(H * 0.55)  # %10 örtüşmeli 2x2
            for i, (x0, y0) in enumerate([(0, 0), (W - cw, 0), (0, H - ch), (W - cw, H - ch)]):
                k = kesit_etiketleri(kutular, W, H, x0, y0, cw, ch)
                if not k:
                    continue
                kes = im.crop((x0, y0, x0 + cw, y0 + ch))
                s2 = min(1.0, uzun / max(cw, ch))
                if s2 < 1:
                    kes = kes.resize((round(cw * s2), round(ch * s2)), Image.BILINEAR)
                kes.save(f'{cikti}/images/{bolme}/{ad}__k{i}.jpg', quality=92)
                yaz_etiket(f'{cikti}/labels/{bolme}/{ad}__k{i}.txt', k)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kaynak', required=True)
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--isci', type=int, default=16)
    ap.add_argument('--uzun', type=int, default=1920)
    ap.add_argument('--test-oran', type=float, default=0.12)
    ap.add_argument('--val-oran', type=float, default=0.08)
    a = ap.parse_args()
    if os.path.abspath(a.cikti).startswith(os.path.abspath(a.kaynak)):
        sys.exit('çıktı kaynak içinde olamaz')

    kareler = []
    for alt in ('train', 'test'):
        d = os.path.join(a.kaynak, alt)
        for f in sorted(os.listdir(d)):
            st, uz = os.path.splitext(f)
            if uz.lower() == '.jpg':
                g, bel = grup_anahtari(st)
                kareler.append((os.path.join(d, f), os.path.join(d, st + '.txt'), g, bel, st))
    gruplar = defaultdict(list)
    for k in kareler:
        gruplar[k[2]].append(k)

    rnd = random.Random(1453)
    net = sorted(g for g in gruplar if not gruplar[g][0][3])
    rnd.shuffle(net)
    toplam = len(kareler)
    atama, say = {}, defaultdict(int)
    for g in net:  # test yalnız kimliği net videolardan
        if say['test'] < a.test_oran * toplam and len(gruplar[g]) < 0.02 * toplam:
            atama[g] = 'test'
        elif say['val'] < a.val_oran * toplam:
            atama[g] = 'val'
        else:
            atama[g] = 'train'
        say[atama[g]] += len(gruplar[g])
    belirsiz = sorted(g for g in gruplar if gruplar[g][0][3])
    rnd.shuffle(belirsiz)
    for g in belirsiz:  # belirsizler: yalnız train/val
        atama[g] = 'val' if say['val'] < (a.val_oran + 0.02) * toplam and rnd.random() < 0.15 else 'train'
        say[atama[g]] += len(gruplar[g])

    for b in ('train', 'val', 'test'):
        os.makedirs(f'{a.cikti}/images/{b}', exist_ok=True)
        os.makedirs(f'{a.cikti}/labels/{b}', exist_ok=True)
    isler, satirlar = [], []
    for i, (ip, lp, g, bel, st) in enumerate(kareler):
        b = atama[g]
        ad = f'k{i:06d}'
        isler.append((ip, lp, b, ad, a.cikti, a.uzun))
        satirlar.append((ad, b, g, int(bel), os.path.relpath(ip, a.kaynak)))
    with open(f'{a.cikti}/bolme.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['ad', 'bolme', 'video_grubu', 'kimlik_belirsiz', 'kaynak_dosya'])
        w.writerows(satirlar)
    print('kare sayıları:', dict(say), 'grup:', len(gruplar), flush=True)

    uretilen = 0
    with ProcessPoolExecutor(a.isci) as ex:
        for j, n in enumerate(ex.map(isle, isler, chunksize=8)):
            uretilen += n
            if j % 2000 == 0:
                print(f'{j}/{len(isler)}', flush=True)
    with open(f'{a.cikti}/data.yaml', 'w') as f:
        f.write(f'path: {os.path.abspath(a.cikti)}\ntrain: images/train\nval: images/val\ntest: images/test\n'
                'names:\n  0: tasit\n  1: insan\n')
    print('bitti, toplam görüntü:', uretilen)


if __name__ == '__main__':
    main()
