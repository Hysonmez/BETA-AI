"""İnce ayar verisi: veri_hazir/train + 4K olmayan karelerden hassas kip ölçeğinde 2x2 kesit.

Hassas kip çıkarımda kareyi %15 örtüşmeli 2x2 parçaya böler (parça = 0,575 W x 0,575 H) ve
her parçayı 960x544'e büyütür. 4K kareler için bu ölçekte kesitler zaten var (__k*); 1920 ve
altı karelerde yok. Bu betik onları üretir. veri_hazir'a yazmaz; çıktı veri_ft/ (sembolik bağ + yeni kesit).
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma'))  # çalışma klasörü (takim/, veri_hazir/, model_cikti/)
KAY, CIK = K + '/veri_hazir', K + '/veri_ft'
sys.path.insert(0, K + '/araclar')
from veri_hazirla import etiket_oku, yaz_etiket, kesit_etiketleri

def isle(ad):
    kut = etiket_oku(f'{KAY}/labels/train/{ad}.txt')
    if not kut:
        return 0
    with Image.open(f'{KAY}/images/train/{ad}.jpg') as im:
        im = im.convert('RGB'); W, H = im.size
        if max(W, H) <= 1536:  # hassas kip bu karelerde kesit yapmaz
            return 0
        cw, ch = int(W * 0.575), int(H * 0.575)
        n = 0
        for i, (x0, y0) in enumerate([(0, 0), (W - cw, 0), (0, H - ch), (W - cw, H - ch)]):
            k = kesit_etiketleri(kut, W, H, x0, y0, cw, ch)
            if not k:
                continue
            im.crop((x0, y0, x0 + cw, y0 + ch)).save(f'{CIK}/images/train/{ad}__t{i}.jpg', quality=92)
            yaz_etiket(f'{CIK}/labels/train/{ad}__t{i}.txt', k); n += 1
    return n

if __name__ == '__main__':
    for b in ('train', 'val', 'test'):
        os.makedirs(f'{CIK}/images/{b}', exist_ok=True); os.makedirs(f'{CIK}/labels/{b}', exist_ok=True)
    for b in ('val', 'test'):
        for d in ('images', 'labels'):
            for f in os.listdir(f'{KAY}/{d}/{b}'):
                h = f'{CIK}/{d}/{b}/{f}'
                if not os.path.lexists(h): os.symlink(f'{KAY}/{d}/{b}/{f}', h)
    tum = sorted(f[:-4] for f in os.listdir(f'{KAY}/images/train'))
    for d, uz in (('images', '.jpg'), ('labels', '.txt')):
        for a in tum:
            h = f'{CIK}/{d}/train/{a}{uz}'
            if not os.path.lexists(h): os.symlink(f'{KAY}/{d}/train/{a}{uz}', h)
    kesitli = {a.split('__')[0] for a in tum if '__k' in a}
    tamlar = [a for a in tum if '__' not in a and a not in kesitli]
    with ProcessPoolExecutor(8) as ex:
        n = sum(ex.map(isle, tamlar, chunksize=64))
    print('4K olmayan tam kare', len(tamlar), 'yeni kesit', n)
