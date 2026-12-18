"""YOLO txt etiketlerini YOLOX'un beklediği COCO json'a çevirir.
Kullanım: python coco_yap.py <veri_hazir>   -> <veri_hazir>/annotations/{train,val,test}.json
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

SINIFLAR = ['tasit', 'insan']


def boyut(p):
    with Image.open(p) as im:
        return im.size


def main(kok):
    os.makedirs(f'{kok}/annotations', exist_ok=True)
    for b in ('train', 'val', 'test'):
        adlar = sorted(f for f in os.listdir(f'{kok}/images/{b}') if f.endswith('.jpg'))
        with ThreadPoolExecutor(16) as ex:
            boyutlar = list(ex.map(boyut, [f'{kok}/images/{b}/{f}' for f in adlar]))
        images, anns = [], []
        for i, (f, (W, H)) in enumerate(zip(adlar, boyutlar), 1):
            images.append({'id': i, 'file_name': f, 'width': W, 'height': H})
            for l in open(f'{kok}/labels/{b}/{f[:-4]}.txt'):
                s = l.split()
                if len(s) != 5:
                    continue
                c, x, y, w, h = int(s[0]), *map(float, s[1:])
                bw, bh = w * W, h * H
                if bw < 1 or bh < 1:
                    continue
                anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': c + 1,
                             'bbox': [round((x - w / 2) * W, 2), round((y - h / 2) * H, 2), round(bw, 2), round(bh, 2)],
                             'area': round(bw * bh, 2), 'iscrowd': 0})
        json.dump({'images': images, 'annotations': anns,
                   'categories': [{'id': i + 1, 'name': n} for i, n in enumerate(SINIFLAR)]},
                  open(f'{kok}/annotations/{b}.json', 'w'))
        print(b, len(images), 'görüntü', len(anns), 'kutu')


if __name__ == '__main__':
    main(sys.argv[1])
