"""Colab'da v5 listesi: Seraphim tamamı + v4 paketindeki diğer kümeler (renkli dronsuz hariç)."""
import json, os
def yukle(p):
    j = json.load(open(p)); an = {}
    for a in j['annotations']: an.setdefault(a['image_id'], []).append(a)
    return [(i, an.get(i['id'], [])) for i in j['images']]
l = yukle('veri/seraphim/coco/egitim.json') + [x for x in yukle('veri/egitim_v4.json') if '/veri/seraphim/' not in x[0]['file_name'] and '/sentetik/dronsuz_v1/' not in x[0]['file_name']]
img, ann = [], []
for i, a in l:
    img.append(dict(i, id=len(img) + 1))
    for x in a: ann.append(dict(id=len(ann) + 1, image_id=len(img), category_id=1, bbox=x['bbox'], area=x['area'], iscrowd=0))
assert len(img) == 111400, len(img); assert len({i['file_name'] for i in img}) == len(img)
json.dump(dict(images=img, annotations=ann, categories=[dict(id=1, name='dron')]), open('veri/egitim_v5.json', 'w'))
print('v5:', len(img), 'görüntü', len(ann), 'kutu, dronsuz %', round(100 * (1 - len({x['image_id'] for x in ann}) / len(img)), 1))
