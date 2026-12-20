"""Rebuild notebook sources, retain original holdouts, and augment training only."""
import collections
import copy
import hashlib
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASE = Path('/tmp/medimotion-work')
RAW = Path('/tmp/medimotion-data')
OUTPUT = RAW / 'improved-coco'
spec = importlib.util.spec_from_file_location(
    'builder', BASE / 'checkout/takimlar/medimotion/training/veri_hazirla.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def safe_write(z, member, root):
    target = (root / member.filename).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(member.filename)
    if member.is_dir():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(z.read(member))


def phash(image):
    gray = cv2.cvtColor(cv2.resize(image, (32, 32)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    dct = cv2.dct(gray)[:8, :8].flatten()[1:]
    return dct > np.median(dct)


def main():
    # Train from the Linux filesystem: opening thousands of images through
    # /mnt/c is much slower than reading the supplied ZIP once.
    incoming = Path('/mnt/c/Users/Kullanıcı/Downloads/archive.zip')
    speed = RAW / 'speed-bump-v3'
    with zipfile.ZipFile(incoming) as z:
        for m in z.infolist():
            safe_write(z, m, speed)
    rdd = RAW / 'rdd2022_acik'
    countries = ('Czech', 'India', 'Japan', 'Norway', 'United_States', 'China_MotorBike')
    with zipfile.ZipFile(RAW / 'RDD2022.zip') as outer:
        for country in countries:
            name = f'RDD2022/{country}.zip'
            local = RAW / 'rdd-country-zips' / f'{country}.zip'
            local.parent.mkdir(exist_ok=True)
            if not local.exists():
                with outer.open(name) as src, local.open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src, dst)
            with zipfile.ZipFile(local) as z:
                members = z.infolist()
                needed = []
                image_stems = set()
                for m in members:
                    if m.filename.endswith('.xml'):
                        node = ET.fromstring(z.read(m))
                        if any(obj.findtext('name') == 'D40' for obj in node.findall('object')):
                            needed.append(m)
                            image_stems.add(Path(m.filename).stem)
                needed.extend(m for m in members if '/images/' in m.filename
                              and Path(m.filename).stem in image_stems)
                for m in needed:
                    safe_write(z, m, rdd)
                print(country, 'extracted', len(needed), flush=True)
    coco = RAW / 'coco'
    with zipfile.ZipFile(RAW / 'coco-val2017.zip') as z:
        for m in z.infolist():
            safe_write(z, m, coco)
    with zipfile.ZipFile(RAW / 'coco-annotations.zip') as z:
        safe_write(z, z.getinfo('annotations/instances_val2017.json'), coco)

    records = builder.voc_xml_oku(rdd, {'D40': 'cukur'}, 'voc_0')
    records += builder.coco_oku(coco / 'annotations/instances_val2017.json',
                               coco / 'val2017',
                               dict.fromkeys(('car', 'motorcycle', 'bus', 'truck'), 'arac'),
                               'coco_0', 2500, 42)
    records += builder.yolo_oku(speed, {'0': 'kasis'}, 'yolo_0')
    splits = builder.bolumle(records, .15, .10, 42)
    print('original notebook split counts', {s: len(v) for s, v in splits.items()}, flush=True)
    original_counts = {s: len(v) for s, v in splits.items()}
    if original_counts != {'train': 4984, 'val': 996, 'test': 666}:
        raise ValueError('Reconstructed source counts differ from notebook; inspect before training')

    def identity(record):
        # Group Roboflow augmentations conservatively by source name. Names can
        # collide; over-grouping removes data rather than leaking it across splits.
        path = record['gorsel']
        return ('yolo', path.name.split('.rf.')[0]) if record['grup'].startswith('yolo') else (record['grup'], path.name)

    reserved = set()
    reserved_bytes = set()
    kept = {}
    dropped = collections.Counter()
    for split in ('test', 'val', 'train'):
        kept[split] = []
        new_ids, new_hashes = set(), set()
        for record in splits[split]:
            key = identity(record)
            digest = hashlib.sha256(record['gorsel'].read_bytes()).hexdigest()
            if key in reserved or digest in reserved_bytes:
                dropped[split] += 1
                continue
            kept[split].append(record)
            new_ids.add(key)
            new_hashes.add(digest)
        reserved.update(new_ids)
        reserved_bytes.update(new_hashes)

    # Do not train on a pilot source even if it was included in an older model.
    pilot = BASE / 'checkout/takimlar/medimotion/test-setleri/pilot8/images'
    pilot_hashes = [phash(cv2.imread(str(p))) for p in pilot.iterdir() if p.suffix.lower() in ('.jpg', '.png', '.jpeg')]
    blocked, blocked_keys = [], set()
    for record in kept['train']:
        if not record['grup'].startswith('yolo'):
            continue
        im = cv2.imread(str(record['gorsel']))
        hashes = (phash(im), phash(cv2.flip(im, 1)))
        distance = min(int(np.count_nonzero(a != b)) for a in hashes for b in pilot_hashes)
        if distance <= 10:
            blocked_keys.add(identity(record))
            blocked.append({'source': str(record['gorsel']), 'pilot_phash_distance': distance})
    kept['train'] = [r for r in kept['train'] if identity(r) not in blocked_keys]

    # Aspect augmentation addresses square-stretched source images. Boxes follow
    # exactly the same transform. Validation and all test images stay unchanged.
    wide_root = RAW / 'wide-training'
    wide_root.mkdir(exist_ok=True)
    wide_records = []
    for i, record in enumerate(kept['train']):
        if not any(b['sinif'] == 'kasis' for b in record['kutular']):
            continue
        im = cv2.imread(str(record['gorsel']))
        h, w = im.shape[:2]
        new_w = round(w * 16 / 9)
        target = wide_root / f'wide_{i:06d}.jpg'
        if not cv2.imwrite(str(target), cv2.resize(im, (new_w, h))):
            raise OSError(target)
        item = copy.deepcopy(record)
        item['gorsel'], item['width'] = target, new_w
        for box in item['kutular']:
            box['bbox'][0] *= new_w / w
            box['bbox'][2] *= new_w / w
        wide_records.append(item)
    manifest = {s: [{'source': str(r['gorsel']), 'group': repr(identity(r)),
                     'sha256': hashlib.sha256(r['gorsel'].read_bytes()).hexdigest()}
                    for r in rows] for s, rows in kept.items()}
    kept['train'].extend(wide_records)
    summary = builder.coco_yaz(kept, OUTPUT, kopyala=False)
    audit = {'original_counts': original_counts, 'removed_cross_split': dict(dropped),
             'pilot_similar_training_sources_excluded': blocked,
             'wide_training_views': len(wide_records), 'summary': summary,
             'note': 'Existing checkpoint already saw its original training set. This is development validation, not independent evidence.'}
    (OUTPUT / 'source-manifest.json').write_text(json.dumps(manifest, indent=2))
    (OUTPUT / 'preparation-audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
