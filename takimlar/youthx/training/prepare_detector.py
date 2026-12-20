"""Prepare a private YOLO zip using the school's normalized rectangles."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
from import_school import MAX_LINE, parse_row

LABELS = ['oil', 'discoloration', 'hole', 'scratch']
VAL = {6, 7, 10, 11}
TEST = {2, 3, 4, 8, 13}


def prepare(source, output):
    by_hash = defaultdict(list)
    ids = set()
    with source.open('rb') as stream:
        while line := stream.readline(MAX_LINE + 1):
            if len(line) > MAX_LINE:
                raise ValueError('Oversize record')
            sample, group, kind, raw, boxes = parse_row(json.loads(line))
            if sample in ids:
                raise ValueError('Duplicate submission ID')
            ids.add(sample)
            by_hash[hashlib.sha256(raw).digest()].append((sample, int(group[1:]), kind, raw, boxes))

    report = {'rows': len(ids), 'unique': len(by_hash), 'excluded': Counter(),
              'images': defaultdict(Counter), 'boxes': defaultdict(Counter),
              'groups': defaultdict(Counter)}
    with zipfile.ZipFile(output, 'x') as archive:
        for copies in by_hash.values():
            sample, group, kind, raw, boxes = copies[0]
            if len({(g, k) for _,g,k,_,_ in copies}) > 1:
                report['excluded']['conflict'] += 1
                continue
            if any(x['label'] not in LABELS for x in boxes):
                report['excluded']['unsupported'] += 1
                continue
            if len(copies)>1 and any(c[-1] != boxes for c in copies):
                report['excluded']['different_annotations'] += 1
                continue
            split = 'val' if group in VAL else 'test' if group in TEST else 'train'
            marks = []
            for mark in boxes:
                a,b,c,d = mark['box_10000']
                marks.append(f"{LABELS.index(mark['label'])} {(a+c)/20000:.6f} {(b+d)/20000:.6f} {(c-a)/10000:.6f} {(d-b)/10000:.6f}")
                report['boxes'][split][mark['label']] += 1
            with Image.open(io.BytesIO(raw)) as image:
                image.thumbnail((672,672))
                jpeg = io.BytesIO()
                image.convert('RGB').save(jpeg, format='JPEG', quality=91)
            archive.writestr(f'images/{split}/{sample}.jpg', jpeg.getvalue())
            archive.writestr(f'labels/{split}/{sample}.txt', '\n'.join(marks))
            report['images'][split][kind] += 1
            report['groups'][split][group] += 1
        if any(set(report['boxes'][s])!=set(LABELS) for s in ['train','val','test']):
            raise ValueError('Missing class in one or more splits. Revisit group assignments.')
        archive.writestr('data.yaml', 'train: images/train\nval: images/val\ntest: images/test\nnames: '+json.dumps(LABELS)+'\n')
        archive.writestr('report.json', json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    prepare(args.source, args.output)
