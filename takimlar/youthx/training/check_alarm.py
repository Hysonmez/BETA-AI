"""Benchmark phone ZIP or local Gemstone .npz recordings without sending images."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import numpy as np
import onnxruntime as ort
from PIL import Image


def samples(source, roi):
    if source.is_file():
        with ZipFile(source) as archive:
            for f in sorted(archive.namelist()):
                if f.startswith('images/test/') and f.endswith('.jpg'):
                    label=archive.read(f.replace('images/', 'labels/').replace('.jpg','.txt')).strip()
                    yield ('defect' if label else 'fabric'), Image.open(BytesIO(archive.read(f))).convert('RGB')
    else:
        for f in sorted(source.glob('*.npz')):
            with np.load(f,allow_pickle=False) as r:
                if str(r['source'])!='camera':
                    continue
                im=Image.fromarray(r['pixels'])
                if roi:
                    x,y,w,h=roi
                    im=im.crop((x,y,x+w,y+h))
                yield str(r['label']),im


class Alarm:
    def __init__(self, path, threads=4):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=threads
        self.session=ort.InferenceSession(str(path), opt, providers=['CPUExecutionProvider'])
        self.threshold=json.loads(path.with_suffix('.json').read_text())['threshold']
        self.size=self.session.get_inputs()[0].shape[-1]

    def score(self, im):
        arr=np.asarray(im.convert('RGB').resize((self.size,self.size),Image.Resampling.BICUBIC),np.float32)
        return float(self.session.run(None,{'rgb':arr.transpose(2,0,1)[None]})[0].item())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('--roi',type=Path)
    args=p.parse_args()
    model=Alarm(args.model)
    counts={}
    times=[]
    for label,image in samples(args.data,json.loads(args.roi.read_text()) if args.roi else None):
        start=perf_counter()
        score=model.score(image)
        times.append((perf_counter()-start)*1000)
        counts.setdefault(label,Counter(alarm=0,silent=0))['alarm' if score>=model.threshold else 'silent']+=1
    if not times:
        raise ValueError('No samples')
    print(json.dumps(dict(threshold=model.threshold, counts=counts,
                          median_ms=round(float(np.median(times)),1),frames=len(times)),indent=2))
