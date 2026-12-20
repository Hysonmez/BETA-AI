"""Evaluate both int8 models on the same unmodified photos and separate stress tests."""
import json
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from PIL import Image
from check_pair import session
from train_color import labels,ROOT,BLUE,augment
from blend_color import out as OUT
from youthx.pair import classify

def check():
    paths,groups,masks=labels()
    models=[(session(str(d/'pair-int8.onnx')),json.loads((d/'pair.json').read_text())['thresholds']) for d in (ROOT,OUT)]
    results={}
    def measure(im,truth,keys):
        a=np.asarray(im.resize((196,196),Image.Resampling.BICUBIC),np.float32)
        for label,(model,threshold) in zip(('before','after'),models):
            h=model.run(None,{'rgb':a.transpose(2,0,1)[None]})[0]
            d=classify(None,h,threshold,(0,0,160,164))
            for key in keys:
                result=results.setdefault(key,{}).setdefault(label,dict(n=0,abstain=0,exact=0,hole=0,paint=0))
                result['n']+=1
                result['abstain']+=int(bool(d.error))
                result['exact']+=int(not d.error and d.flags==tuple(truth))
                result['hole']+=int(d.flags[0])
                result['paint']+=int(d.flags[1])
    with ZipFile("runs/YouthX750.zip") as z:
        def image(i):
            return Image.open(BytesIO(z.read(paths[i]))).convert('RGB')
        for i in np.flatnonzero(np.isin(groups,["test","round","val"])):
            h,p,c,_=masks[i].any(0).numpy()
            keys=[str(groups[i])]
            if h: keys.append('holes')
            if p: keys.append('spray')
            if c: keys.append('coloured')
            if i in BLUE and c: keys.append('blue')
            if not(h or p or c): keys.append('neither')
            measure(image(i).resize((160,164)),(h,p or c),keys)
        rng=np.random.default_rng(115)
        for i in [5,10,11,17,19,28,35,37,40,45,95,99]:
            assert groups[i]=='test' and not masks[i].any()
            for kind in ('object','shadow','colour','line','spray'):
                rgb,_=augment(np.asarray(image(i).resize((196,196))),kind,rng)
                measure(Image.fromarray(rgb).resize((160,164)),(False,kind not in ('object','shadow')),['stress_'+kind])
    print(results)
    (OUT/'comparison.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    check()
