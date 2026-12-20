"""Compare frame presence only, on identical crops and revised annotations."""
from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
import onnxruntime as ort
from PIL import Image
from train_pair import dataset, report, ROOT
from youthx.review import detect


def session(path):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    return ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])


def check():
    paths,groups,mask=dataset()
    truth=mask.any(1).numpy()
    old=session('runs/detect-v2/preview.onnx')
    model=session(str(ROOT/'pair-int8.onnx'))
    thresholds = json.loads((ROOT/'pair.json').read_text())['thresholds']
    prev=np.zeros_like(truth)
    now=np.zeros_like(truth)
    with ZipFile("runs/YouthX750.zip") as z:
        for i in np.flatnonzero(np.isin(groups,["test","round","val"])):
            image=Image.open(BytesIO(z.read(paths[i]))).convert('RGB').resize((160,164))
            hits=detect(old,image,(0,0,160,164))
            prev[i]=[any(d.kind==k for d in hits) for k in ('hole','discoloration')]
            rgb=np.asarray(image.resize((196,196),Image.Resampling.BICUBIC),np.float32)
            logits=model.run(None,{'rgb':rgb.transpose(2,0,1)[None]})[0]
            score=1/(1+np.exp(-np.sort(logits.reshape(-1,2),axis=0)[-2:].mean(0)))
            now[i]=score>=thresholds
    result={"preview":report(groups,truth,prev),"pair":report(groups,truth,now)}
    print(result)
    (ROOT/"comparison-int8.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    check()
