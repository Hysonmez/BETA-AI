"""Encode inspection images with a local DINOv2-S/14 checkpoint."""
from pathlib import Path
from zipfile import ZipFile
import io
import time
import sys
import numpy as np
import torch
from PIL import Image
from transformers import Dinov2Model

EXCLUDE = {'38c96e2d-ee3d-43f4-b9c4-a796d2b6be1f'}
GRID = 28


def prepare(image):
    rgb = np.asarray(image.convert('RGB').resize((GRID*14, GRID*14),Image.Resampling.BICUBIC))
    return ((rgb.astype(np.float32) / 255 - np.float32([.485,.456,.406])) /
            np.float32([.229,.224,.225])).transpose(2,0,1)


def model(path):
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    return Dinov2Model.from_pretrained(str(path),local_files_only=True).to(device).eval()


@torch.inference_mode()
def encode(net, images):
    x = torch.from_numpy(np.stack(images)).to(net.device)
    h = net(x,output_hidden_states=True)
    return torch.cat((torch.nn.functional.layer_norm(h.hidden_states[8],(384,)), h.last_hidden_state),
                     dim=-1).cpu().numpy()


def extract(archive, checkpoint, out):
    net = model(checkpoint)
    print(net.device, flush=True)
    start=time.time()
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        paths=sorted(p for p in z.namelist() if p.startswith('images/') and Path(p).stem not in EXCLUDE)
        for i in range(0,len(paths),6):
            block=paths[i:i+6]
            target=out/f'{i:04d}.npy'
            if target.exists():
                continue
            ims=[prepare(Image.open(io.BytesIO(z.read(p)))) for p in block]
            feats=encode(net,ims)
            np.save(target,feats.astype(np.float16))
            if i%60==0:
                print(i,len(paths),feats.shape,round(time.time()-start,1),flush=True)
        (out/'images.txt').write_text('\n'.join(paths))


if __name__=='__main__':
    extract(*map(Path,sys.argv[1:]))
