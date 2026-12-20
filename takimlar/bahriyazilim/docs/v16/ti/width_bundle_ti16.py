"""Create a portable bundle with diagnostic tensors, no raw records or labels."""
import argparse
import hashlib
import io
import tarfile
from pathlib import Path


def package(src, out, stages):
    src = Path(src)
    files = ['probe16.py','probe16.sh','dev.npy','dev345.npy','verify_ti16.py']
    for s in stages:
        files.append(s+'/model.onnx')
        for engine in ('tidl8','tidl16'):
            for name in ['allowedNode.txt','onnxrtMetaData.txt','subgraph_0_tidl_net.bin',
                         'subgraph_0_tidl_io_1.bin']:
                files.append(s+'/'+engine+'/'+name)
    if len(files)!=len(set(files)) or any(not (src/p).is_file() for p in files):
        raise ValueError('invalid bundle')
    sums = ''.join(hashlib.sha256((src/p).read_bytes()).hexdigest()+'  '+p+'\n' for p in files)
    with tarfile.open(out, 'w:gz', compresslevel=9) as tf:
        for p in files+['sha256.txt']:
            data = sums.encode() if p=='sha256.txt' else (src/p).read_bytes()
            if p.startswith('/') or '..' in Path(p).parts:
                raise ValueError('relative paths only')
            info = tarfile.TarInfo('probe16/'+p)
            info.size = len(data)
            info.mode = 0o700 if p.endswith('.sh') else 0o600
            tf.addfile(info, io.BytesIO(data))
    print(hashlib.sha256(Path(out).read_bytes()).hexdigest(),out,Path(out).stat().st_size)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('stages', nargs='*', default=['wide','tile'])
    package(**vars(ap.parse_args()))
