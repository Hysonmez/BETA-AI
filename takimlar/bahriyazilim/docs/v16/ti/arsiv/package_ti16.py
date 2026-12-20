"""Package only approved motion inputs, graphs, runners and TI artifacts."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile


def package(base, out):
    base=Path(base)
    out=Path(out)
    files=['full.npy','archive_ti16.sh','archive_ti16.py','pack_ti16.py','sequential_ti16.py']
    for p in ['a1','a16','a32','a96','range4/a1']:
        files.append(p+'/model.onnx')
        if p.startswith('a'):
            files.append(p+'/cpu.onnx')
        for f in ['allowedNode.txt','onnxrtMetaData.txt','subgraph_0_tidl_net.bin','subgraph_0_tidl_io_1.bin']:
            files.append(p+'/tidl16/'+f)
    sums=''.join(hashlib.sha256((base/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files)
    (base/'sha256.txt').write_text(sums)
    with tarfile.open(out,'w:gz',compresslevel=9) as tf:
        for f in files+['sha256.txt']:
            data=(base/f).read_bytes()
            info=tarfile.TarInfo('archive16/'+f)
            info.mode=0o700 if f.endswith('.sh') else 0o600
            info.size=len(data)
            tf.addfile(info,io.BytesIO(data))
    print(out.name,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base')
    parser.add_argument('out')
    package(**vars(parser.parse_args()))
