"""Prepare a new, isolated host tree. No training or device access."""
from pathlib import Path
import argparse
import shutil

import numpy as np

from training.prepare_ti16 import prepare as prefixes
from training.repack_ti16 import prepare as repack
from training.bench14 import batch
from src.model14 import encode

from select_ti16 import prepare as select_data
from balance_ti16 import prepare as balance
from heads_ti16 import prepare as scale_heads
from width_ti16 import prepare as width_heads


HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[2] / 'training'


def prepare(dest):
    dest=Path(dest)
    dest.mkdir(exist_ok=False,parents=True)
    x=dest/'inputs'
    identity=dest/'identity'
    fix=dest/'fix'
    ran=dest/'range'
    order=dest/'order'
    heads=dest/'heads'
    width=dest/'width'
    verify=dest/'verify'
    select_data(x)
    prefixes(identity,x/'cal14.npy',x/'probe14.npy','model/wave14.onnx')
    repack(identity,fix)
    ran.mkdir()
    shutil.copy(x/'range.npy',ran/'cal.npy')
    shutil.copy(fix/'dev.npy',ran/'dev.npy')
    for name in ('orig9','extra9','extra1'):
        (ran/name).mkdir()
        shutil.copy(fix/'pack2/model.onnx',ran/name)
    shutil.copy(x/'cal14.npy',ran/'orig9/cal.npy')
    balance(fix,x/'range.npy',order)
    scale_heads(ran,heads)
    width_heads(fix,x/'range.npy',width)
    verify.mkdir()
    for d in (identity,fix,ran,order,heads,verify):
        shutil.copy(TRAIN/'probe16.py',d)
        compiler=TRAIN/'compile_ti16.py' if d in (identity,fix) else HERE/'compile_range_ti16.py'
        shutil.copy(compiler,d/'compile_ti16.py')
    # Restore original units after output scaling.
    p=heads/'probe16.py'
    before='        return a.reshape(-1).copy()'
    if p.read_text().count(before)!=1:
        raise RuntimeError('unknown probe version')
    p.write_text(p.read_text().replace(before,'''        values = a.reshape(-1).copy()
        if stage in ('quarter','loghalf'):
            values[10:20] *= 2.
            if stage == 'quarter':
                values *= 2.
        return values'''))
    for d in (identity,fix):
        src=(TRAIN/'probe16.sh').read_text()
        if d==fix:
            src=src.replace('s5 s1 s2 s3 s4','stride4 pack2')
        (d/'probe16.sh').write_text(src)
    for p in ('verify_ti16.py','verify_ti16.sh'):
        shutil.copy(HERE/p,verify)
    np.save(verify/'dev.npy',encode(batch())[0])
    for name in ('probe16.py','probe16.sh','verify_ti16.py'):
        shutil.copy(HERE/('width_'+name),width/name)
    shutil.copy(HERE/'compile_range_ti16.py',width/'compile_ti16.py')
    shutil.copy(verify/'dev.npy',width/'dev345.npy')
    shutil.copy(HERE/'host_ti16.sh',dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest')
    prepare(**vars(ap.parse_args()))
