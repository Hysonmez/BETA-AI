"""Coordinate-level diagnostic of the first prefix. No new sensor data is produced."""
import argparse
import json
from pathlib import Path

import numpy as np


def describe(work,out):
    work=Path(work)
    result={}
    def read(part,kind):
        with np.load(work/part/('s1-'+kind+'.npz'), allow_pickle=False) as x:
            return x['dev'].reshape(32,24,4,8), (x['pulse_max'].reshape(16,4,10)>0)
    _,cpu=read('cpu','cpu')
    for engine in ('tidl16','tidl8'):
        host,hmask=read('emu',engine)
        observed,bmask=read('board',engine)
        if not np.array_equal(hmask,cpu):
            raise ValueError('deviation in emulator')
        diff=np.abs(host.astype(float)-observed)
        result[engine]=dict(input_pulses_per_location_cpu=cpu.sum(0).tolist(),
                            input_pulses_per_location_board=bmask.sum(0).tolist(),
                            missed=int(np.sum(cpu&~bmask)),spurious=int(np.sum(~cpu&bmask)),
                            output_equal_every_dev_channel=(diff.max((0,1))==0).astype(int).tolist(),
                            output_mae=np.round(diff.mean((0,1)),6).tolist())
    Path(out).write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('out')
    describe(**vars(ap.parse_args()))
