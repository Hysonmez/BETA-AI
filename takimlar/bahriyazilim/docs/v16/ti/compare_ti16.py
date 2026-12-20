"""Verify matching graph, tensor and TI bytecode identities before comparison."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

EXPECTED = {'s1': 3, 's2': 5, 's3': 7, 's4': 9, 's5': 9, 'pack2': 10, 'stride4': 9,
            'orig9':10,'extra1':10,'extra9':10,'peak9':10,'mix9':10,'rev9':10,'loghalf':10,'quarter':10,
            'wide':10,'tile':10,'conv':9}


def read(path):
    m = json.loads(path.with_suffix('.json').read_text())
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as data:
        block = {k: data[k] for k in data.files}
    if not all(np.isfinite(v).all() for v in block.values()):
        raise ValueError('non-finite results')
    if (len(block['dev']) != 32 or len(block['scales']) != 70
            or len(block['pulse_max']) != 640 or len(block['reference']) != 1):
        raise ValueError('unexpected sample count')
    if len(np.unique(block['dev'], axis=0)) != m['distinct_dev']:
        raise ValueError('subset identity check failed')
    if int((block['pulse_max'] > 0).sum()) != m['pulse_responses']:
        raise ValueError('impulse count mismatch')
    return m, block


def check(a,b):
    for k in ('input_sha256', 'model_sha256', 'stage'):
        if a[k] != b[k]:
            raise ValueError(f'{k} mismatch')
    if a['engine'] == b['engine'] != 'cpu' and a['artifacts'] != b['artifacts']:
        raise ValueError('different TI artifact bytes')


def metric(a,b):
    if a.shape != b.shape:
        raise ValueError('shape mismatch')
    diff = np.abs(a.astype(float)-b.astype(float))
    den = np.abs(a).sum(dtype='d')
    return round(float(diff.mean()),7), round(float(diff.max()),7), round(float(diff.sum()/den),7) if den else None


def check_log(log, expected):
    txt = Path(log).read_text(errors='replace')
    pairs = re.findall(r'Offloaded Nodes\s*-\s*(\d+),\s*Total Nodes\s*-\s*(\d+)',txt)
    if not pairs or any(int(a)!=int(b) or int(a)!=expected for a,b in pairs):
        raise ValueError('offload not verified '+str(log))
    return f'{expected}/{expected}'


def compare(work, out, stages, board=None, bits=(16,8)):
    work, out = Path(work), Path(out)
    board = Path(board) if board else None
    rows = []
    for stage in stages:
        cr, cpu = read(work / 'cpu' / f'{stage}-cpu')
        if board:
            cc, local = read(board / f'{stage}-cpu')
            check(cr,cc)
            cpu_max = metric(cpu['dev'],local['dev'])[1]
            if cpu_max > 2.e-4:
                raise ValueError('board CPU differs')
        for bit in bits:
            key = f'{stage}-tidl{bit}'
            me, emu = read(work / 'emu' / key)
            check(cr,me)
            sl = check_log(work / stage / f'test{bit}.log', EXPECTED[stage])
            diff = metric(cpu['dev'],emu['dev'])
            d = dict(stage=stage, bits=bit, nodes_x86=sl, pulses_cpu=cr['pulse_responses'],
                     pulses_x86=me['pulse_responses'], dev_distinct_cpu=cr['distinct_dev'],
                     dev_distinct_x86=me['distinct_dev'], x86_mae=diff[0],
                     x86_max=diff[1], x86_rel_l1=diff[2], x86_repeat_max=me['repeat_max'],
                     x86_scale_median=np.median(me['scales_distinct']), model_sha256=me['model_sha256'],
                     input_sha256=me['input_sha256'], io_sha256=me['artifacts']['subgraph_0_tidl_io_1.bin'],
                     net_sha256=me['artifacts']['subgraph_0_tidl_net.bin'])
            if board:
                mb, obs = read(board / key)
                check(me,mb)
                s = check_log(board / f'{key}.log', EXPECTED[stage])
                o = metric(local['dev'],obs['dev'])
                g = metric(emu['dev'],obs['dev'])
                d.update(nodes_board=s, cpu_portability_max=cpu_max,
                         pulses_board=mb['pulse_responses'], dev_distinct_board=mb['distinct_dev'],
                         board_mae=o[0], board_max=o[1], board_rel_l1=o[2], board_repeat_max=mb['repeat_max'],
                         board_scale_median=np.median(mb['scales_distinct']), board_x86_mae=g[0],
                         board_x86_max=g[1], board_reference_x86_max=metric(emu['reference'], obs['reference'])[1],
                         board_scale_x86_mae=metric(emu['scales'],obs['scales'])[0],
                         board_cpu_scale_mae=metric(local['scales'],obs['scales'])[0],
                         board_zero_misses=int(np.sum((local['pulse_max']>0)&(obs['pulse_max']==0))),
                         board_spurious=int(np.sum((local['pulse_max']==0)&(obs['pulse_max']>0))))
            rows.append(d)
            print(stage,bit,'CPU, emu pulses',d['pulses_cpu'],d['pulses_x86'],'MAE',d['x86_mae'],
                  'board pulses',d.get('pulses_board'),'MAE vs CPU',d.get('board_mae'),'vs emu',d.get('board_x86_mae'))
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work')
    p.add_argument('out')
    p.add_argument('stages', nargs='*',default=['s1','s2','s3','s4','s5'])
    p.add_argument('--board')
    p.add_argument('--bits',type=int,nargs='+',choices=[8,16],default=[16,8])
    compare(**vars(p.parse_args()))
