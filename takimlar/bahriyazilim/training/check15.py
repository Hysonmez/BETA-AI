"""Recompute the nine local CPU comparisons from the shipped ONNX files."""
import csv,json,tempfile
from pathlib import Path
import numpy as np
from .compare15 import read,replay,combine,MODES,REPORT
from .check13 import compare

def main():
    data=read()
    allruns={}
    for method in MODES:
        allruns[method]=replay(method,data)
        print(method,'OK',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        result=combine(allruns,Path(tmp))
    reference=json.loads((REPORT/'summary.json').read_text())
    compare(reference,result,'summary')
    with np.load(REPORT/'choices.npz',allow_pickle=False) as archive:
        for method,r in allruns.items():
            sig=np.array([[x['ix'],x['step'],int(x['advised'])] for x in r['rows']],dtype=np.int64)
            np.testing.assert_array_equal(sig,archive[method],err_msg=method)
    print('V1.5 shared CPU comparison OK',len(MODES),'methods',len(allruns[MODES[0]]['rows']),'rows per method')
if __name__=='__main__':main()
