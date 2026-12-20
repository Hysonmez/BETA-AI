"""Kayıtlı model çıktılarının farklı ortamlarda yeniden üretilebilirliğini ölçer."""
import os, time, json, platform
from pathlib import Path
import numpy as np
import onnxruntime as ort

root = Path(os.environ['TAKIM_DIZINI']).resolve()
dest = Path(os.environ['CIKTI_DIZINI']).resolve()
dest.mkdir(parents=True, exist_ok=True)
data = Path(os.environ['TEST_SETI']) / 'masked_v2_board_replay.npz'
model = root / 'model/rescue_vla_masked_initial_v2.onnx'
cases = json.loads((root/'model/EXPORT_REPORT.json').read_text())['board_cases']
if len(cases)!=10 or len(set(cases))!=10:
    raise ValueError('Beklenen 10 test kaydı bulunamadı')
print('RESCUE-VLA | kayıtlı girdiler |',platform.machine())
session=ort.InferenceSession(str(model),providers=['CPUExecutionProvider'])
print('ONNX Runtime',ort.__version__, 'oturum',session.get_providers())
ins=[v.name for v in session.get_inputs()]
outs=[v.name for v in session.get_outputs()]
if (len(ins),len(outs))!=(13,6):
    raise ValueError('Beklenmeyen ONNX giriş/çıkış sayısı')
rows=[]
with np.load(data,allow_pickle=False) as z:
    for case in cases:
        x={n:z[case+'__in__'+n] for n in ins}
        if not rows:
            session.run(outs,x)
        start=time.perf_counter()
        y=session.run(outs,x)
        ms=1000*(time.perf_counter()-start)
        bad=[]
        for n,value in zip(outs,y):
            ref=z[case+'__out__'+n]
            if value.shape!=ref.shape or value.dtype!=ref.dtype:
                raise ValueError(case+' / '+n+' boyut veya tür uyuşmazlığı')
            if value.dtype==np.bool_:
                ok=np.array_equal(value,ref)
            else:
                ok=np.isfinite(value).all() and np.isfinite(ref).all() and np.allclose(value,ref,rtol=1e-4,atol=1e-4)
            if not ok:
                bad.append(n)
        rows.append(dict(case=case,ms=ms,uyumsuz=bad))
        print(case,round(ms,2),'ms',bad or 'PASS',flush=True)
times=[r['ms'] for r in rows]
score=sum(not r['uyumsuz'] for r in rows)/len(rows)
result=dict(metrik_adi='referans_cikti_uyumu',metrik_degeri=score,
            gecikme_ort_ms=float(np.mean(times)),gecikme_p95_ms=float(np.percentile(times,95)),
            ornek_sayisi=len(rows))
for name,obj in [('ayrinti',rows),('sonuc',result)]:
    (dest/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
print(result)
