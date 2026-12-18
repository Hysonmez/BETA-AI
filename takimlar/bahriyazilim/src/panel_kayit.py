"""Explicit opt-in recording of cropped RGB only. One directory per playback."""
from collections import deque
import json
from pathlib import Path
from tempfile import mkdtemp
import numpy as np


class Recorder:
    def __init__(self, root, source):
        self.path=Path(mkdtemp(prefix=source+'-',dir=root))
        self.recent=deque(maxlen=100)
        self.index=0
        self.alarm=None
        print('Panel kaydı',self.path,flush=True)

    def append(self,rgb,config,result):
        t=float(config['t'])
        if self.recent and (t<=self.recent[-1][0] or t-self.recent[-1][0]>3):
            self.recent.clear()
            self.alarm=None
        while self.recent and t-self.recent[0][0]>5:
            self.recent.popleft()
        self.index+=1
        item=(t,rgb.copy(),json.dumps(config,allow_nan=False),json.dumps(result,allow_nan=False))
        self.recent.append(item)
        self.save('kare',[item])
        if result['state'] in ('near','limit'):
            if self.alarm is None or t-self.alarm>3:
                self.save('alarm',self.recent)
            self.alarm=t

    def save(self,prefix,items):
        times,images,config,results=zip(*items)
        path=self.path/f'{prefix}-{self.index:07d}.npz'
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,t=times,rgb=np.stack(images),ayar=config,sonuc=results)
        tmp.replace(path)
