"""Prepare only reviewed training and forward validation blocks. No score labels."""
import argparse
from pathlib import Path
import numpy as np
from src.wave17 import Network as Wave
from src.stop16 import Network as Stop,Settings
from .fit16 import windows,TRAIN,DEV
from .source17 import follow

def sequences(part):
    if part not in ('fit','dev'):raise ValueError(part)
    for i in (TRAIN if part=='fit' else DEV):
        g,y,_=windows(i)
        yield str(i),int(i>=6),g,y[:,0]
    for k,t,g,y in follow(part):
        ii=np.arange(19,len(g)-11)
        if part=='dev': ii=ii[ii+11<len(t)//2]
        yield k,2,g[ii[:,None]+np.arange(-19,1)],y[ii+2]

def export(folder):
    a,b=Wave(),Stop(Settings.load().seed)
    folder.mkdir(exist_ok=True,parents=True)
    for part in ('fit','dev'):
        parts=[]
        for key,f,g,y in sequences(part):
            z=np.concatenate([np.stack([a.infer(x),b.infer(x)],1)
                              for x in np.array_split(g,1+len(g)//384)])
            parts.append((g,y,z,np.full(len(y),f),np.repeat(key,len(y))))
            print(part,key,len(y),len(parts),flush=True)
        np.savez(folder/(part+'.npz'),**{k:np.concatenate(v) for k,v in zip(('g','y','z','f','keys'),zip(*parts))})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    export(p.parse_args().folder)
