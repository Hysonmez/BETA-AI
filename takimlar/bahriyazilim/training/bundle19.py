"""Compile the three timing branches into one CPU ONNX graph. No fitting."""
import io,json,hashlib
import numpy as np
import torch
from torch import nn
import onnx
from onnx import compose,helper
from src.fusion19 import MODEL,DOC,ROOT
from src.wave17 import SEEDS
from src.stop16 import Settings

def norm(a):
    return ((a*a).sum(-1)).sqrt()

def lag(a,k):
    return torch.cat([a[:,:1].expand(-1,k,-1),a[:,:-k]],1)

class Encode(nn.Module):
    def forward(self,g):
        power=(g*g).sum(-1)
        s=(.04+power.mean(1,keepdim=True)).sqrt()
        v=g/s.unsqueeze(-1)
        scale=torch.log(s).expand(-1,20)
        speed=power.sqrt()
        b=[speed/s,scale]
        for k in (1,2,4,8):
            u=v[:,k:]
            w=v[:,:-k]
            zeros=torch.zeros((1,k))
            for q in ((u*w).sum(-1),norm(u-w)):
                b.append(torch.cat((zeros,q),-1))
        basic=torch.stack(b,-1).clamp(-6,6)
        d=v-lag(v,1)
        c=d-lag(d,1)
        sp=norm(g)
        extra=torch.stack([norm(v+1.5*d),(v*d).sum(-1),norm(c),(c*v).sum(-1),
                           torch.log(1+sp),(sp<=1.5).float()],-1)
        stop=torch.cat([basic,extra],-1).clamp(-6,6)
        wave=[norm(v),scale,torch.log(1+speed),norm(d),(d*v).sum(-1),norm(c),(c*v).sum(-1),
              norm(v+2*d),norm(v+2*d+c)]
        for k in (2,3,5,9):
            diff=v-lag(v,k)
            wave.extend([norm(diff),(diff*v).sum(-1),norm(v+(2./k)*diff)])
        smooth=(v+lag(v,1)+lag(v,2))/3
        wave.extend([norm(smooth),norm(v-smooth),norm(lag(smooth,2)-smooth)])
        return torch.stack(wave,-1).clamp(-7,7),stop,basic,s

class Decode(nn.Module):
    def forward(self,x,y,z,b,c,s):
        # Match float64 denormalization used by the reference implementation.
        a=(x.double()+y.double()+z.double())/3
        b=b.double()
        gain=s.double()
        u=(a[:,:10].clamp(0,6).exp()-1)*gain
        tails=(a[:,39:42].clamp(0,6).exp()-1)*gain
        upper=.75*tails[:,1:2]+.125*(tails[:,0:1]+tails[:,2:3])
        p=1/(1+torch.exp(-a[:,10:11].clamp(-24,24)))
        w=torch.cat([u,a[:,20:30],p,upper,a[:,30:39]],1)
        t=torch.cat([(b[:,:10].clamp(0,5).exp()-1)*gain,b[:,10:20],
                     1/(1+torch.exp(-b[:,20:21].clamp(-30,30))),
                     (b[:,21:22].clamp(0,5).exp()-1)*gain,b[:,22:]],1)
        return w,t,c*s,s

def export(model,inputs,inp,out):
    buf=io.BytesIO()
    torch.onnx.export(model.eval(),inputs,buf,input_names=inp,output_names=out,
                      opset_version=13,dynamo=False,do_constant_folding=True)
    return onnx.load_from_string(buf.getvalue())

def remap(model,names):
    for node in model.graph.node:
        for items in (node.input,node.output):
            for i,name in enumerate(items):
                if name in names:items[i]=names[name]
    return list(model.graph.node),list(model.graph.initializer)

def build():
    torch.manual_seed(1919)
    seed=Settings.load().seed
    paths=[f'v17/wave-{i}' for i in SEEDS]+[f'v16/stop-{seed}','gru09']
    before=export(Encode(),(torch.ones(1,20,3),),['gyro'],['wave','stop','base','scale'])
    nodes=list(before.graph.node)
    weights=list(before.graph.initializer)
    xs={}
    sources={}
    for i,(path,signal) in enumerate(zip(paths,['wave']*3+['stop','base'])):
        f=ROOT/'model'/(path+'.onnx')
        sources[path]=hashlib.sha256(f.read_bytes()).hexdigest()
        orig=onnx.load(f)
        if orig.opset_import[0].version!=13:raise ValueError(path)
        model=compose.add_prefix(orig,f'b{i}_')
        xs[f'x{i}']=model.graph.output[0].name
        a,b=remap(model,{model.graph.input[0].name:signal})
        nodes+=a;weights+=b
    after=export(Decode(),tuple(torch.ones(1,k) for k in (42,42,42,31,10,1)),list(xs)+['sn'],['w','t','r','s'])
    after=compose.add_prefix(after,'head_')
    a,b=remap(after,{'head_'+k:v for k,v in dict(xs,sn='scale').items()})
    graph=helper.make_graph(nodes+a,'STABIL_V19',before.graph.input,after.graph.output,weights+b)
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)],ir_version=7)
    onnx.checker.check_model(model)
    f=MODEL/'fast/clock.onnx'
    f.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,f)
    info=dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),source=sources,nodes=len(graph.node))
    (DOC/'fast').mkdir(exist_ok=True)
    (DOC/'fast/clock.json').write_text(json.dumps(info,indent=2)+'\n')
    print('built',info['sha256'],info['nodes'])
if __name__=='__main__':build()
