"""pads>0 olan (simetrik) Conv'lardan once acik sifir Pad dugumu ekler, Conv pads=0 yapar."""
import onnx, sys, numpy as np
from onnx import helper, numpy_helper
m=onnx.load(sys.argv[1]); g=m.graph; yeni=[]; say=0
esik=int(sys.argv[3]) if len(sys.argv)>3 else 3
for n in g.node:
    if n.op_type=='Conv':
        a={x.name:x for x in n.attribute}
        p=list(a['pads'].ints) if 'pads' in a else [0]*4
        if max(p)>=esik:
            pn=n.name+'_acikpad'; pc=pn+'_c'
            g.initializer.append(numpy_helper.from_array(np.array([0,0,p[0],p[1],0,0,p[2],p[3]],np.int64),pc))
            yeni.append(helper.make_node('Pad',[n.input[0],pc],[pn+'_o'],name=pn,mode='constant'))
            n.input[0]=pn+'_o'; a['pads'].ints[:]=[0,0,0,0]; say+=1; print('pad',n.name,p)
    yeni.append(n)
del g.node[:]; g.node.extend(yeni)
onnx.checker.check_model(m); onnx.save(m,sys.argv[2]); print('degisen',say)
