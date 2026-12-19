"""CNN dalını sabit boyutlarda dışarı aktar ve CPU'da sayısal eşliği sına."""
import json
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as N, TensorProto as T
import onnxruntime as ort
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from iklim7.iklim import KOK, csv_oku
from iklim7.ufuk import hazirla, hesap


def olustur(p):
    # NCHW 1×2×1×10. 1×3 evrişim, zaman ekseninde 1D-CNN'e eşdeğer.
    param = [np.array(p['w']).reshape(3,2,12).transpose(2,1,0)[:,:,None,:],
             p['b'], np.array(p['c']).T, p['d']]
    init = [N.from_array(np.asarray(a,dtype=np.float32),name=k)
            for k,a in zip('wbcd',param)]
    ops = [H.make_node('Conv',['x','w','b'],['a'],kernel_shape=[1,3]),
           H.make_node('Relu',['a'],['r']),
           H.make_node('GlobalAveragePool',['r'],['s']),
           H.make_node('Flatten',['s'],['flat'],axis=1),
           H.make_node('Gemm',['flat','c','d'],['y'],transB=1)]
    graph=H.make_graph(ops,'bahrirota-cnn',
                       [H.make_tensor_value_info('x',T.FLOAT,[1,2,1,10])],
                       [H.make_tensor_value_info('y',T.FLOAT,[1,4])],init)
    net=H.make_model(graph,opset_imports=[H.make_opsetid('',13)],ir_version=8)
    onnx.checker.check_model(net)
    return net


if __name__=='__main__':
    p=json.loads((KOK/'model/iklim7/ufuk.json').read_text())['aglar']['cnn']
    from esit import esit
    net=esit(olustur(p),'dense')
    sess=ort.InferenceSession(net.SerializeToString(),providers=['CPUExecutionProvider'])
    v=csv_oku(KOK/'training/iklim7/dogrulama.csv')
    fark=[]
    for i in range(len(v)-9):
        _,x=hazirla(v[i:i+10])
        a=np.array(x,dtype=np.float32).T.reshape(1,2,1,10)
        b=sess.run(None,{'x':a})[0][0]
        fark.append(max(abs(b-hesap('cnn',p,x))))
    if max(fark)>1e-5:
        sys.exit('ONNX karşılaştırması başarısız')
    print('Pencere',len(fark),'En büyük normalize fark',max(fark))
    onnx.save(net,sys.argv[1])
