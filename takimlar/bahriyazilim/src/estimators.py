import numpy as np
from .motion import H

def scale(x,params):
    return np.ascontiguousarray(np.clip((x-params['mu'])/params['sd'],-7,7),dtype='f')
def linear(x):
    return (-x[:,:2,-6,None]*np.array(H,dtype='f')/5).transpose(0,2,1)
def kalman(x,q):
    # constant velocity filter reset at each window; angle measurement variance = 1
    P=np.diag([1.,100.]); A=np.array([[1.,.1],[0.,1.]])
    state=np.zeros((2,len(x),2));state[0]=x[:,:2,0]
    for k in range(1,x.shape[2]):
        P=A@P@A.T+q*np.array([[.000025,.0005],[.0005,.01]])
        K=P[:,0]/(1+P[0,0]);P-=np.outer(K,P[0])
        state[0]+=.1*state[1]
        state+=K[:,None,None]*(x[:,:2,k]-state[0])
    return state[0,:,None]+state[1,:,None]*(np.array(H)[None,:,None]/10)
def baselines(x,params):
    a=scale(x,params).reshape(len(x),-1)
    return dict(persist=np.zeros((len(x),3,2)),slope=linear(x),
                kalman=kalman(x,float(params['q'])),
                ridge=(a@params['ridge']+params['bias']).reshape(-1,3,2))
