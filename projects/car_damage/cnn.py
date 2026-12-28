"""Small CNN with explicit convolution, backpropagation, Adam and model checkpoints."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def conv_forward(x,w,b):
    k=w.shape[0]
    windows=sliding_window_view(x,(k,k),axis=(1,2)).transpose(0,1,2,4,5,3)
    shape=windows.shape[:3]
    cols=np.ascontiguousarray(windows).reshape(-1,k*k*x.shape[-1])
    out=(cols@w.reshape(-1,w.shape[-1])+b).reshape(*shape,w.shape[-1])
    return out,(cols,x.shape)

def conv_backward(d,w,cache,need_input=True):
    cols,shape=cache
    k=w.shape[0]; flat=d.reshape(-1,w.shape[-1])
    dw=(cols.T@flat).reshape(w.shape); db=flat.sum(axis=0)
    if not need_input: return None,dw,db
    patches=(flat@w.reshape(-1,w.shape[-1]).T).reshape(*d.shape[:3],k,k,shape[-1])
    dx=np.zeros(shape,dtype=d.dtype)
    h,v=d.shape[1:3]
    for i in range(k):
        for j in range(k): dx[:,i:i+h,j:j+v,:]+=patches[:,:,:,i,j,:]
    return dx,dw,db

def pool(x):
    n,h,w,c=x.shape; h2,w2=h//2,w//2
    return x[:,:h2*2,:w2*2].reshape(n,h2,2,w2,2,c).mean(axis=(2,4))

def unpool(d,shape):
    dx=np.zeros(shape,dtype=d.dtype)
    dx[:,:d.shape[1]*2,:d.shape[2]*2]=np.repeat(np.repeat(d/4,2,axis=1),2,axis=2)
    return dx

def softmax(z):
    z=z-z.max(axis=1,keepdims=True); e=np.exp(z)
    return e/e.sum(axis=1,keepdims=True)

class CNN:
    def __init__(self,seed=42):
        r=np.random.default_rng(seed)
        def weight(shape,fan): return (r.normal(size=shape)*np.sqrt(2/fan)).astype(np.float32)
        self.params={
            "w1":weight((3,3,3,8),27),"b1":np.zeros(8,np.float32),
            "w2":weight((3,3,8,12),72),"b2":np.zeros(12,np.float32),
            "w3":weight((6*6*12,48),6*6*12),"b3":np.zeros(48,np.float32),
            "w4":weight((48,4),48),"b4":np.zeros(4,np.float32),
        }
        self.m={k:np.zeros_like(v) for k,v in self.params.items()}
        self.v={k:np.zeros_like(v) for k,v in self.params.items()}
        self.step=0

    def forward(self,x):
        p=self.params
        z1,c1=conv_forward(x,p["w1"],p["b1"]); a1=np.maximum(z1,0); q1=pool(a1)
        z2,c2=conv_forward(q1,p["w2"],p["b2"]); a2=np.maximum(z2,0); q2=pool(a2)
        flat=q2.reshape(len(x),-1); z3=flat@p["w3"]+p["b3"]; a3=np.maximum(z3,0)
        prob=softmax(a3@p["w4"]+p["b4"])
        return prob,(z1,c1,z2,c2,q2,flat,z3,a3)

    def loss_grads(self,x,y,l2=1e-4):
        p=self.params; prob,cache=self.forward(x)
        z1,c1,z2,c2,q2,flat,z3,a3=cache
        loss=-np.log(np.clip(prob[np.arange(len(y)),y],1e-8,1)).mean()
        loss+=.5*l2*sum(np.sum(v*v) for k,v in p.items() if k.startswith("w"))
        dz=prob.copy(); dz[np.arange(len(y)),y]-=1; dz/=len(y)
        g={"w4":a3.T@dz,"b4":dz.sum(axis=0)}
        dz3=(dz@p["w4"].T)*(z3>0)
        g["w3"]=flat.T@dz3; g["b3"]=dz3.sum(axis=0)
        dq2=(dz3@p["w3"].T).reshape(q2.shape)
        dz2=unpool(dq2,z2.shape)*(z2>0)
        dq1,g["w2"],g["b2"]=conv_backward(dz2,p["w2"],c2)
        dz1=unpool(dq1,z1.shape)*(z1>0)
        _,g["w1"],g["b1"]=conv_backward(dz1,p["w1"],c1,False)
        for k in g:
            if k.startswith("w"): g[k]+=l2*p[k]
        return float(loss),g

    def update(self,g,lr=.002):
        self.step+=1
        for k in self.params:
            self.m[k]=.9*self.m[k]+.1*g[k]
            self.v[k]=.999*self.v[k]+.001*g[k]**2
            self.params[k]-=lr*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)

    def predict_proba(self,x,batch=64):
        return np.concatenate([self.forward(x[i:i+batch])[0] for i in range(0,len(x),batch)])

    def save(self,path): np.savez_compressed(path,**self.params)

    @classmethod
    def load(cls,path):
        model=cls()
        with np.load(path,allow_pickle=False) as data:
            for key,val in model.params.items():
                if data[key].shape!=val.shape: raise ValueError("Unexpected checkpoint shape")
                model.params[key]=data[key].astype(np.float32)
        return model
