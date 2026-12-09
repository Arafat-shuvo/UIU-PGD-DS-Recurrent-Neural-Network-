"""Educational LSTM forward pass using NumPy; gate order i,f,g,o."""
import numpy as np
class LSTM:
    def __init__(self,input_size,hidden_size,seed=0):
        if input_size<=0 or hidden_size<=0: raise ValueError("sizes must be positive")
        self.input_size,self.hidden_size=input_size,hidden_size
        rng=np.random.default_rng(seed)
        self.W=rng.normal(0,1/np.sqrt(input_size+hidden_size),(input_size+hidden_size,4*hidden_size))
        self.b=np.zeros(4*hidden_size)
    @staticmethod
    def sigmoid(x):
        out=np.empty_like(x,dtype=float); pos=x>=0
        out[pos]=1/(1+np.exp(-x[pos])); ex=np.exp(x[~pos]); out[~pos]=ex/(1+ex)
        return out
    def forward(self,x,h0=None,c0=None):
        x=np.asarray(x,dtype=float)
        if x.ndim!=3 or x.shape[-1]!=self.input_size: raise ValueError("expected (batch,time,input_size)")
        b,t,_=x.shape
        h=np.zeros((b,self.hidden_size)) if h0 is None else np.asarray(h0,dtype=float)
        c=np.zeros((b,self.hidden_size)) if c0 is None else np.asarray(c0,dtype=float)
        if h.shape!=(b,self.hidden_size) or c.shape!=(b,self.hidden_size): raise ValueError("invalid initial-state shape")
        outputs=[]; cache=[]
        for k in range(t):
            joined=np.concatenate([x[:,k],h],axis=1)
            ip,fp,gp,op=np.split(joined@self.W+self.b,4,axis=1)
            i,f=self.sigmoid(ip),self.sigmoid(fp); g,o=np.tanh(gp),self.sigmoid(op)
            cprev=c; c=f*c+i*g; h=o*np.tanh(c)
            outputs.append(h); cache.append({"i":i,"f":f,"g":g,"o":o,"c_prev":cprev,"c":c,"h":h})
        seq=np.stack(outputs,axis=1) if outputs else np.empty((b,0,self.hidden_size))
        return seq,(h,c),cache
