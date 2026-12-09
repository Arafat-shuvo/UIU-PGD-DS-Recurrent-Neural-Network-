"""Educational GRU forward pass using reset-before candidate formulation."""
import numpy as np
class GRU:
    """Convention: z weights candidate; h=(1-z)*h_prev + z*candidate."""
    def __init__(self,input_size,hidden_size,seed=0):
        if input_size<=0 or hidden_size<=0: raise ValueError("sizes must be positive")
        self.input_size,self.hidden_size=input_size,hidden_size
        rng=np.random.default_rng(seed); sx,sh=1/np.sqrt(input_size),1/np.sqrt(hidden_size)
        self.W_r=rng.normal(0,sx,(input_size,hidden_size)); self.U_r=rng.normal(0,sh,(hidden_size,hidden_size)); self.b_r=np.zeros(hidden_size)
        self.W_z=rng.normal(0,sx,(input_size,hidden_size)); self.U_z=rng.normal(0,sh,(hidden_size,hidden_size)); self.b_z=np.zeros(hidden_size)
        self.W_h=rng.normal(0,sx,(input_size,hidden_size)); self.U_h=rng.normal(0,sh,(hidden_size,hidden_size)); self.b_h=np.zeros(hidden_size)
    @staticmethod
    def sigmoid(x):
        out=np.empty_like(x,dtype=float); pos=x>=0
        out[pos]=1/(1+np.exp(-x[pos])); ex=np.exp(x[~pos]); out[~pos]=ex/(1+ex)
        return out
    def forward(self,x,h0=None):
        x=np.asarray(x,dtype=float)
        if x.ndim!=3 or x.shape[-1]!=self.input_size: raise ValueError("expected (batch,time,input_size)")
        b,t,_=x.shape; h=np.zeros((b,self.hidden_size)) if h0 is None else np.asarray(h0,dtype=float)
        if h.shape!=(b,self.hidden_size): raise ValueError("invalid h0 shape")
        outputs=[]; cache=[]
        for k in range(t):
            xt=x[:,k]; r=self.sigmoid(xt@self.W_r+h@self.U_r+self.b_r)
            z=self.sigmoid(xt@self.W_z+h@self.U_z+self.b_z)
            candidate=np.tanh(xt@self.W_h+(r*h)@self.U_h+self.b_h)
            hprev=h; h=(1-z)*hprev+z*candidate
            outputs.append(h); cache.append({"reset":r,"update":z,"candidate":candidate,"previous_hidden":hprev,"hidden":h})
        seq=np.stack(outputs,axis=1) if outputs else np.empty((b,0,self.hidden_size))
        return seq,h,cache
