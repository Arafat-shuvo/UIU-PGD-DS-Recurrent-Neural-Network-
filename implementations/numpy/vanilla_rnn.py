"""Educational Vanilla RNN with backpropagation through time."""
import numpy as np
class VanillaRNN:
    def __init__(self, input_size, hidden_size, seed=0):
        if input_size <= 0 or hidden_size <= 0: raise ValueError("sizes must be positive")
        rng=np.random.default_rng(seed)
        self.W_xh=rng.normal(0,1/np.sqrt(input_size),(input_size,hidden_size))
        self.W_hh=rng.normal(0,1/np.sqrt(hidden_size),(hidden_size,hidden_size))
        self.b=np.zeros(hidden_size)
    def forward(self,x,h0=None):
        x=np.asarray(x,dtype=float)
        if x.ndim!=3 or x.shape[-1]!=self.W_xh.shape[0]: raise ValueError("expected (batch,time,input_size)")
        b,t,_=x.shape; h=np.zeros((b,self.W_hh.shape[0])) if h0 is None else np.asarray(h0,dtype=float)
        if h.shape!=(b,self.W_hh.shape[0]): raise ValueError("invalid h0 shape")
        states=[]; cache=[]
        for k in range(t):
            hn=np.tanh(x[:,k]@self.W_xh+h@self.W_hh+self.b)
            cache.append((x[:,k],h,hn)); h=hn; states.append(h)
        y=np.stack(states,axis=1) if states else np.empty((b,0,self.W_hh.shape[0]))
        return y,cache
    def backward(self,d_states,cache):
        d_states=np.asarray(d_states,dtype=float)
        if not cache: raise ValueError("empty sequence cache")
        b,t,hid=d_states.shape
        if t!=len(cache) or hid!=self.W_hh.shape[0]: raise ValueError("gradient/cache shape mismatch")
        dWx=np.zeros_like(self.W_xh); dWh=np.zeros_like(self.W_hh); db=np.zeros_like(self.b)
        dh=np.zeros((b,hid))
        for k in reversed(range(t)):
            xt,hprev,ht=cache[k]; da=(d_states[:,k]+dh)*(1-ht**2)
            dWx+=xt.T@da; dWh+=hprev.T@da; db+=da.sum(axis=0); dh=da@self.W_hh.T
        return {"W_xh":dWx,"W_hh":dWh,"b":db,"h0":dh}
