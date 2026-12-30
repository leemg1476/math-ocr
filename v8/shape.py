import numpy as np
import fast
def arrangement(c):
    t=ord(c)-44032
    v=(t//28)%21
    return (0 if v in (0,2,4,6,20) else 1 if v<8 else 2 if v in (8,12,13,17,18) else 3)*2+bool(t%28)
kind=np.array([arrangement(c) for c in fast.base.KS])
def estimate(ft,s,amount=.016):
    work,mask,a,h,w,letters,cost,q=ft
    M=len(kind)
    z=s[:,:M]
    best=z.max(1)
    lat=s[:,M:].max(1)
    # Learn the sizes of vertical, horizontal, mixed and double-vowel syllables and presence of a final.
    use=(best>lat+.045)&(best>.285)&(w>.5)&(w<1.28)&(h>.48)&(h<1.18)
    if use.sum()<30 or amount==0:return s
    size=np.stack([w,h],1)
    dist=size[use]
    scores=z[use]
    likelihood=np.exp((scores-scores.max(axis=1)[:,None])/.019)
    likelihood/=likelihood.sum(axis=1)[:,None]
    K=np.eye(8,dtype=np.float32)[kind]
    P=likelihood@K
    base=dist.mean(0)
    sd=dist.std(0)+.01
    for iteration in range(4):
        n=P.sum(0)+1.
        mu=(P.T@dist+base)/n[:,None]
        err=dist[:,None,:]-mu
        var=((P[:,:,None]*err**2).sum(0)+sd**2)/n[:,None]+.038**2
        lnp=-.5*np.minimum(12.,(((size[:,None,:]-mu)**2/var)+np.log(var/sd**2)).sum(2))
        adapt=lnp-np.max(lnp,axis=1,keepdims=True)
        P=(likelihood@K)*np.exp(adapt[use])
        P/=P.sum(1,keepdims=True)
    ans=s.copy()
    ans[:,:M]+=amount*np.maximum(adapt[:,kind],-5)*np.clip((best-lat+.10)*6,0,1)[:,None]
    return ans

