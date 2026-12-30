import numpy as np
from fast import base
KS=base.KS
from shape import kind
def code():
    s=np.array([ord(c)-44032 for c in KS])
    v=s//28%21
    f=(s%28!=0).astype(int)
    return np.hstack([np.eye(n,dtype='f')[k]*w for k,n,w in [(s//588,19,1),(v,21,1),(s%28,28,1),(kind,8,.64),(s//588*8+kind,152,.85),(v*2+f,42,.85)]])
def match(s,trace,X,Y,tau=3.):
    ids=[i for i,c in trace]
    lab=np.array([KS.index(c) for i,c in trace])
    A=code()
    Y=Y[:len(KS)]
    train=A[lab]
    z=X[ids]
    diff=z-Y[lab]
    C=np.linalg.inv(train.T@train+np.eye(A.shape[1],dtype='f')*tau)
    B=train@C
    d=diff.T@B
    # Leave the current observation out of the prototype adjustment.
    similarity=B@A.T
    row=(z@d)@A.T
    selfpart=(z*diff).sum(1,keepdims=True)*similarity
    k0=(d.T@Y.T*A.T).sum(0)
    overlap=similarity*(diff@Y.T)
    add=(row-selfpart)-(k0-overlap)*s[np.ix_(ids,range(len(KS)))]
    ret=np.zeros_like(s)
    ret[ids,:len(KS)]=add
    return ret
