"""Numerical glyph statistics from fonts. Only build() reads font files."""
from roman_index import desc, unit, phantom, FAMILIES, OUT, fast, np, cv2
import string
HERE=OUT.parent/'v8cache'
C='0123456789.,-+:±~%()<>≤≥/='
class Numerals:
    def __init__(self):
        with np.load(HERE/'numerals.npz') as f:
            assert str(f['chars'])==C
            self.mu,self.M,self.P,self.Z,self.B=[f[n] for n in ('mu','M','P','Z','B')]
    def compare(self,X):
        out=[]
        for i in range(0,len(X),512):
            f=desc(np.array(X[i:i+512]))-self.mu
            u=unit(f@self.M)
            s=u@self.P.T
            w=(u@self.Z.T).reshape(len(f),-1,len(C)).max(1)
            out.append(.36*s+.45*w+.19*(f@self.B))
        return np.vstack(out) if out else np.empty((0,len(C)),'f')
def build():
    rng=np.random.default_rng(3417)
    fam=[u.split() for u in FAMILIES]+['simsun.ttc mingliub.ttc msgothic.ttc batang.ttc gulim.ttc'.split(),
            'bahnschrift trebuc verdanab calibril arialn arialnb Candara FRAMD segoeui seguisb'.split(),
            'cour courbd consola lucon OCRB OCRB10BT'.split()]
    examples=[];classes=[];faces=[]
    for k,G in enumerate(fam):
        for fn in G:
            path=fast.base.FONTS/(fn if '.' in fn else fn+'.ttf')
            if not path.exists():continue
            f=fast.face_at((str(path),0),64*54)
            cap=fast.render(f,'8').height
            faces.append(fn)
            for j,c in enumerate(C):
                if not f.get_char_index(ord(c)):continue
                im=fast.render(f,c)
                if im is None:continue
                reps=45 if c.isdigit() or c in '±+:%' else 24
                for r in range(reps):
                    q=phantom(np.asarray(im),cap,rng)
                    if rng.random()<.34:
                        u=int(rng.integers(9,17))
                        q=cv2.resize(cv2.resize(q,(max(4,round(u*.64)),u),interpolation=cv2.INTER_AREA),(18,18),interpolation=cv2.INTER_LINEAR)
                        if rng.random()<.5:q=np.clip((q.astype('f')-100)*2.8+100,0,255).astype('uint8')
                    if rng.random()<.1:
                        t=rng.integers(1,4)
                        q=cv2.resize(q[t:] if r%2 else q[:-t],(18,18))
                    examples.append(q);classes.append(k*len(C)+j)
        print(k,len(examples),flush=True)
    X=np.vstack([desc(np.array(examples[i:i+512])) for i in range(0,len(examples),512)])
    g=np.array(classes);l=g%len(C)
    def stats(labels,n):
        T=np.zeros((n,X.shape[1]),'f')
        np.add.at(T,labels,X)
        return T/np.maximum(1,np.bincount(labels,minlength=n))[:,None].astype('f')
    mu=X.mean(0);X-=mu
    u=stats(l,len(C));v=stats(g,len(C)*len(fam))
    e=X-u[l]
    w,V=np.linalg.eigh((e.T@e)/len(X))
    M=V*(np.maximum(0,w)+w.mean()*.25)**(-.4)
    B=np.linalg.solve(X.T@X+np.eye(X.shape[1])*1.25,u.T*np.bincount(l))
    HERE.mkdir(exist_ok=True)
    np.savez(HERE/'numerals.npz',mu=mu,M=M,P=unit(u@M),Z=unit(v@M),B=B.astype('f'),chars=C,count=len(X),fonts=faces)
    print(len(set(faces)),len(X))
if __name__=='__main__':build()

