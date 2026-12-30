"""Local font adaptation. All prototypes reset on every page."""
from atlas import *
class Adaptive(Reader):
    def __init__(self,prior=True,adapt=True,export=False):
        super().__init__(prior=prior)
        self.adapt=adapt
        self.export=export
    def page(self,a):
        self.info={}
        self.samples=[]
        raw=patches(a)
        if raw is None:return ''
        ft=features(raw,self.latin,self.restoration)
        s=self.match.compare(ft[-1])
        m=estimate(ft,s,.017)
        tr=[]
        text=decode(ft,m,self.stats,trace=tr)
        if len(tr)>8:
            m2=encourage(m,tr,self.match.embedding,ft[3],ft[4],.08 if self.stats else 0.)
            tr=[]
            text=decode(ft,m2,self.stats,trace=tr)
            if len(tr)>=25:
                delta=fit_jamo(m,tr,self.match.embedding,self.match.X)
                m2+=.23*delta
                tr=[]
                text=decode(ft,m2,self.stats,trace=tr)
                if self.adapt:
                    e=Atlas(ft,tr)
                    if e.ok:
                        self.info=e.info
                        u=mechanical(e,m2) if e.rigid else press(e,m2)
                        new=[]
                        text=decode(ft,u,self.stats,trace=new)
                        if [k for k,c in tr]==[k for k,c in new]:tr=new
                        labels=[c for k,c in tr]
                        if self.export:self.samples=restore_ink(e,labels,u,True)
                        z=restore_ink(e,labels,u)
                        self.info.update(prototypes=len(set(labels)),repeats=sum(v>1 for v in Counter(labels).values()))
                        v=u.copy()
                        v[e.ids,:N]+=.67*z
                        tr=[]
                        text=decode(ft,v,self.stats,trace=tr)
        if not tr or self.rare is None:return text
        loc=[j for j,c in enumerate(text) if korean(c)]
        ids=[j for j,(k,c) in enumerate(tr) if s[k,:N].max()<.43]
        if not ids:return text
        select=[tr[j][0] for j in ids]
        cc,ds=self.rare.lookup(v4.feature(raw[2][select]),ft[2][select],.88*ft[3][select])
        output=list(text)
        for j,c,d in zip(ids,cc,ds):
            if c not in KS and d<.058:output[loc[j]]=c
        return ''.join(output)

