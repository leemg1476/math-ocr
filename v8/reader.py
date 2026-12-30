from optics import *
from collections import Counter
import math,re
def restore(a,strength=1.):
    # Frequency-domain implementation of a regularized Gaussian inverse on 28px glyph patches.
    n=len(a)
    area=a.mean((1,2))/255.
    tile=np.pad(a,((0,0),(2,2),(2,2))).astype('f')
    # Horizontal/vertical frequency response of Gaussian PSF and finite detector aperture.
    if strength:
        f=np.fft.fftfreq(32).astype('f')
        u,v=np.meshgrid(f,f)
        g=np.exp(-2*np.pi**2*.71**2*(u*u+v*v))*np.sinc(u*1.20)*np.sinc(v*1.20)
        inv=1.085*g/(g*g+.085)
        spec=np.fft.rfft2(tile)
        sharp=np.fft.irfft2(spec*inv[:,:17])
        tile=np.clip(tile+strength*(sharp-tile),0,255)
    # Partial erosion proportional to local excess ink.
    er=cv2.erode(tile.reshape(-1,32),cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))).reshape(tile.shape)
    k=np.clip((area-.39)*2.85,0,.86)[:,None,None]*strength
    tile=tile+k*(er-tile)
    return tile[:,2:30,2:30].astype('f')
class Projection:
    def __init__(self,index='dense',alpha=.095,power=.56,offset=.40):
        from dense import descriptor
        self.descriptor=descriptor
        self.offset=offset
        with np.load(OUT/(index+'.npz')) as d:
            mu,eig,U=d['mu'],d['eig'],d['U']
        self.center=mu[:len(KS)].mean(0)*.82
        self.proj=U*(np.maximum(eig,0)+eig.mean()*alpha)**(-power)
        self.X=units((mu-self.center)@self.proj)
    def compare(self,tile):
        x=units((self.descriptor(tile)-self.center)@self.proj)
        sim=x@self.X.T
        if self.offset:
            k=sim[:,:len(KS)].argmax(1)
            val=sim[np.arange(len(x)),k]
            keep=(val>.37)&(val>sim[:,len(KS):].max(1)+.105)
            if keep.sum()>=10:
                delta=(x[keep]-self.X[k[keep]]).mean(0)
                sim=units(x-self.offset*delta)@self.X.T
        self.embedding=x
        return sim

class Stats:
    def __init__(self):
        with (OUT/'counts.tsv').open(encoding='utf-8') as f:
            self.ct={l:float(r) for l,r in (s.rstrip('\n').split('\t') for s in f)}
        self.tot=sum(v for k,v in self.ct.items() if len(k)==1)
        self.prior=np.log(np.array([self.ct.get(c,0)+1. for c in KS],dtype='f'))
    @lru_cache(maxsize=150000)
    def transition(self,ab,c):
        b=ab[-1];g=self.ct.get
        p=(g(c,0)+.3)/self.tot
        p2=(g(b+c,0)+100*p)/(g(b,0)+100)
        p=.055*p+.945*p2
        if len(ab)==2:
            p=.25*p+.75*(g(ab+c,0)+30*p)/(g(ab,0)+30)
        return math.log(max(1.e-12,p))
def candidates(ink,mask,group):
    y,b,raw,H=group
    # Subdivide very wide silhouettes at the least dark vertical cut. The original is kept as an option.
    parts=[]
    for box in raw:
        l,s,r,t=box
        width=r-l
        col=mask[s:t,l:r].sum(0)
        strokes=mask[s:t,l:r]
        seam=np.r_[col[0],(strokes[:,1:]&strokes[:,:-1]).sum(0)]+.15*(col+np.r_[col[0],col[:-1]])
        edges=[l,r]
        if width>H*.85 and t-s>H*.45:
            for n in sorted(set([max(2,round(width/(H*.81))),max(2,round(width/(H*1.03)))])):
                for j in range(1,n):
                    pos=round(width*j/n)
                    d=max(2,int(H*.23))
                    left=max(3,pos-d);right=min(width-2,pos+d)
                    if left>=right:continue
                    k=left+int(np.argmin(seam[left:right]+.15*np.abs(np.arange(left,right)-pos)))
                    if seam[k]>H*.18 and width<1.27*H:continue
                    if min(abs(l+k-v) for v in edges)>H*.22:edges.append(l+k)
        edges=sorted(edges)
        for u,v in zip(edges,edges[1:]):
            parts.append((u,v,u!=l))
    props=[]
    for i,(l,_,_) in enumerate(parts):
        for j in range(i,min(i+6,len(parts))):
            u,r,_=parts[j]
            if j>i and (r-l>1.39*H or u-parts[j-1][1]>.23*H):break
            if (bb:=v4.bounds(mask,y,b,l,r)) is None:continue
            x,s,z,t=bb
            pic=cv2.resize(ink[s:t,x:z],(16,16),interpolation=cv2.INTER_AREA)
            props.append((i,j+1,bb,pic,parts[i][2]))
    return parts,props
def peel(mask,groups):
    # A detached period can share the same columns as the upper-right branch of the last glyph.
    for y,b,raw,H in groups:
        if not raw:continue
        l,s,r,t=raw[-1]
        if r-l<.90*H or r-l>1.50*H:continue
        _,cc,st,_=cv2.connectedComponentsWithStats(mask[s:t,l:r].astype('uint8'))
        for index,(x,v,c,d,area) in enumerate(st[1:],1):
            x,v,c,d=map(int,(x,v,c,d))
            if x+c!=r-l or not (.12*H<c<.345*H and .13*H<d<.43*H):continue
            if v<.42*H or v+d<t-s-.17*H or x<.63*H or area<.45*c*d:continue
            other=np.where((cc>0)&(cc!=index))
            if not len(other[1]) or other[1].max()>x+1:continue
            if (t-s)-d<=.33*H and x<.75*H:continue
            raw[-1:]=[(l,s,l+x,t),(l+x,s+v,r,s+v+d)]
            break
    return groups
def patches(gray):
    ink,mask,bands=v4.prepare(gray)
    groups=peel(mask,v4.scale_lines(mask,bands))
    work=[];pics=[];aspects=[];heights=[];widths=[];hi=[]
    for group in groups:
        H=group[-1]
        parts,props=candidates(ink,mask,group)
        if not props:continue
        work.append((group,parts,props,len(pics)))
        for i,j,(x,s,r,t),pic,cut in props:
            pics.append(pic);aspects.append(math.log((r-x)/(t-s)))
            heights.append((t-s)/H);widths.append((r-x)/H)
            hi.append(cv2.resize(ink[s:t,x:r],(28,28),interpolation=cv2.INTER_LINEAR))
    if not pics:return
    a,h,w=[np.array(x,dtype='f') for x in (aspects,heights,widths)]
    return work,mask,np.array(pics),np.array(hi),a,h,w
def features(raw,latin,restore_strength=.40):
    work,mask,pics,hi,a,h,w=raw
    letters,cost=latin.lookup(v4.feature(pics),a,h*.745)
    q=restore(hi,restore_strength)
    return work,mask,a,h,w,letters,cost,q
def korean(c):
    return '가'<=c<='힣'
def word(chars,options,stats,beta=.012):
    # Beam search by summed visual correlation and optional log-frequency of adjacent syllables.
    states=[(0.,' ')]
    for opts in options:
        take={}
        for v,prefix in states:
            ab=prefix[-2:]
            for c,s in opts:
                score=v+s+beta*stats.transition(ab,c)
                key=prefix[-1]+c
                if key not in take or score>take[key][0]:
                    take[key]=(score,prefix+c)
        states=sorted(take.values(),reverse=True)[:14]
    return max((s+.74*beta*stats.transition(t[-2:],' '),t[1:]) for s,t in states)[1]
def decode(ft,sim,stats=None,beta=.014,debug=0,trace=None):
    work,mask,a,h,w,letters,cost,q=ft
    letters=letters.copy()
    cs=sim[:,:len(KS)]
    ls=sim[:,len(KS):]
    best=cs.max(1)
    lat=ls.max(1)
    ranks=np.argpartition(-cs,11,axis=1)[:,:12]
    if stats:
        # Always include a few frequent alternatives near the visual peak.
        order=np.argpartition(-(cs+stats.prior*.011),5,axis=1)[:,:6]
        ranks=np.hstack([order,ranks])
    labels=[]
    for group,parts,props,offset in work:
        y,b,raw,H=group
        ids=[offset+k for k,(i,j,_,_,cut) in enumerate(props) if j==i+1 and not cut and h[offset+k]>.56]
        ratio=sum(best[k]>lat[k]+.025 and w[k]>.60 and best[k]>.29 for k in ids)/max(1,len(ids))
        majority=sum(best[k]>lat[k]+.025 and w[k]>.55 and best[k]>.25 for k in ids)/max(1,len(ids))
        body=majority>=.64
        ko=ratio>=.14 or body
        if not ko:
            strong=[offset+j for j,(_,_,bb,_,_) in enumerate(props) if h[offset+j]>.7 and .63<w[offset+j]<1.24 and best[offset+j]>lat[offset+j]+.13 and best[offset+j]>.47]
            ko=len(strong)>=2
        n=len(parts)
        dp=[(math.inf,[])]*(n+1);dp[0]=(0,[])
        for k,(i,j,box,pic,cut) in enumerate(props,offset):
            x,s,r,t=box;lh=(t-s)/H;lw=(r-x)/H
            cl=float(cost[k])
            ck=.25-.31*(float(best[k])-.30)+.10*abs(lh-.94)+.12*abs(lw-.925)
            ck+=(-.075 if ko else .18)+.15*max(0,lat[k]-best[k])
            if (ko and best[k]>lat[k]+.13 and best[k]>.48 and .61<lw<1.25 and lh>.63):
                ck=min(ck,.115+.32*(.59-best[k]))
            if (lat[k]>best[k]-.045 and cl<.215 and lw<.81):ck+=.14
            if (lw<.48 or lh<.49):ck=3.
            if ko and .72<lw<1.20 and lh>.72 and best[k]>.37 and best[k]>lat[k]+.045:
                ck=min(ck,.104)
            if ko and (lw<.72 or lh<.92) and best[k]<.36 and lat[k]>best[k]:ck=3.
            if ko and (lw>1.18 or lw<.77):ck+=.44*max(lw-1.18,.77-lw)
            if not ko:ck=4.
            if ko and (lw<.75 and lh<.95 or lw<.65) and cl<.21:ck+=.21
            if ko and lw<.7 and .66<lh<1.1 and lat[k]>best[k]+.08 and ABC[ls[k].argmax()].isdigit():
                cl=min(.08,cl);letters[k]=ABC[ls[k].argmax()]
            if body and .51<lw<1.19 and .45<lh<1.2 and (lat[k]<.51 or best[k]>lat[k]-.09):
                ck=min(ck,.104+.10*abs(lw-.81)+.10*abs(lh-.86)-.35*(best[k]-.32))
                if lw>.59 and (lh>.53 or lw>.68):cl=max(cl,.169)
            if body and 1.18<lw<1.39 and .44<lh<.77 and best[k]>.23 and j-i>=2:
                ck=min(ck,.15)
            if ko and len(raw)<=4 and lw>.78 and lh>.6 and best[k]>lat[k]-.01:
                ck=min(ck,.12)
            if j==n and lw<.35 and lh<.44 and t-y>.68*H:
                cl=.008
            if ck<cl:
                bestk=cs[k].argmax()
                c=KS[bestk];loss=ck
            else:
                c=letters[k];loss=cl
                if ko and c.isalpha():loss+=.036
                if ko and .62<lw<.8 and lh<.94 and c=='S':c='5'
                if ko and lh>.56 and lw<.83 and cl>.065:
                    lc=ABC[ls[k].argmax()]
                    if lc.isdigit() and lat[k]>max(best[k]+.14,.64):c=lc
                if ko and lh>.55 and cl<.15 and c in 'Il]j':c='1'
                if lh<.38:
                    if lw<.32:c=',' if lh>.23 and lh>lw*1.21 else '.'
                    elif lw>.36:c='-' if lh<.19 else c
                if j==n and lw<.35 and lh<.44 and t-y>.68*H:c=',' if lh>lw*1.26 else '.'
                if lh>.40 and lw<.37 and (t-s)>1:
                    fill=mask[s:t,x:r].mean(1)
                    if fill[len(fill)//3:2*len(fill)//3].mean()<.08:c=':'
            if lw>1.16 and not (body and lh<.75):loss+=.28*(lw-1.16)
            if not ko and lw>.96 and c not in 'mMwW%':loss+=.25*(lw-.96)
            if body and cut and j!=n and lh<.42 and (t-y)/H<.90:loss+=.19
            if cut:loss+=.017
            loss+=.013
            loss*=.40+.60*lw
            d,path=dp[i]
            if d+loss<dp[j][0]:dp[j]=(d+loss,path+[(box,str(c),k,round(ck,3))])
        path=dp[n][1]
        if not path:continue
        path=v4.contextual(path,mask,H,ko)
        text='';last=None
        gaps=[p[0][0]-q0[0][2] for p,q0 in zip(path[1:],path[:-1])]
        mid=float(np.median(gaps)) if len(gaps)>3 else H*.1
        threshold=max(H*(.44 if ko else .36),min(H*.64,mid+H*.24))
        if body and len(gaps)>3:
            lo=float(np.percentile(gaps,32))
            if lo<.14*H:threshold=max(.305*H,lo+.24*H)
        if ko and len(path)<=4:threshold=.43*H
        pieces=[]
        for (x,s,r,t),c,k,ck in path:
            if last is not None and x-last>threshold:
                numeric=((c.isdigit() and text[-1] in ':.') or (text[-1].isdigit() and c in ':.'))
                if ko and c.isdigit() and text[-1].isdigit() and x-last<.80*H:numeric=True
                if not numeric or x-last>H*.8:text+=' ';pieces.append(None)
            text+=c
            last=r
            pieces.append(k)
        if stats is not None:
            def substitute(m):
                opts=[]
                for k in pieces[m.start():m.end()]:
                    ids=dict.fromkeys(ranks[k])
                    opts.append([(KS[j],float(cs[k,j])) for j in ids if cs[k,j]>=best[k]-.26])
                return word(m.group(),opts,stats,beta*(.35 if m.start() and text[m.start()-1].isdigit() else .68 if len(opts)==1 else 1))
            text=re.sub('[가-힣]+',substitute,text)
        if trace is not None:
            trace.extend([(k,c) for k,c in zip(pieces,text) if k is not None and korean(c)])
        if debug:print(len(labels),round(H,1),round(ratio,2),round(threshold,1),text)
        labels.append(text)
    return '\n'.join(labels)

from shape import estimate
N=len(KS)
def encourage(s,trace,X,h,w,boost):
    if len(trace)<10:return s
    indices=np.array([i for i,c in trace])
    cids=np.array([KS.index(c) for i,c in trace])
    z=X[indices]
    values=z@z.T
    # Contrast to a marker using the second nearest distinct match across printed glyphs.
    values-=np.eye(len(values))*2
    values-=.65*((w[indices,None]-w[indices])**2+(h[indices,None]-h[indices])**2)
    vmax=values.max(1)
    sim=values.copy()
    score=s.copy()
    for k,i in enumerate(indices):
        ix=np.argmax(sim[k])
        if vmax[k]<.56:continue
        area=np.flatnonzero(sim[k]>max(.55,vmax[k]-.075))
        val=s[indices[area],:N].mean(0)
        weight=np.clip((vmax[k]-.50)*2.0,0,.8)
        score[i,:N]=(1-weight*.58)*s[i,:N]+weight*.58*val
        pred=Counter(cids[area])
        for cid,ct in pred.items():
            score[i,cid]+=boost*weight*ct/len(area)
    return score


from residual import match as fit_jamo
def read_tokens(ft,sim,model,stats=None):
    m=estimate(ft,sim,.017)
    trace=[]
    a=decode(ft,m,stats,trace=trace)
    if len(trace)>8:
        m2=encourage(m,trace,model.embedding,ft[3],ft[4],.08 if stats else 0.)
        trace=[]
        a=decode(ft,m2,stats,trace=trace)
        if len(trace)>=25:
            delta=fit_jamo(m,trace,model.embedding,model.X)
            trace=[]
            a=decode(ft,m2+.23*delta,stats,trace=trace)
    return a,trace
class Reader:
    """Compare font-derived measurements. Optional syllable counts are used only for disambiguation."""
    def __init__(self,prior=False,restoration=.15):
        self.match=Projection()
        self.stats=Stats() if prior else None
        self.latin=v4.latin()
        self.restoration=restoration
        self.rare=None
        # Complement the 2350 syllables indexed across fonts with a direct full Unicode comparison.
        CACHE.mkdir(exist_ok=True)
        for filename,index in [('gulim.ttc',1),('malgun.ttf',0),('batang.ttc',0)]:
            f=fast.base.FONTS/filename
            if not f.exists():continue
            with np.load(fast.build(((str(f),index),True,CACHE))) as obj:
                if obj['shapes'][:11172,0].min()>0:
                    self.rare=v4.Catalog(obj['data'][:11172],obj['shapes'][:11172],fast.base.FULL[:11172])
                    break
    def page(self,a):
        raw=patches(a)
        if raw is None:return ''
        ft=features(raw,self.latin,self.restoration)
        s=self.match.compare(ft[-1])
        text,trace=read_tokens(ft,s,self.match,self.stats)
        if not trace or self.rare is None:return text
        loc=[j for j,c in enumerate(text) if korean(c)]
        ids=[j for j,(k,c) in enumerate(trace) if s[k,:N].max()<.43]
        if not ids:return text
        select=[trace[j][0] for j in ids]
        cc,ds=self.rare.lookup(v4.feature(raw[2][select]),ft[2][select],.88*ft[3][select])
        output=list(text)
        for j,c,d in zip(ids,cc,ds):
            if c not in KS and d<.058:output[loc[j]]=c
        return ''.join(output)

