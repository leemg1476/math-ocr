"""Lightweight scan OCR. All templates come from installed fonts, not the test pages."""
from engines import *
import math
from functools import lru_cache
from collections import Counter
def runs(x):
    return [(int(u),int(v)) for u,v in np.flatnonzero(np.diff(np.r_[0,x,0])).reshape(-1,2)]
def prepare(gray):
    h,w=gray.shape
    _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    # Estimate baseline tilt by maximizing concentration in a row projection.
    ys,xs=np.where(mask>0)
    stride=max(1,len(xs)//65000)
    ys,xs=ys[::stride],xs[::stride]
    def proj(a):
        v=np.bincount(np.maximum(0,np.rint(ys-xs*np.tan(np.deg2rad(a))+w*.06).astype('i')),minlength=h)
        v=v[:-1]+v[1:]
        return int(v@v)
    angle=max(np.arange(-2.5,2.6,.25),key=proj)
    angle=max([angle+u for u in (0,-.16,-.08,.08,.16)],key=proj)
    if abs(angle)>.05:
        M=cv2.getRotationMatrix2D((w*.5,h*.5),angle,1)
        gray=cv2.warpAffine(gray,M,(w,h),borderValue=255)
        _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    lines=np.zeros_like(mask)
    for horizontal in [True,False]:
        size=lambda n,m:(n,m) if horizontal else (m,n)
        close=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones(size(1,4),np.uint8))
        rule=cv2.morphologyEx(close,cv2.MORPH_OPEN,np.ones(size(1,61),np.uint8))
        lines|=cv2.dilate(rule,np.ones(size(3,5),np.uint8))
    mask[lines>0]=0
    n,lab,st,cent=cv2.connectedComponentsWithStats(mask)
    accept=(st[:,4]>=3)&(st[:,2]<.72*w)&(st[:,3]<.55*h)
    accept[0]=0
    mask=accept[lab]
    ink=(255-gray)*(cv2.dilate(mask.astype('uint8'),np.ones((3,3),np.uint8)))
    # One or two tiny holes may fall inside a line of broken Hangul glyphs.
    ysum=mask.sum(1)
    cut=np.maximum(2,cv2.dilate(ysum.astype('f')[:,None],np.ones((27,1),np.uint8)).ravel()*.027)
    candidates=runs(ysum>=cut)
    ys=[]
    for l,r in candidates:
        if ys and l-ys[-1][1]<=4 and (r-l<=5 or ys[-1][1]-ys[-1][0]<=5):
            ys[-1]=(ys[-1][0],r)
        else:ys.append((l,r))
    ys=[(max(l-3,(ys[i-1][1]+l)//2 if i else 0),min(r+3,(ys[i+1][0]+r)//2 if i+1<len(ys) else h)) for i,(l,r) in enumerate(ys) if r-l>=6]
    bands=[]
    for y,b in ys:
        if b-y<8 or ysum[y:b].sum()<20:continue
        y=max(0,y);b=min(h,b)
        active=mask[y:b].any(0)
        xx=runs(active)
        if not xx:continue
        bands.append((y,b,xx))
    return ink,mask,bands
def debug(stem):
    ink,mask,bands=prepare(read(ROOT/f'scanpages/{stem}.png'))
    print(stem,len(bands))
    for i,(y,b,xx) in enumerate(bands):
        print(i,y,b-y-2,len(xx),' '.join('%s+%s'%(v-x,x-xx[j-1][1] if j else 0) for j,(x,v) in enumerate(xx[:13])))
if __name__=='__main__':
    import sys
    for p in sys.argv[1:]:debug(p)


def feature(xs):
    # Local slope histograms and low-frequency ink pattern, normalized per crop.
    x=np.asarray(xs,'f').reshape(-1,16,16)*(1/255)
    sm=lambda a,axis:(np.roll(a,1,axis)+np.roll(a,-1,axis)+2*a)*.25
    y=sm(sm(x,1),2)
    p=np.pad(y,((0,0),(1,1),(1,1)))
    dy=p[:,2:,1:-1]-p[:,:-2,1:-1]
    dx=p[:,1:-1,2:]-p[:,1:-1,:-2]
    def norm(a):
        a=a.reshape(len(a),-1)
        return a/(1e-6+np.linalg.norm(a,axis=1,keepdims=True))
    angles=[dx,dy,(dx+dy)*.7071,(dy-dx)*.7071]
    hist=np.concatenate([np.maximum(m*sign,0).reshape(-1,4,4,4,4).mean((2,4)) for m in angles for sign in (1,-1)],axis=1)
    return np.concatenate([norm(y-.65*y.mean((1,2),keepdims=True))*.75,norm(hist)*.66144],axis=1)
def bank(face):
    f=fast.build((face,False,CACHE))
    with np.load(f) as data:
        x=data['data'];wh=data['shapes']
    return x,wh
abc='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:;<>/()[]-+!?~=%*&#_“”' + chr(34)+chr(39)
class Catalog:
    def __init__(self,x,wh,chars):
        self.x=np.ascontiguousarray(feature(x))
        self.chars=np.array(list(chars))
        self.a=np.log(np.maximum(1,wh[:,0])/np.maximum(1,wh[:,1])).astype('f')
        self.valid=(wh[:,0]>0)
        self.h=wh[:,1].astype('f')/48
    def lookup(self,q,ar,rel,weight=.085):
        d=1-q@self.x.T
        d+=weight*(ar[:,None]-self.a[None,:])**2
        d+=.22*(rel[:,None]-self.h[None,:])**2
        d[:,~self.valid]=9
        i=d.argmin(1)
        return self.chars[i],d[np.arange(len(d)),i]
def digit_shape(c):
    return c.isdigit() or c in 'oOlIhTSsjkgq]}|BZ'
def contextual(path,mask,H,ko):
    # Table cell and token context from geometry only. Ambiguous shapes are not changed globally.
    import re
    tokens=[]
    for k,(box,c,cl,ck) in enumerate(path):
        a,y,b,t=box
        if k==0 or a-path[k-1][0][2]>.81*H:tokens.append([])
        tokens[-1].append(k)
    mapping={'l':'1','I':'1',']':'1','}':'1','j':'1','o':'0','O':'0','s':'5','S':'5','g':'9','q':'9','T':'7','h':'4','k':'4','Z':'2','B':'8'}
    row=''.join(p[1] for p in path)
    table=sum(c.isdigit() or c in '()%:.' for c in row)>.27*len(row)
    for token in tokens:
        ss=''.join(path[k][1] for k in token)
        number=any(c.isdigit() for c in ss) and all(digit_shape(c) or c in '()+<>=-:.,~%_ ' for c in ss)
        if table and len(ss)<3 and all(digit_shape(c) for c in ss):number=True
        if ko and len(tokens)>=3 and len(ss)==1 and ss in 'lI':number=True
        for j,k in enumerate(token):
            box,c,cl,ck=path[k]
            l,y,r,b=box
            if number or ((j>0 and ss[j-1].isdigit()) or (j+1<len(ss) and ss[j+1].isdigit())) and sum(z.isalpha() and z.isascii() and not digit_shape(z) for z in ss)<=1:
                if (b-y)/H>.55:c=mapping.get(c,c)
                if number and c=='_':c='-'
            elif c in 'COSUVWXZ' and j and ss[j-1].islower() and (b-y)/H<.88:
                c=c.lower()
            path[k]=(box,c,cl,ck)
    return path
def latin():
    x=[];dims=[];letters=[]
    for name in ['times','timesbd','timesi','arial','arialbd','calibri','calibrib','cour','courbd','consola','georgia','tahoma','batang.ttc','gulim.ttc','malgun','H2MJSM.TTF','H2GTRE.TTF']:
        path=fast.base.FONTS/(name if '.' in name else name+'.ttf')
        if not path.exists():continue
        ft=fast.face_at((str(path),0),48*64)
        for c in abc:
            if not ft.get_char_index(ord(c)):continue
            im=fast.render(ft,c)
            if im is None:continue
            x.append(np.frombuffer(fast.resize(im),np.uint8));dims.append(im.size);letters.append(c)
    return Catalog(np.stack(x),np.array(dims),letters)
def bounds(mask,y,b,l,r):
    v,u=np.nonzero(mask[y:b,l:r])
    if len(v)<3:return None
    return l+int(u.min()),y+int(v.min()),l+int(u.max())+1,y+int(v.max())+1
def scale_lines(mask,bands):
    groups=[]
    for y,b,xx in bands:
        raw=[g for l,r in xx if (g:=bounds(mask,y,b,l,r))]
        if not raw:continue
        heights=[t-s for x,s,r,t in raw]
        em=max(6,float(np.percentile(heights,80)))
        raw=[g for g in raw if max(g[2]-g[0],g[3]-g[1])>.105*em and g[2]-g[0]<max(em*10,80)]
        if not raw: continue
        groups.append((y,b,raw,em))
    return groups
def candidates(ink,mask,group):
    y,b,raw,H=group
    # Subdivide very wide silhouettes at the least dark vertical cut. The original is kept as an option.
    parts=[]
    for box in raw:
        l,s,r,t=box
        width=r-l
        col=mask[s:t,l:r].sum(0)
        edges=[l,r]
        if width>H*.89 and t-s>H*.45:
            for n in sorted(set([max(2,round(width/(H*.81))),max(2,round(width/(H*1.03)))])):
                for j in range(1,n):
                    pos=round(width*j/n)
                    d=max(2,int(H*.16))
                    left=max(3,pos-d);right=min(width-2,pos+d)
                    if left>=right:continue
                    k=left+int(np.argmin(col[left:right]+.32*np.abs(np.arange(left,right)-pos)))
                    if col[k]>H*.19 and width<1.27*H:continue
                    if min(abs(l+k-v) for v in edges)>H*.22:edges.append(l+k)
        edges=sorted(edges)
        for u,v in zip(edges,edges[1:]):
            parts.append((u,v,u!=l))
    props=[]
    for i,(l,_,_) in enumerate(parts):
        for j in range(i,min(i+6,len(parts))):
            u,r,_=parts[j]
            if j>i and (r-l>1.39*H or u-parts[j-1][1]>.23*H):break
            if (bb:=bounds(mask,y,b,l,r)) is None:continue
            x,s,z,t=bb
            pic=cv2.resize(ink[s:t,x:z],(16,16),interpolation=cv2.INTER_AREA)
            props.append((i,j+1,bb,pic,parts[i][2]))
    return parts,props
class Scan:
    def __init__(self,context=True):
        self.context=context
        CACHE.mkdir(exist_ok=True)
        self.latin=latin()
        self.ks=fast.base.KS
        self.catalogs=[]
        self.faces=[]
        for face in fast.base.faces(fast.base.FONTS):
            if not fast.base.support(face): continue
            x,sh=bank(face)
            n=len(self.ks)
            self.catalogs.append(Catalog(np.minimum(255,1.65*x[:n].astype('f')),sh[:n],self.ks))
            self.faces.append(face)
        # Back up common syllable search with one complete Unicode Hangul font.
        self.fallback=None
        common=set(self.ks)
        rare=[i for i in range(11172) if chr(44032+i) not in common]
        for face in sorted(self.faces,key=lambda f:Path(f[0]).name.lower()!='gulim.ttc'):
            if Path(face[0]).name.lower()=='gulim.ttc' and face[1]==0:continue
            with np.load(fast.build((face,True,CACHE))) as alt:
                dims=alt['shapes'][rare]
                if np.all(dims[:,0]):
                    self.fallback=Catalog(np.minimum(255,alt['data'][rare].astype('f')*1.65),dims,[chr(44032+i) for i in rare])
                    break
    def page(self,gray,debug=False):
        ink,mask,bands=prepare(gray)
        labels=[]
        groups=scale_lines(mask,bands)
        if not groups:return ''
        work=[];pics=[];aspects=[];heights=[];widths=[]
        for group in groups:
            H=group[-1]
            parts,props=candidates(ink,mask,group)
            if not props:continue
            work.append((group,parts,props,len(pics)))
            for i,j,(x,s,r,t),pic,cut in props:
                pics.append(pic);aspects.append(math.log((r-x)/(t-s)))
                heights.append((t-s)/H);widths.append((r-x)/H)
        if not pics:return ''
        q=feature(pics)
        a,h,w=[np.array(x,dtype='f') for x in (aspects,heights,widths)]
        letters,cost=self.latin.lookup(q,a,h*.745)
        idx=np.where((h>.48)&(w>.47)&(w<1.42)&(a>-.6)&(a<.69))[0]
        korean=np.full(len(pics),'?',dtype='<U1')
        kc=np.ones(len(pics),'f')*10
        if len(idx):
            probes=idx[np.linspace(0,len(idx)-1,min(len(idx),36),dtype=int)]
            ranks=[]
            for k,cat in enumerate(self.catalogs):
                _,ds=cat.lookup(q[probes],a[probes],h[probes]*.88)
                ranks.append((float(np.mean(np.sort(ds)[:max(1,int(.8*len(ds)))])),k))
            if debug:print('fonts',[(round(v,3),Path(self.faces[k][0]).name,k) for v,k in sorted(ranks)[:7]])
            for _,k in sorted(ranks)[:6]:
                cat=self.catalogs[k]
                cc,ds=cat.lookup(q[idx],a[idx],h[idx]*.88)
                better=ds<kc[idx]
                korean[idx[better]]=cc[better]
                kc[idx[better]]=ds[better]
            if self.fallback is not None:
                more=idx[(kc[idx]>.115)&(cost[idx]>.125)]
                if len(more):
                    cc,ds=self.fallback.lookup(q[more],a[more],h[more]*.88)
                    ds+=.034
                    use=ds<kc[more]
                    korean[more[use]]=cc[use]
                    kc[more[use]]=ds[use]
        for group,parts,props,offset in work:
            y,b,raw,H=group
            ids=[offset+k for k,(i,j,_,_,cut) in enumerate(props) if j==i+1 and not cut and h[offset+k]>.52]
            ratio=sum(kc[k]+.014<cost[k] for k in ids)/max(1,len(ids))
            ko=ratio>=.28
            n=len(parts)
            dp=[(math.inf,[])]*(n+1);dp[0]=(0,[])
            for k,(i,j,box,pic,cut) in enumerate(props,offset):
                x,s,r,t=box
                lh=(t-s)/H;lw=(r-x)/H
                cl=float(cost[k]);ck=float(kc[k])+(-.014 if ko else .146)
                if ck<cl:
                    c=korean[k];loss=ck+.10*max(0,.76-lw)
                else:
                    c=letters[k];loss=cl
                    if ko and c.isalpha():loss+=.036
                    if lh<.38:
                        if lw<.32:c=',' if lh>.23 and lh>lw*1.21 else '.'
                        elif lw>.36:c='-' if lh<.19 else c
                    if lh>.40 and lw<.37 and (t-s)>1:
                        fill=mask[s:t,x:r].mean(1)
                        if fill[len(fill)//3:2*len(fill)//3].mean()<.08:c=':'
                if lw>1.16:loss+=.28*(lw-1.16)
                if not ko and lw>.96 and c not in 'mMwW%':loss+=.25*(lw-.96)
                if cut:loss+=.017
                loss+=.013
                loss*=.40+.60*lw
                d,path=dp[i]
                if d+loss<dp[j][0]:
                    dp[j]=(d+loss,path+[(box,str(c),round(cl,3),round(ck,3))])
            path=dp[n][1]
            if not path:continue
            if self.context:path=contextual(path,mask,H,ko)
            text='';last=None
            gaps=[p[0][0]-q0[0][2] for p,q0 in zip(path[1:],path[:-1])]
            mid=float(np.median(gaps)) if len(gaps)>3 else H*.1
            threshold=max(H*(.44 if ko else .36),min(H*.64,mid+H*.24))
            for (x,s,r,t),c,cl,ck in path:
                if last is not None and x-last>threshold:
                    numeric=self.context and ((c.isdigit() and text[-1] in ':.') or (text[-1].isdigit() and c in ':.'))
                    if not numeric or x-last>H*.8:text+=' '
                text+=c
                last=r
            if debug:print(len(labels),round(H,1),round(ratio,2),round(threshold,1),text)
            labels.append(text)
        return '\n'.join(labels)

