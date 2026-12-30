"""A page-local print atlas. No recognition engine, stored page prototype or transcription."""
from layout import *
U=np.array([ord(c)-44032 for c in KS])
C,V,T=U//588,U//28%21,U%28
INI='ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
HOR=np.isin(V,[8,12,13,17,18])
VER=(V<=7)|(V==20)
def med(v,fallback):
    return np.median(v) if len(v) else fallback
class Atlas:
    def __init__(self,ft,tr):
        self.ok=False
        boxes=[i[2] for g,p,w,o in ft[0] for i in w]
        self.ids=ids=np.array([k for k,c in tr],int)
        self.lab=lab=np.array([KS.index(c) for k,c in tr],int)
        if len(tr)<24:return
        boxes=np.array(boxes,dtype=int)[ids]
        self.box=boxes
        self.w,self.h=wh=(boxes[:,2:]-boxes[:,:2]).astype('f').T
        bare=VER[lab]&(T[lab]==0)
        fin=VER[lab]&(T[lab]>0)
        if min(bare.sum(),fin.sum())<4:return
        eh=med(self.h[bare],np.median(self.h));fh=med(self.h[fin],eh)
        ew=med(self.w[HOR[lab]],np.median(self.w))
        self.em=em=(eh+ew)*.5
        if em<10:return
        self.rigid=bool(fh/eh>=1.105 and np.std(self.h[bare])<.115*eh)
        self.ok=True
        tiles=[]
        for l,y,r,t in boxes:
            tiles.append(ft[1][y:t,l:r].astype('uint8'))
        self.tiles=tiles
        area=sum(int(pic.sum()) for pic in tiles)
        perimeter=sum(sum(cv2.arcLength(p,True) for p in cv2.findContours(pic,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]) for pic in tiles)
        self.pen=2*area/max(1.,perimeter)
        self.info=dict(observations=len(ids),em=round(float(em),3),vertical_open=float(eh),vertical_closed=float(fh),horizontal_width=float(ew),stroke_px=round(self.pen,3),mechanical=self.rigid)
        ink=ft[-1][ids]
        self.info.update(coverage=round(float(ink.mean()/255),4))
        self.ink=ink/255.
        self.frame=np.zeros((len(tiles),40,48),'f')
        for i,pic in enumerate(tiles):
            z=cv2.resize(pic.astype('f'),None,fx=27/em,fy=27/em,interpolation=cv2.INTER_LINEAR)
            h,w=z.shape
            self.frame[i,:min(h,40),:min(w,48)]=z[:40,:48]
    def initials(self):
        # Anchor each initial near the upper-left of the letter. Horizontal vowels allow a wider top.
        k=self.lab
        horizontal=HOR[k]
        x0=np.where(horizontal,4,0)
        y0=np.where(horizontal,0,4)
        grids=np.arange(len(k))
        patch=self.frame[grids[:,None,None],y0[:,None,None]+np.arange(15)[None,:,None],x0[:,None,None]+np.arange(15)[None,None,:]]
        return patch
def correlation(x,y=None,shift=2):
    n,h,w=x.shape
    blur=lambda a:np.stack([cv2.GaussianBlur(p,(3,3),.66) for p in a])
    center=lambda a:units(a-.9*a.mean((1,2),keepdims=True))
    b=blur(x)
    a=center(b)
    y=blur(y) if y is not None else b
    q=np.pad(y,((0,0),(shift,shift),(shift,shift)))
    score=-np.ones((len(a),len(y)),'f')
    for i in range(-shift,shift+1):
        for j in range(-shift,shift+1):
            pad=shift
            z=q[:,pad+i:pad+i+h,pad+j:pad+j+w]
            score=np.maximum(score,a@center(z).T-.010*(i*i+j*j))
    return score

def recognize_parts(e):
    patch=e.initials()
    sim=correlation(patch)
    k=e.lab
    l=C[k]
    # Include raw horizontal/vertical stroke projections to prevent translations mimicking a bar.
    f=np.concatenate([units(patch.sum(2)-6.),units(patch.sum(1)-6.)],1)
    sim+=.11*(f@f.T*.5-.85)
    # Similarity evidence from other vowels, and the same initial printed over a different final.
    diff=((V[k,None]!=V[k])&~(np.isin(V[k,None],[5,7])&np.isin(V[k],[5,7])))|(T[k,None]!=T[k])
    sim[~diff]=-1
    sim-=.044*(HOR[k,None]!=HOR[k])
    score=np.zeros((len(k),19),'f')
    for a in np.unique(l):
        z=sim[:,l==a]
        peak=z.max(1)
        mu=np.partition(z,-min(3,z.shape[1]),axis=1)[:,-3:].mean(1)
        score[:,a]=.64*peak+.36*mu
    return score

def mechanical(e,m,amount=1.,power=.83):
    m=m.copy();k=e.lab
    z=recognize_parts(e)
    base=m[e.ids,:N].copy()
    support=np.maximum(0,z-.72)
    # Only use the best supported classes. Preserve the original scores for unobserved parts.
    best=z.max(1)
    rel=np.clip((best-.715)*9,0,1)
    score=base*power
    scores=support[:,C]*rel[:,None]
    for i,(height,width,pic) in enumerate(zip(e.h*27/e.em,e.w*27/e.em,e.frame)):
        if width>48 or not 14<height<36:continue
        if not HOR[k[i]] and width>=30 and height>=24:
            # A doubled initial extends by roughly half a full character in fixed-pitch type.
            for a,b in [(0,1),(3,4),(7,8),(9,10),(12,13)]:
                if z[i,a]>.76:
                    scores[i,C==b]=max(.23,support[i,a])
                    scores[i,C==a]=0.
            # Twin upright bars require a second long column on the far side of the initial.
            # Derive the expected separation from the body size.
            x=int(width)
            bars=pic[:int(height),x-11:x-6].sum(0)
            if bars.max()<.64*height:
                scores[i,np.isin(V,[1,3,5,7])]-=.16
            continue
        if HOR[k[i]]:
            if T[k[i]]==0 and V[k[i]] in [13,17]:
                # Count stems below a horizontal vowel.
                occ=pic[round(height)-5:round(height)-1,:].mean(0)
                stems=[b-a for a,b in runs(occ>.5) if b-a>=2]
                if len(stems)>=2:scores[i,V==17]+=.15
                if len(stems)==1:scores[i,V==13]+=.06
            continue
        p=pic[4:19,:15]
        rows=p.sum(1)
        left=rows[:5].max()
        if z[i,9]>.80 and left<10:
            scores[i,C==9]+=.115
        if 21<=height<=34 and width<30:
            # Three levels of ink and an open bottom-right distinguish the aspirated dental.
            if rows[4:8].min()>7 and rows[5:9].max()>=12 and rows[8:13].max()>=12 and rows[1:5].max()<=12.5:
                scores[i,C==16]+=.172
        if z[i,12]>.77 and z[i,14]>.68 and rows[4:8].min()>=7:
            scores[i,C==14]+=.15
    score+=amount*scores
    m[e.ids,:N]=score+base.max(1,keepdims=True)-score.max(1,keepdims=True)
    return m

def restore_ink(e,labels,score,export=False):
    """Register repeated printing impressions into a local grayscale template per syllable.
    To score an observation, remove that impression from its own estimated template."""
    Z=e.frame[:,:36,:36].copy()
    Z=np.stack([cv2.GaussianBlur(p,(5,5),.82) for p in Z])
    q=units(Z-Z.mean((1,2),keepdims=True))
    ids=e.ids
    before=score[ids,:N]
    lab=np.array([KS.index(c) for c in labels])
    weight=np.exp(np.maximum(-3,(before[np.arange(len(lab)),lab]-before.max(1))/.072))
    templates=[];classes=[];rows=[];aligned=[]
    for c in np.unique(lab):
        idx=np.flatnonzero(lab==c)
        if not len(idx):continue
        ref=idx[np.argmax(weight[idx])]
        # Translation-only registration preserves width, type size and baseline information.
        pics=Z[idx]
        if len(idx)>1:
            moved=[]
            for i in idx:
                f=cv2.copyMakeBorder(Z[i],2,2,2,2,cv2.BORDER_CONSTANT,None,0)
                v=cv2.matchTemplate(f,Z[ref],cv2.TM_CCOEFF_NORMED)
                y,x=np.unravel_index(v.argmax(),v.shape)
                moved.append(f[y:y+36,x:x+36])
            pics=np.array(moved)
        t=(pics*weight[idx,None,None]).sum(0)
        templates.append(t/weight[idx].sum())
        rows.append(idx);aligned.append(pics);classes.append(c)
    P=np.stack(templates)
    if export:return list(zip([KS[j] for j in classes],P,[len(x) for x in rows]))
    raw=np.zeros_like(before)
    # Leave-one-out nearest exemplars for directly repeated characters.
    proto=units(P-P.mean((1,2),keepdims=True))
    sim=q@proto.T
    for dx,dy in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,1),(1,-1)]:
        x=np.roll(Z,(dx,dy),(1,2))
        if dx<0:x[:,dx:]=0
        if dx>0:x[:,:dx]=0
        if dy<0:x[:,:,dy:]=0
        if dy>0:x[:,:,:dy]=0
        sim=np.maximum(sim,units(x-x.mean((1,2),keepdims=True))@proto.T-.006*(abs(dx)+abs(dy)))
    for k,(idx,pics) in enumerate(zip(rows,aligned)):
        if len(idx)==1:sim[idx,k]=-1;continue
        d=pics*weight[idx,None,None]
        other=d.sum(0)-d
        sim[idx,k]=(units(pics-pics.mean((1,2),keepdims=True))*units(other-other.mean((1,2),keepdims=True))).sum(1)
    raw[:,classes]=np.maximum(0,sim-.907)
    return raw

def press(e,m):
    """Measure the head stroke relative to the calibrated body size and the page's ink width."""
    v=m.copy()
    for k,idx,p in zip(e.ids,e.lab,e.tiles):
        initial=C[idx]
        if T[idx]!=0 or not VER[idx]:continue
        if initial not in (2,3,12,14):continue
        p0=p[:,:round(p.shape[1]*.54)]
        h,w=p0.shape
        if not .77*e.em<=h<=1.23*e.em:continue
        profile=p0.sum(1)
        where=np.flatnonzero(profile>=w*.22)
        if not len(where):continue
        y=where[0]
        if initial in (12,14):
            # A ㅊ has a short mark above the main bar of ㅈ.
            band=max(2,round(.105*e.em))
            upper=profile[y:y+band].max(initial=0)
            lower=profile[y+band:y+band+round(.14*e.em)].max(initial=0)
            extra=(y<.13*e.em or (y<.22*e.em and upper<.62*w and lower>upper*1.28))
            alt=14 if extra else 12
            strength=.095 if extra else .104
        else:
            # A ㄴ has no upper horizontal.
            if y>.4*h or profile[y:y+max(2,int(e.pen*1.2))].max(initial=0)>.47*w:continue
            alt=2;strength=.065
        v[k,np.flatnonzero((C==alt)&(T==0))]+=strength
        v[k,:N]-=v[k,:N].max()-m[k,:N].max()
    return v
