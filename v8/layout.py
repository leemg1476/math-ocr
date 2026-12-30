from reader import *
from scanocr import runs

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
        rule=cv2.morphologyEx(close,cv2.MORPH_OPEN,np.ones(size(1,max(61,round((w if horizontal else h)*.104))),np.uint8))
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
    marks=set()
    for i,(l,r,cut) in enumerate(parts):
        box=v4.bounds(mask,y,b,l,r)
        if box is None:continue
        x,s,z,t=box
        if not cut and .093*H<z-x<.365*H and t-s<.453*H and t-y>.70*H and s-y>.46*H and (i+1==len(parts) or parts[i+1][0]-z>=.19*H):marks.add(i)
    for i,(l,_,_) in enumerate(parts):
        for j in range(i,min(i+6,len(parts))):
            if j>i and (j in marks or i in marks):break
            u,r,_=parts[j]
            if j>i and (r-l>1.52*H or u-parts[j-1][1]>.23*H):break
            if (bb:=v4.bounds(mask,y,b,l,r)) is None:continue
            x,s,z,t=bb
            pic=cv2.resize(ink[s:t,x:z],(16,16),interpolation=cv2.INTER_AREA)
            props.append((i,j+1,bb,pic,parts[i][2]))
    return parts,props
def patches(gray):
    ink,mask,bands=prepare(gray)
    groups=split_marks(mask,ink,v4.scale_lines(mask,bands))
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
            if not ko:
                ck=4.
                if best[k]>.58 and lat[k]<best[k]-.26 and .66<=lw<1.25 and lh>.8 and ((i==0 or x-parts[i-1][1]>H) and (j==n or parts[j][0]-r>H)):
                    ck=.052
            if ko and (lw<.75 and lh<.95 or lw<.65) and cl<.21:ck+=.21
            if ko and lw<.7 and .66<lh<1.1 and lat[k]>best[k]+.08 and ABC[ls[k].argmax()].isdigit():
                cl=min(.08,cl);letters[k]=ABC[ls[k].argmax()]
            if body and .51<lw<1.19 and .45<lh<1.2 and (lat[k]<.51 or best[k]>lat[k]-.09):
                ck=min(ck,.104+.10*abs(lw-.81)+.10*abs(lh-.86)-.35*(best[k]-.32))
                if lw>.59 and (lh>.53 or lw>.68):cl=max(cl,.169)
            if body and 1.145<lw<1.52 and .44<lh<.77 and j-i>=2:
                ck=min(ck,.069)
            if ko and len(raw)<=4 and lw>.78 and lh>.6 and best[k]>lat[k]-.01:
                ck=min(ck,.12)
            if ko and len(raw)<=5 and .32<lw<.78 and .65<lh<1.18 and lat[k]>best[k]+.105 and ABC[ls[k].argmax()].isdigit():
                cl=.042;ck=.65;letters[k]=ABC[ls[k].argmax()]
            if not cut and .095<lw<.37 and lh<.46 and t-y>.68*H:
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
                if not cut and .095<lw<.37 and lh<.46 and t-y>.68*H:c=',' if lh>=.24 and lh>=lw*1.20 else '.'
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
            if lo<.14*H:threshold=max(.28*H,lo+.2*H)
        if ko and len(path)<=4:threshold=.43*H
        if body and len(gaps)>4 and mid>.7*H:threshold=mid+.55*H
        pieces=[]
        for (x,s,r,t),c,k,ck in path:
            if last is not None and x-last>(min(threshold,.38*H) if korean(c) and korean(text[-1]) and not body else threshold):
                numeric=((c.isdigit() and text[-1] in ':.') or (text[-1].isdigit() and c in ':.'))
                if ko and c.isdigit() and text[-1].isdigit() and x-last<.80*H:numeric=True
                if ko and text[-1]==')' and korean(c) and x-last<.55*H:numeric=True
                if not numeric or x-last>H*(.80 if ko else .48):text+=' ';pieces.append(None)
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
        if not body:
            text=re.sub(r'(?<=\d),(?=\d| |$)', '.', text)
            def smallcaps(mt):
                token=mt[0]
                return token.upper() if sum(x.isupper() for x in token)>=.6*len(token) else token
            text=re.sub('[a-zA-Z]{3,}',smallcaps,text)
        if trace is not None:
            trace.extend([(k,c) for k,c in zip(pieces,text) if k is not None and korean(c)])
        if debug:print(len(labels),round(H,1),round(ratio,2),round(threshold,1),text)
        if H>14 and sum(z.isupper() for z in text)>4:
            text=re.sub(r'(?<=[A-Z])--+(?=[A-Z])','—',text)
        if not ko:
            for (x,s,r,t),c,k,ck in path:
                if c in '-_' and (r-x)>1.15*H and t-s<.20*H:
                    text=text.replace(' '+c+' ',' — ',1)
        labels.append(text)
    return '\n'.join(labels)


def split_marks(mask,ink,groups):
    # Recover punctuation touching the x-projection of the preceding letter.
    out=[]
    for y,b,raw,H in groups:
        boxes=[]
        for j,(l,s,r,t) in enumerate(raw):
            boxes.append((l,s,r,t))
            if r-l<.51*H or r-l>2.6*H or (t-s)<.63*H:continue
            if j+1<len(raw) and raw[j+1][0]-r<.16*H:continue
            _,cc,st,_=cv2.connectedComponentsWithStats(mask[s:t,l:r].astype('uint8'))
            for idx,(x,v,c,d,area) in enumerate(st[1:],1):
                x,v,c,d=map(int,(x,v,c,d))
                if x+c!=r-l or x<.36*H or not (.10*H<c<.36*H and .12*H<d<.45*H):continue
                if v<.46*H or v+d<t-s-.16*H or area<.42*c*d or d<c*.83:continue
                other=np.where((cc>0)&(cc!=idx))
                if not len(other[1]) or other[1].max()>x+.11*H or other[0].max()<.56*H:continue
                mask[s:t,l+x:r]&=cc[:,x:]==idx
                ink[s:t,l+x:r]*=cc[:,x:]==idx
                boxes[-1:]=[(l,s,l+x,t),(l+x,s+v,r,s+v+d)]
                break
        out.append((y,b,boxes,H))
    return out
