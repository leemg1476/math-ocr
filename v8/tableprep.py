"""Projection smoothing, straight rules, and overlapping line candidates."""
import numpy as np, cv2
from scanocr import runs,scale_lines

def project(gray):
    h,w=gray.shape
    bg=cv2.dilate(gray,cv2.getStructuringElement(cv2.MORPH_RECT,(23,23)))
    # Local paper white handles shaded borders and a varying scan background.
    ink=cv2.subtract(bg,gray)
    thresh,m=cv2.threshold(ink,0,1,cv2.THRESH_OTSU)
    ys,xs=np.nonzero(m)
    if len(xs)<12:return None
    step=max(1,len(xs)//48000)
    ys,xs=ys[::step],xs[::step]
    def quality(a):
        rows=np.bincount(np.rint(ys-(xs-w*.5)*np.tan(np.deg2rad(a))+w*.05).astype(int),minlength=h)
        z=rows[:-1]+rows[1:]
        return z@z
    angle=max(np.arange(-2.5,2.51,.25),key=quality)
    angle=max((angle+x for x in (0,.06,-.06,.12,-.12)),key=quality)
    if abs(angle)>.035:
        M=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
        ink=cv2.warpAffine(ink,M,(w,h))
        thresh,m=cv2.threshold(ink,0,1,cv2.THRESH_OTSU)
    clean=m.copy();marks=[]
    for vertical in (True,False):
        def kernel(a,b=1):return np.ones((a,b) if vertical else (b,a),np.uint8)
        close=cv2.morphologyEx(m,cv2.MORPH_CLOSE,kernel(3))
        L=40 if vertical else 54
        line=cv2.morphologyEx(close,cv2.MORPH_OPEN,kernel(L))
        n,_,st,_=cv2.connectedComponentsWithStats(line)
        mask=np.zeros_like(m)
        for x,y,l,r,A in st[1:]:
            length=r if vertical else l
            width=l if vertical else r
            if length<1 or width>max(14,.065*length):continue
            if width<6:mask[y:y+r,x:x+l]=1
            else:mask[y:y+r,x:x+l]=line[y:y+r,x:x+l]
            if length>55:marks.append((int(x),int(y),int(l),int(r),vertical))
        clean[cv2.dilate(mask,kernel(5,3))>0]=0
    n,cc,stats,_=cv2.connectedComponentsWithStats(clean)
    valid=(stats[:,4]>=2)&(stats[:,2]<w*.65)&(stats[:,3]<max(h*.47,48))
    valid[0]=False
    for i,(x,y,a,b,A) in enumerate(stats[1:],1):
        if min(x,y,w-x-a,h-y-b)<4 and max(a,b)>max(28,5*min(a,b)):valid[i]=False
    mask=valid[cc]
    typical=stats[valid & (stats[:,3]>=6) & (stats[:,2]>=3) & (stats[:,3]<42),3]
    H=float(np.percentile(typical,74)) if len(typical) else 16.
    ink=(np.clip(ink.astype('f')*min(2.4,104/max(thresh,32)),0,255).astype('uint8')*cv2.dilate(mask.astype('uint8'),np.ones((3,3),'uint8')))
    return ink,mask,marks,H,float(angle)
def bands(mask,H):
    # Create both whole bands and cuts at partial valleys. The line solver prices both.
    profile=mask.sum(1)
    neigh=cv2.dilate(profile.astype('f')[:,None],np.ones((max(13,int(H*1.3)),1),'uint8')).ravel()
    on=profile>=np.maximum(2,.023*neigh)
    groups=[]
    for y,b in runs(on):
        if groups and y-groups[-1][1]<=max(1,.17*H) and min(b-y,groups[-1][1]-groups[-1][0])<.4*H:groups[-1][1]=b
        else:groups.append([y,b])
    groups=[(y,b)for y,b in groups if b-y>=max(5,H*.35) and profile[y:b].sum()>=18]
    seq=[]
    f=max(3,round(H*.47))
    for i,(y,b) in enumerate(groups):
        lo=max(0,y-2,(y+groups[i-1][1])//2 if i else 0)
        hi=min(len(profile),b+2,(b+groups[i+1][0])//2 if i+1<len(groups) else len(profile))
        paths=[(lo,hi)]
        if b-y>=1.43*H:
            q=profile[y:b]
            valley=[k for k in range(f,len(q)-f) if q[k]<=q[k-1] and q[k]<q[k+1]
                    and q[k]<.52*min(q[k-f:k].max(),q[k+1:k+f+1].max())]
            cuts=[]
            for k in sorted(valley,key=lambda k:q[k]):
                if min([abs(k-a) for a in cuts]+[k,len(q)-k])>=H*.60:cuts.append(k)
            edges=[lo]+[y+k for k in sorted(cuts)]+[hi]
            if cuts:paths+=list(zip(edges,edges[1:]))
        seq.append(paths)
    return seq
def outlines(mask,levels):
    spans=[(lo,hi,runs(mask[lo:hi].any(0)))for branches in levels for lo,hi in branches]
    return scale_lines(mask,spans)

