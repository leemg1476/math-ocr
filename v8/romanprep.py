from engines import *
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
        rule=cv2.morphologyEx(close,cv2.MORPH_OPEN,np.ones(size(1,max(110,round((w if horizontal else h)*.16))),np.uint8))
        lines|=cv2.dilate(rule,np.ones(size(3,3),np.uint8))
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

