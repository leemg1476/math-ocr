"""Font-only synthetic scan simulation and regularized within-character whitening."""
from engines import *
import scanocr as v4
import json
from functools import lru_cache
KS=fast.base.KS
ABC=v4.abc
ALL=KS+ABC
OUT=ROOT/'v5cache'
OUT.mkdir(exist_ok=True)
FACES=[('batang.ttc',0),('batang.ttc',2),('gulim.ttc',0),('gulim.ttc',2),('H2MJRE.TTF',0),('H2MJSM.TTF',0),('H2GTRE.TTF',0),('H2GSRB.TTF',0),('H2GTRM.TTF',0),('H2GPRM.TTF',0),('H2HDRM.TTF',0),('H2PORL.TTF',0),('H2SA1M.TTF',0),('HMFMPYUN.TTF',0),('HMFMOLD.TTF',0),('malgun.ttf',0),('malgunbd.ttf',0),('NGULIM.TTF',0),('NotoSerifKR-VF.ttf',0),('NotoSansKR-VF.ttf',0)]
def renderbook(face,chars=ALL):
    path=fast.base.FONTS/face[0]
    font=fast.face_at((str(path),face[1]),64*52)
    out=np.zeros((len(chars),56,56),np.uint8)
    for i,c in enumerate(chars):
        if not font.get_char_index(ord(c)):continue
        im=fast.render(font,c)
        if im is not None:
            out[i]=cv2.resize(np.asarray(im),(56,56),interpolation=cv2.INTER_LINEAR)
    return out
def units(x):
    x=x.reshape(len(x),-1)
    return x/np.sqrt(np.maximum((x*x).sum(1,keepdims=True),1.e-8))
def simulate(A,delta,sigma,sample_rate,seed):
    n=len(A)
    rng=np.random.default_rng(seed)
    # Dilation is applied before optical blur, integration and subpixel sampling.
    x=np.pad(A,((0,0),(4,4),(4,4))).reshape(-1,64)
    if delta:
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*abs(delta)+1,)*2)
        x=(cv2.dilate if delta>0 else cv2.erode)(x,k)
    x=cv2.GaussianBlur(x,(9,9),sigma)
    x=np.clip((x.astype('f')-114)*1.7+114,0,255).astype('uint8')
    x=x.reshape(n,64,64)
    side=56+2*delta
    out=np.empty((n,28,28),np.uint8)
    noise=rng.uniform(-1.2,1.2,size=(n,4))
    for j,pic in enumerate(x):
        dx,dy,sx,sy=noise[j]
        step=(side+sx)/sample_rate
        mat=np.float32([[step,sy*.003,4-delta+dx+step*.5-.5],[sx*.006,(side+sy)/sample_rate,4-delta+dy+step*.5-.5]])
        q=cv2.warpAffine(pic,mat,(sample_rate,sample_rate),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        out[j]=cv2.resize(q,(28,28),interpolation=cv2.INTER_LINEAR)
    return out
