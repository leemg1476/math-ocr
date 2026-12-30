"""Closed form discriminants from rendered glyphs. No scan, transcription or OCR model."""
from engines import *
import string,hashlib
from functools import lru_cache
OUT=ROOT/'v7cache'
CH=string.ascii_uppercase+string.ascii_lowercase+string.digits+'.,:;+-~/%()[]<>=!?*&$#_\'"Éé'
FAMILIES=['times timesbd cambria.ttc cambriab georgia georgiab BOOKOS BOOKOSB CENTURY BASKVILL GARA GARABD batang.ttc',
 'arial arialbd calibri calibrib ARIALN tahoma tahomabd verdana verdanab gulim.ttc malgun segoeui',
 'cour courbd consola consolab lucon LTYPE LTYPEB',
 'timesi timesbi ariali georgiai BOOKOSI couri cambriai GARAIT calibriz']
def unit(x):
    x=x.reshape(len(x),-1)
    return x/np.sqrt(np.maximum((x*x).sum(1,keepdims=True),1.e-7))
def desc(tile):
    n=len(tile)
    im=np.pad(tile.astype('f'),((0,0),(3,3),(3,3))).reshape(-1,24)/255.
    sm=cv2.GaussianBlur(im,(5,5),.67)
    gx=cv2.Sobel(sm,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(sm,cv2.CV_32F,0,1,ksize=3)
    strength=np.sqrt(gx*gx+gy*gy+.001)
    def cell(x,g=6):
        return cv2.resize(x,(g,n*g),interpolation=cv2.INTER_AREA).reshape(n,-1)
    H=[]
    for z in (gx,gy,(gx+gy)*.7071,(gx-gy)*.7071):
        for sign in [-1,1]:
            a=np.maximum(sign*z/strength-.54,0.)*strength**.74
            H.append(cv2.GaussianBlur(a,(5,5),.95))
    orient=np.hstack([cell(h)**.63 for h in H])
    cross=np.hstack([cell(H[i]*H[j],4)**.42 for i,j in [(0,2),(0,3),(1,2),(1,3),(4,6),(4,7),(5,6),(5,7),(0,1),(2,3)]])
    low=cell(sm,10)
    low-=.64*low.mean(1,keepdims=True)
    return np.hstack([unit(orient),.72*unit(cross),.63*unit(low)])
def phantom(g,cap,rng):
    # Vary ink growth, aspect, blur, subpixel phase, skew and the sampling aperture.
    p=cv2.copyMakeBorder(g,6,6,6,6,cv2.BORDER_CONSTANT,value=0)
    if (d:=int(rng.choice([0,0,1,1,2,3])))>0:
        p=cv2.dilate(p,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(1+2*d,1+2*d)))
    h,w=p.shape
    f=rng.uniform(10,24)/cap
    fx=f*rng.uniform(.87,1.12)
    p=cv2.GaussianBlur(p,(9,9),rng.uniform(.35,1.68))
    p=cv2.warpAffine(p,np.float32([[fx,f*rng.uniform(-.069,.069),rng.random()],[fx*rng.uniform(-.032,.032),f,rng.random()]]),(round(fx*w)+2,round(f*h)+2))
    if rng.random()<.5:p=np.clip((p.astype('f')-100)*1.65+100,0,255).astype('uint8')
    bb=cv2.boundingRect((p>rng.uniform(65,151)).astype('uint8'))
    x,y,r,t=bb
    if min(r,t)<1:p=g
    else:
        p=p[y:y+t,x:x+r].copy()
        if r>5 and rng.random()<.22:
            edge=0 if rng.random()<.5 else -1
            off=int(t*rng.random()*.8)
            p[off:off+max(1,round(t*.24)),edge]=rng.integers(60,251)
    return cv2.resize(p,(18,18),interpolation=cv2.INTER_LINEAR)
def generate():
    rng=np.random.default_rng(5836)
    images=[];labels=[];classes=[];files=[]
    for g,family in enumerate(FAMILIES):
        for f in family.split():
            path=fast.base.FONTS/(f if '.' in f else f+'.ttf')
            if not path.is_file():continue
            font=fast.face_at((str(path),0),64*54)
            cap=fast.render(font,'H').height
            files.append(f)
            for j,c in enumerate(CH):
                if not font.get_char_index(ord(c)):continue
                pic=fast.render(font,c)
                if pic is None:continue
                for rep in range(12 if g!=2 else 22):
                    images.append(phantom(np.asarray(pic),cap,rng))
                    labels.append(j);classes.append(g*len(CH)+j)
        print('fonts',len(files),len(images),flush=True)
    data=np.vstack([desc(np.stack(images[i:i+512])) for i in range(0,len(images),512)])
    def means(a,k):
        M=np.zeros((k,data.shape[1]),'f')
        np.add.at(M,a,data)
        return M/np.bincount(a,minlength=k).clip(1).astype('f')[:,None]
    n=len(CH)
    labels=np.asarray(labels)
    classes=np.asarray(classes)
    mu=means(labels,n)
    proto=means(classes,n*len(FAMILIES))
    diff=data-mu[labels]
    cov=(diff.T@diff)/len(diff)
    w,U=np.linalg.eigh(cov)
    center=data.mean(0)
    W=(U*(np.maximum(0,w)+w.mean()*.23)**(-.40))
    Y=unit((mu-center)@W)
    Z=unit((proto-center)@W)
    a=data-center
    ridge=np.linalg.solve(a.T@a+np.eye(a.shape[1])*1.9,(mu-center).T*np.bincount(labels))
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/'latin.npz',center=center,W=W,Y=Y,Z=Z,ridge=ridge.astype('f'),names=files,n=len(labels),alphabet=CH)
if __name__=='__main__':generate()

