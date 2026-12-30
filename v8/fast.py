"""회색조 글자 인식과 글꼴 후보 검색. PNG와 설치된 글꼴만 사용."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
from functools import lru_cache
import time, ctypes, argparse, json
from concurrent.futures import ProcessPoolExecutor
import freetype as ft
from PIL import Image, ImageOps
import blind_ocr as base
import repair, sys

SIDE=16
SPECIAL='.,·<>[]()「」-:?!/“”‘’%+『』《》〈〉ㆍ…※' + ''.join(chr(i) for i in range(0x2460,0x2474))
SPECIAL+=chr(34)+chr(39)+';′″=~&@#*_{}|'+chr(92)
CHARS=base.CHARS+SPECIAL
FULL=base.FULL+SPECIAL
CUT=62
TABLE=bytes([0]*CUT+[255]*(256-CUT))

@lru_cache(maxsize=48)
def face_at(face,size64):
    f=ft.Face(str(face[0]),index=face[1])
    f.set_char_size(size64)
    return f

def render(f,c,phase=0):
    f.set_transform(ft.Matrix(65536,0,0,65536),ft.Vector(phase,0))
    f.load_char(c,ft.FT_LOAD_RENDER|ft.FT_LOAD_NO_HINTING|ft.FT_LOAD_NO_BITMAP)
    b=f.glyph.bitmap
    if not b.width or not b.rows: return None
    im=Image.frombytes('L',(b.width,b.rows),ctypes.string_at(b._FT_Bitmap.buffer,b.pitch*b.rows),'raw','L',b.pitch)
    box=im.point(TABLE).getbbox()
    return im.crop(box) if box else None

def resize(img):
    return img.resize((SIDE,SIDE),Image.Resampling.BILINEAR).tobytes()

def build(item):
    face,allchars,cache=item
    path=Path(face[0])
    file=cache/f'gray6-{path.name}-{face[1]}-{path.stat().st_mtime_ns}-{int(allchars)}.npz'
    if file.exists():return file
    f=face_at(face,48*64)
    alphabet=FULL if allchars else CHARS
    data=np.zeros((len(alphabet),SIDE*SIDE),np.uint8)
    shapes=np.zeros((len(alphabet),2),np.int16)
    for i,c in enumerate(alphabet):
        if not f.get_char_index(ord(c)):continue
        try:im=render(f,c)
        except ft.FT_Exception:continue
        if im is None:continue
        data[i]=np.frombuffer(resize(im),np.uint8)
        shapes[i]=im.size
    name=' '.join(base.load(face,48).getname())
    np.savez(file,data=data,shapes=shapes,name=name)
    return file

def vectors(raw,wh):
    x=raw.astype('f')/255
    density=x.mean(-1)
    x/=np.sqrt(np.maximum(1e-7,np.sum(x*x,axis=-1,keepdims=True)))
    aspect=wh[...,0]/np.maximum(1,wh[...,1])
    return np.concatenate((x,(aspect*.60)[...,None],(density*1.5)[...,None]),axis=-1).astype('f')

def dist(a,b):
    return (np.einsum('ij,ij->i',a,a)[:,None]+np.einsum('ij,ij->i',b,b)[None,:])-2*(a@b.T)

class Bank:
    def __init__(self,face,src,full=False):
        self.face=face
        self.abc=FULL if full else CHARS
        with np.load(src,allow_pickle=False) as z:
            self.name=str(z['name'])
            self.shape=z['shapes']
            self.x=vectors(z['data'],self.shape)
        self.x[self.shape[:,0]==0]=0
        self.norm=np.einsum('ij,ij->i',self.x,self.x)
        self.norm[self.shape[:,0]==0]=10

def library(folder,cache):
    cache.mkdir(exist_ok=True,parents=True)
    faces=[f for f in base.faces(folder) if base.support(f)]
    tasks=[(f,False,cache) for f in faces]
    with ProcessPoolExecutor(max_workers=4) as pool:
        banks=[Bank(f,v) for f,v in zip(faces,pool.map(build,tasks))]
    return banks

def vectorize(gs):
    return vectors(np.frombuffer(b''.join(resize(g['g']) for g in gs),np.uint8).reshape(len(gs),-1),
                   np.array([(g['w'],g['h']) for g in gs]))

def segment(path):
    im=ImageOps.invert(Image.open(path).convert('L'))
    a=np.asarray(im)
    ink=a>=CUT
    h,w=ink.shape
    runs=base.runs(ink.any(1))
    rules=[int(y) for y,z in runs if z-y<.004*h and ink[y:z].any(0).sum()>.6*w]
    low=max([y for y in rules if y<h*.15]+[-1])
    high=min([y for y in rules if y>h*.85]+[h])
    lines=[]
    for y,z in runs:
        y,z=int(y),int(z)
        if not low<y<high or z-y<.002*h:continue
        m=z-y
        boxes=[]
        for x,r in base.runs(ink[y:z].any(0)):
            x,r=int(x),int(r)
            ys=np.flatnonzero(ink[y:z,x:r].any(1))
            u,v=int(y+ys[0]),int(y+ys[-1]+1)
            if boxes:
                l,t,p,b=boxes[-1]
                if (not (p-l<=.268*m and b-t>.83*m) and r-l<=1.05*m and
                    min(v-u,b-t)>.35*m and x-p<=.165*m+.55 and min(p-l,r-x)<.57*m
                    and (min(p-l,r-x)<.30*m or x-p<=.09*m+.3)):
                    boxes[-1]=(l,min(t,u),r,max(b,v))
                    continue
            boxes.append((x,u,r,v))
        line=[]
        for x,u,r,v in boxes:
            g=im.crop((x,u,r,v))
            line.append(dict(box=(x,u,r,v),g=g,w=r-x,h=v-u,line=m,_page=im,
                        d=float(a[u:v,x:r].mean()/255),y=y))
        if line:lines.append(line)
    return lines

def groups(lines):
    broad=[g for row in lines for g in row if .61*g['line']<g['w']<1.14*g['line'] and g['h']>.61*g['line']]
    if not broad: broad=sum(lines,[])
    sets=[[g for g in broad if (g['d']>=.34)==k] for k in (0,1)]
    if min(map(len,sets))<3:sets=[broad]
    for row in lines:
        for g in row:
            g['group']=int(len(sets)>1 and g['d']>=.34)
            if g['w']<.30*g['line'] and (g['h']>.87*g['line'] or g['h']<.5*g['line']) and len(sets)>1:
                g['group']=int(np.median([v['d'] for v in row])>=.34)
    return sets

def sample(gs,n=24):
    part=[gs[i] for i in np.linspace(0,len(gs)-1,min(n,len(gs)),dtype=int)]
    q=vectorize(part)
    d=dist(q,q)
    chosen=[]
    for j in range(len(part)):
        if not chosen or d[j,chosen].min()>.06:chosen.append(j)
    return [part[j] for j in chosen],q[chosen]

def average(banks):
    x=sum(b.x for b in banks)/len(banks)
    x[:,:-2]/=np.maximum(np.linalg.norm(x[:,:-2],axis=1,keepdims=True),1e-6)
    return x

def routing(q,mean,k=3):
    dd=dist(q,mean)
    return np.argpartition(dd,k-1,axis=1)[:,:k]

def coarse(banks,q,idx):
    # 1차 탐색. 미지의 글자마다 공통 대표 모양과 가까운 k개 열만 읽는다.
    ranks=[]
    for bank in banks:
        delta=bank.x[idx]-q[:,None,:]
        score=np.einsum('ijk,ijk->ij',delta,delta).min(1).mean()
        ranks.append(float(score))
    return np.array(ranks)

def exact(banks,q,order):
    ranking=[]
    for i in order:
        b=banks[i]
        d=dist(q,b.x)
        k=d.argmin(1)
        ranking.append((float(d.min(1).mean()),int(i),k,d.min(1)))
    ranking.sort(key=lambda v:v[0])
    return ranking

def search(banks,mean,gs,keep=6):
    sub,q=sample(gs)
    idx=routing(q,mean) if keep<len(banks) else None
    if idx is None:
        order=np.arange(len(banks))
    else:
        scores=banks.lookup(q,idx) if hasattr(banks,'lookup') else coarse(banks,q,idx)
        order=np.argsort(scores)[:keep]
    rank=exact(banks,q,order)
    return sub,q,order,rank


@lru_cache(maxsize=30000)
def variants(face,px64,c):
    f=face_at(face,px64)
    return [np.asarray(im,dtype='f') for phase in (0,16,32,48) if (im:=render(f,c,phase)) is not None]

def deviation(a,b):
    # 회색조 제곱 오차. 한 픽셀의 테두리 차이로 생기는 정렬 오차도 비교한다.
    h,w=a.shape
    r,s=b.shape
    if abs(h-r)>2 or abs(w-s)>2:return 1.
    m=min(h,r); n=min(w,s)
    if h==r and w==s:
        d=a-b
        return float(np.vdot(d,d))/max(1.,float(np.vdot(a,a)))
    aa=float(np.vdot(a,a)); bb=float(np.vdot(b,b))
    best=0.
    for i in range(abs(h-r)+1):
        for j in range(abs(w-s)+1):
            x=a[i:i+m,j:j+n] if h>=r and w>=s else a[(i if h>r else 0):][:m,(j if w>s else 0):][:,:n]
            y=b[(i if r>h else 0):][:m,(j if s>w else 0):][:,:n]
            best=max(best,float(np.vdot(x,y)))
    return (aa+bb-2*best)/max(1.,aa)

def loss(face,size,a,c):
    best=1.
    for b in variants(face,size,c):
        d=deviation(a,b)
        if d<best:best=d
        if best<.001:break
    return best

def fit(bank,items):
    # 택한 글꼴의 표본으로 정수, 소수 크기를 차례로 추정한다.
    ss,q=sample(items,15)
    d=dist(q,bank.x)
    top=d.argmin(1)
    ii=d.min(1).argsort()[:4]
    pairs=[(np.asarray(ss[j]['g'],dtype='f'),bank.abc[top[j]]) for j in ii]
    est=float(np.median([48*(ss[j]['w']+ss[j]['h'])/bank.shape[top[j]].sum() for j in ii]))
    def cost(sz):
        return sum(loss(bank.face,sz,a,c) for a,c in pairs)
    base64=max(8,round(est))*64
    sz=min(range(base64-96,base64+97,32),key=cost)
    sz=min(range(sz-24,sz+25,8),key=cost)
    return min(range(sz-6,sz+7,2),key=cost)

def discover(lines,banks,mean,keep=6):
    found=[]
    for number,gs in enumerate(groups(lines)):
        sub,q,order,rank=search(banks,mean,gs,keep)
        b=banks[rank[0][1]]
        sizes={}
        for h in sorted(set(g['line'] for g in gs)):
            tol=max(1,h*.048)
            if sizes and h-max(sizes)<=tol:continue
            part=[g for g in gs if abs(g['line']-h)<=tol]
            sizes[h]=fit(b,part)
        found.append((b,dict(name=b.name,file=Path(b.face[0]).name,index=b.face[1],scores=[(banks[j].name,score) for score,j,_,_ in rank],
                         candidates=[banks[j].name for j in order],sizes={k:v/64 for k,v in sizes.items()},
                         probes=[g['box'] for g in sub])))
        for row in lines:
            for g in row:
                if g['group']==number:
                    g['px64']=sizes[min(sizes,key=lambda h:abs(g['line']-h))]
                    g['_em']=g['px64']
    return found

def read_batch(items,b):
    q=vectorize(items)
    d=dist(q,b.x)
    dims=b.shape.astype('f')*(1/48)
    for g,dd in zip(items,d):
        w,h=g['w'],g['h']
        sz=g['px64']
        px=sz/64
        x=np.asarray(g['g'],dtype='f')
        delta=((dims[:,0]-w/px)**2+(dims[:,1]-h/px)**2)
        dd+=.5*delta
        best,c=1.2,'?'
        ii=np.argpartition(dd,31)[:32]
        for t,i in enumerate(ii[dd[ii].argsort()]):
            if t>=6 and best<.02:break
            ci=b.abc[i]
            e=loss(b.face,sz,x,ci)
            if e<best:best,c=e,ci
            if best<.0025:break
        yield c,best

class Engine:
    def __init__(self,banks,cache,keep=6):
        self.banks=banks
        self.cache=cache
        self.full={}
        self.memo={}
        self.mean=banks.mean if hasattr(banks,'lookup') else average(banks)
        self.keep=keep
        self.search_time=0

    def page(self,path):
        lines=segment(path)
        if not lines:raise ValueError('활자를 찾지 못했습니다.')
        t=time.perf_counter()
        found=discover(lines,self.banks,self.mean,self.keep)
        self.search_time+=time.perf_counter()-t
        for i,(bank,_) in enumerate(found):
            todo={}
            if bank.face not in self.full:
                self.full[bank.face]=Bank(bank.face,build((bank.face,True,self.cache)),True)
            for line in lines:
                for g in line:
                    if g['group']!=i:continue
                    g['key']=(bank.face,g['px64'],g['w'],g['h'],g['g'].tobytes())
                    if g['key'] not in self.memo:todo[g['key']]=g
            items=list(todo.values())
            for j in range(0,len(items),96):
                batch=items[j:j+96]
                for g,pred in zip(batch,read_batch(batch,self.full[bank.face])):
                    self.memo[g['key']]=pred
        # 같은 줄에서 전체적인 오차가 커지면 그 부분만 별도 활자 크기로 다시 맞춘다.
        for line in lines:
            for idx,(bank,_) in enumerate(found):
                bad=[g for g in line if g['group']==idx and g['h']>.45*g['line']
                     and self.memo[g['key']][1]>.095]
                if len(bad)<3:continue
                sz=fit(bank,bad)
                trial=[dict(g,px64=sz) for g in bad]
                for g,candidate in zip(bad,read_batch(trial,self.full[bank.face])):
                    if candidate[1]<self.memo[g['key']][1]:
                        g['px64']=sz
                        g['key']=(bank.face,sz,g['w'],g['h'],g['g'].tobytes())
                        self.memo[g['key']]=candidate
        # 잘 맞지 않는 긴 조각은 중앙 부근에서 한 번 더 나누고, 양쪽이 모두 잘 맞으면 채택한다.
        for line in lines:
            revised=[]
            for g in line:
                old=self.memo[g['key']][1]
                if old<.15 or g['h']<.50*g['line']:
                    revised.append(g)
                    continue
                bank=found[g['group']][0]
                book=self.full[bank.face]
                sz=g['px64']
                im=g['g']
                if g['w']>.84*g['line']:
                    x,y,r,v=g['box']
                    w,h=im.size
                    col=np.asarray(im).sum(0)
                    j0=max(1,round(w*.38));j1=max(j0+1,round(w*.62))
                    mid=j0+int(col[j0:j1].argmin())
                    parts=[]
                    for l,u in ((0,mid),(mid,w)):
                        half=im.crop((l,0,u,h))
                        crop=half.point(TABLE).getbbox()
                        if not crop:break
                        a,b,c,d=crop
                        piece=half.crop(crop)
                        parts.append(dict(g,g=piece,action='split',parts=[g['box']],w=piece.width,h=piece.height,
                                        box=(x+l+a,y+b,x+l+c,y+d)))
                    if len(parts)==2:
                        result=list(read_batch(parts,book))
                        if max(p[1] for p in result)>=.12:
                            for sc in (.9,1.1):
                                trial=list(read_batch([dict(u,px64=round(sz*sc)) for u in parts],book))
                                if max(p[1] for p in trial)<.12:
                                    result=trial
                                    sz=round(sz*sc)
                                    break
                        if max(p[1] for p in result)<.12:
                            for u,pred in zip(parts,result):
                                u['px64']=sz
                                u['key']=(bank.face,sz,u['w'],u['h'],u['g'].tobytes())
                                self.memo[u['key']]=pred
                                revised.append(u)
                            continue
                # 소수의 부호 또는 혼합 크기 글자는 주변 크기도 비교한다.
                if old>.15:
                    trial=[dict(g,px64=round(sz*ratio)) for ratio in (.9,1.1,.8,1.2)]
                    for u,pred in zip(trial,read_batch(trial,book)):
                        if pred[1]<self.memo[g['key']][1]:
                            g['px64']=u['px64']
                            g['key']=(bank.face,u['px64'],g['w'],g['h'],g['g'].tobytes())
                            self.memo[g['key']]=pred
                revised.append(g)
            line[:]=revised
        text=[]; out=[]
        for line in lines:
            s=''; prev=None; row=[]
            for g in repair.revise(sys.modules[__name__],self,found,line):
                c,err=g['prediction']
                px=g['px64']/64
                if prev and g['box'][0]-prev>.425*px:s+=' '
                prev=g['box'][2]
                s+=c
                row.append(dict(box=g['box'],c=c,d=err,group=g['group'],px=round(px),action=g.get('action','keep'),source_boxes=g.get('parts',[g['box']])))
            text.append(s);out.append(row)
        return dict(image=path.name,groups=[v for b,v in found],text='\n'.join(text),lines=out,font_count=len(self.banks))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',type=Path,help='PNG 한 개 또는 PNG 폴더')
    ap.add_argument('--fonts',type=Path,default=base.FONTS)
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--cache',type=Path,default=Path('font_cache'))
    ap.add_argument('--disk',action='store_true',help='대규모 파일 모음용 디스크 색인')
    ap.add_argument('--keep',type=int,help='정밀 비교할 글꼴 수')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    files=sorted(args.input.glob('*.png')) if args.input.is_dir() else [args.input]
    t=time.perf_counter()
    if args.disk:
        import sys
        from disk_index import Index
        banks=Index(sys.modules[__name__],args.fonts,args.cache)
    else:
        banks=library(args.fonts,args.cache)
    if not banks or not files: raise SystemExit('한글 글꼴과 PNG 경로를 확인하세요.')
    if args.keep is not None and args.keep<1:ap.error('--keep은 양수여야 합니다.')
    n=args.keep or (6 if len(banks)<100 else 64)
    e=Engine(banks,args.cache,n)
    print('글꼴',len(banks),'종, 초기화',round(time.perf_counter()-t,2),'초')
    for f in files:
        t=time.perf_counter()
        result=e.page(f)
        print(f.name, round(time.perf_counter()-t,3),'초',[g['name'] for g in result['groups']])
        (args.out/(f.stem+'.json')).write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
        (args.out/(f.stem+'.txt')).write_text(result['text']+'\n',encoding='utf8')
if __name__=='__main__':main()

