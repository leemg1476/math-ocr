"""Windows용 글꼴·글자 동시 탐색. 입력은 이미지이고 PDF를 읽지 않는다."""
from pathlib import Path
from PIL import Image, ImageFont, ImageOps
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os, string, json, argparse, time
import numpy as np

FONTS = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
KS = b''.join(bytes((a,b)) for a in range(176,201) for b in range(161,255)).decode('euc_kr')
CHARS = KS + string.ascii_letters + string.digits
FULL = ''.join(map(chr,range(44032,55204))) + string.ascii_letters + string.digits
CUT = [0]*120+[255]*136
SIDE = 32

def faces(folder):
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {'.ttc','.ttf','.otf','.otc'}: continue
        try:
            with path.open('rb') as stream: head=stream.read(12)
        except OSError:
            continue
        n = int.from_bytes(head[8:12],'big') if head[:4]==b'ttcf' else 1
        for index in range(n):
            yield (str(path),index)

def load(face,size):
    return ImageFont.truetype(face[0],size,index=face[1])

def draw(font,c):
    m=font.getmask(c,'L')
    return Image.frombytes('L',m.size,bytes(m))

def support(face):
    try:
        font=load(face,48)
        return draw(font,KS[0]) != draw(font,'\uffff') and draw(font,KS[0]) != draw(font,KS[-1])
    except (ValueError,OSError,OverflowError): return False

def encode(g):
    scaled=g.resize((SIDE,SIDE),Image.Resampling.BILINEAR)
    return scaled.convert('1',dither=Image.Dither.NONE).tobytes()

def build(item):
    face,px,cache,full=item
    path=Path(face[0])
    stamp=path.stat().st_mtime_ns
    file=Path(cache)/f'bin3_{path.name}_{face[1]}_{stamp}_{px}_{int(full)}.npz'
    if not file.is_file():
        font=load(face,px)
        empty=draw(font,'\uffff')
        pieces=[]
        valid=[]
        shapes=[]
        for c in (FULL if full else CHARS):
            g=draw(font,c)
            if g == empty: continue
            b=g.point(CUT).getbbox()
            if not b: continue
            t=g.crop(b)
            pieces.append(encode(t))
            valid.append(c)
            shapes.append(t.size)
        if not valid: return None
        a=np.frombuffer(b''.join(pieces),dtype=np.uint64).reshape(len(pieces),-1)
        np.savez(file,bits=a,chars=np.array(valid),shape=np.array(shapes,dtype=np.int16),
                 name=np.array(' '.join(font.getname())))
    return str(file)

class Bank:
    def __init__(self,file,face):
        self.face=face
        with np.load(file, allow_pickle=False) as a:
            self.name=str(a['name'])
            self.chars=a['chars']
            self.bits=a['bits']
            self.shapes=a['shape']
        self.ink=np.bitwise_count(self.bits).sum(1,dtype=np.int16)

    def distance(self,q):
        delta=np.bitwise_count(self.bits ^ q).sum(1,dtype=np.int16)
        return delta/(self.ink+int(np.bitwise_count(q).sum())+1.e-8)

def make_library(folder,cache,workers=4):
    cache.mkdir(exist_ok=True,parents=True)
    valid=[f for f in faces(folder) if support(f)]
    if not valid: raise ValueError('한글 글꼴을 찾지 못했습니다.')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items=[(f,56,cache,False) for f in valid]
        banks=[Bank(p,f) for p,f in zip(pool.map(build,items),valid) if p]
    return banks

def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)

def feature(g):
    return np.frombuffer(encode(g),dtype=np.uint64)

def segment(path):
    img=ImageOps.invert(Image.open(path).convert('L'))
    ink=np.asarray(img)>=120
    h,w=ink.shape
    marks=runs(ink.any(1))
    # 길게 뻗은 쪽 구분선이 있다면 머리말, 꼬리말을 제외한다.
    rules=[t for t,b in marks if b-t<.004*h and ink[t:b].any(0).sum()>.6*w]
    top=max([int(t) for t in rules if t<h*.15]+[-1])
    bottom=min([int(t) for t in rules if t>h*.85]+[h])
    marks=[(int(t),int(b)) for t,b in marks if top<t<bottom and b-t>.002*h]
    lines=[]
    for t,b in marks:
        height=b-t
        boxes=[]
        for x,r in runs(ink[t:b].any(0)):
            x,r=int(x),int(r)
            ys=np.flatnonzero(ink[t:b,x:r].any(1))
            if not len(ys): continue
            y,z=int(ys[0]+t),int(ys[-1]+1+t)
            if boxes:
                l,u,rr,v=boxes[-1]
                # 자소가 떨어진 음절 합치기. 작은 구두점이나 숫자는 분리한다.
                if (not (rr-l<height*.25 and v-u>height*.88) and r-l<=height*1.025 and min(z-y,v-u)>.36*height and
                    x-rr<=.165*height and min(rr-l,r-x)<.55*height and
                    (min(rr-l,r-x)<.30*height or x-rr<=.09*height)):
                    boxes[-1]=(l,min(u,y),r,max(z,v))
                    continue
            boxes.append((x,y,r,z))
        glyphs=[]
        for x,y,r,z in boxes:
            g=img.crop((x,y,r,z))
            glyphs.append(dict(box=(x,y,r,z),g=g,w=r-x,h=z-y,
                               d=float(ink[y:z,x:r].mean()),line=height,q=feature(g)))
        if glyphs: lines.append(glyphs)
    return lines

def probe(banks,glyphs,n=18):
    sub=[]
    for i in np.linspace(0,len(glyphs)-1,min(len(glyphs),n),dtype=int):
        g=glyphs[i]
        if all(np.bitwise_count(a['q'] ^ g['q']).sum()>70 for a in sub):
            sub.append(g)
        if len(sub)>=n: break
    ranking=[]
    for bank in banks:
        scores=[]
        text=''
        for g in sub:
            dist=bank.distance(g['q'])
            i=np.argmin(dist)
            scores.append(float(dist[i]))
            text+=str(bank.chars[i])
        ranking.append((float(np.mean(scores)),bank,text,scores))
    ranking.sort(key=lambda row:row[0])
    return ranking, sub


def centered(g,side):
    canvas=Image.new('L',(side,side))
    canvas.paste(g,((side-g.width)//2,(side-g.height)//2))
    return int.from_bytes(canvas.point(CUT).convert('1',dither=Image.Dither.NONE).tobytes(),'big')

@lru_cache(maxsize=40)
def font_at(face,px):
    return load(face,px)

@lru_cache(maxsize=60000)
def template(face,px,c,side,scale=1):
    im=draw(font_at(face,px*scale),c)
    if scale>1:
        w,h=im.size
        im=im.resize((max(1,round(w/scale)),max(1,round(h/scale))),Image.Resampling.BOX)
    b=im.point(CUT).getbbox()
    if not b: return 0
    return centered(im.crop(b),side)

def offsets(query,side):
    shifts=[i*side+j for i in (-1,0,1) for j in (-1,0,1)]
    return [(query<<s if s>=0 else query>>-s) for s in shifts]

def fine(g,bank,px,candidates,scale=1):
    side=((px*5//4+12)//8)*8
    raw=centered(g['g'],side)
    shifts=offsets(raw,side)
    best=1.1
    result='?'
    for c in candidates:
        bits=template(bank.face,px,c,side,scale)
        if not bits: continue
        d=min((v^bits).bit_count() for v in shifts)/(raw.bit_count()+bits.bit_count())
        if d<best: best,result=d,c
        elif d==best and c!=result: result='?'
    return result,best

def shortlist(g,bank,px,k=64):
    delta=bank.distance(g['q'])
    dims=np.abs(bank.shapes*(px/56.)-(g['w'],g['h'])).sum(1)
    scores=delta+.8*dims/px
    k=min(k,len(scores))
    ii=np.argpartition(scores,k-1)[:k]
    return ''.join(bank.chars[ii])


@lru_cache(maxsize=12000)
def phases(face,px,c,side):
    # 안티앨리어싱의 미세한 차이를 허용하기 위해 반 픽셀 단위의 네 가지 표본을 만든다.
    im=draw(font_at(face,px*4),c)
    w,h=(im.width+7)//4,(im.height+7)//4
    out=set()
    for x in (0,2):
        for y in (0,2):
            a=Image.new('L',(4*w,4*h))
            a.paste(im,(x,y))
            t=a.resize((w,h),Image.Resampling.BOX)
            b=t.point(CUT).getbbox()
            if b: out.add(centered(t.crop(b),side))
    return tuple(out)

def decode(g,bank,px):
    if g['h'] < .36*g['line']:
        return (',' if g['h']>1.5*g['w'] else '.'),None
    candidates=shortlist(g,bank,px,56)
    if g['w']<=.55*px:
        candidates+=string.digits+'[]()-/'
    side=((px*5//4+12)//8)*8
    raw=centered(g['g'],side)
    shifts=offsets(raw,side)
    def d(t):
        if not t:return 1.
        return min((v^t).bit_count() for v in shifts)/(raw.bit_count()+t.bit_count())
    scores={c:d(template(bank.face,px,c,side)) for c in candidates}
    if min(scores.values())>.045:
        for c in sorted(scores,key=scores.get)[:6]:
            for bits in phases(bank.face,px,c,side):
                scores[c]=min(scores[c],d(bits))
    first,second=sorted(scores,key=scores.get)[:2]
    return ('?' if scores[first]==scores[second] else first),scores[first]

def choose_size(bank,gs):
    # 56px 템플릿의 실제 글자 폭과 높이 비율로 크기를 추정하고 인근 정수 크기를 검사한다.
    examples=[]
    for j in np.linspace(0,len(gs)-1,min(len(gs),16),dtype=int):
        g=gs[j]
        delta=bank.distance(g['q'])
        k=delta.argmin()
        w,h=bank.shapes[k]
        px=56.*(g['w']+g['h'])/(int(w)+int(h))
        examples.append((float(delta[k]),g,str(bank.chars[k]),px))
    examples.sort(key=lambda a:a[0])
    chosen=examples[:9]
    initial=round(float(np.median([e[3] for e in chosen])))
    def loss(px):
        return sum(fine(g,bank,px,c)[1] for _,g,c,_ in chosen)
    return min(range(max(6,initial-3),max(7,initial+4)),key=loss)

def discover(lines,banks):
    glyphs=[g for line in lines for g in line]
    broad=[g for g in glyphs if .61*g['line']<g['w']<1.14*g['line'] and g['h']>.61*g['line']]
    if not broad: broad=glyphs
    # 인쇄 면적 비율로 보통/굵은 글꼴을 거칠게 나눈다.
    cut=.34
    groups=[[g for g in broad if (g['d']>=cut)==heavy] for heavy in (False,True)]
    if min(map(len,groups))<3:
        groups=[broad]
    found=[]
    for idx,group in enumerate(groups):
        ranking,sample=probe(banks,group,24)
        score,bank,chars,ds=ranking[0]
        sizes={}
        for height in sorted(set(g['line'] for g in group)):
            if sizes and height-max(sizes)<=max(2,height*.048): continue
            examples=[g for g in group if abs(g['line']-height)<=max(2,height*.048)]
            sizes[height]=choose_size(bank,examples)
        # 글자 한 개만 주어졌을 때의 최적 후보도 따로 기록한다.
        single=[]
        for j,g in enumerate(sample):
            order=sorted(ranking,key=lambda row:row[3][j])
            best,second=order[:2] if len(order)>1 else (order[0],order[0])
            single.append(dict(box=g['box'],char=best[2][j],font=best[1].name,font_file=Path(best[1].face[0]).name,
                               distance=best[3][j],margin=second[3][j]-best[3][j]))
        found.append((bank,dict(name=bank.name,file=Path(bank.face[0]).name,index=bank.face[1],
            sample_count=len(sample),single=single,score=score,
            top=[(b.name,s) for s,b,_,_ in ranking[:4]],sizes=sizes)))
    for line in lines:
        for g in line:
            group=int(len(found)>1 and g['d']>=cut)
            if g['w']<.29*g['line'] and g['h']>.87*g['line'] and len(found)>1:
                group=int(np.median([v['d'] for v in line])>=cut)
            bank,meta=found[group]
            g['group']=group
            sz=meta['sizes']
            g['px']=sz[min(sz,key=lambda k:abs(k-g['line']))]
    return found

def read_page(path,banks,cache,complete,memo):
    lines=segment(path)
    if not lines: raise ValueError(f'{path}에서 글자를 찾지 못했습니다.')
    found=discover(lines,banks)
    used=[]
    for b,meta in found:
        if b.face not in complete:
            complete[b.face]=Bank(build((b.face,56,cache,True)),b.face)
        used.append(complete[b.face])
    text=[]
    output=[]
    for line in lines:
        chars=[]
        row=''
        prev=None
        top=min(g['box'][1] for g in line)
        for g in line:
            bank=used[g['group']]
            px=g['px']
            key=(bank.face,px,g['w'],g['h'],g['g'].tobytes())
            if key not in memo:
                memo[key]=decode(g,bank,px)
            c,d=memo[key]
            if c=='.' and g['box'][1]-top<.59*g['line']: c='·'
            gap=g['box'][0]-prev if prev is not None else 0
            if gap>.425*px:row+=' '
            row+=c
            prev=g['box'][2]
            chars.append(dict(box=g['box'],c=c,d=d,group=g['group'],px=px))
        text.append(row)
        output.append(chars)
    return dict(image=path.name,groups=[m for _,m in found],text='\n'.join(text),lines=output)

def main():
    ap=argparse.ArgumentParser(description='밝은 바탕에 인쇄된 가로쓰기 한글 PNG를 판독합니다.')
    ap.add_argument('images',type=Path,nargs='+',help='이미지 파일들 또는 PNG 폴더')
    ap.add_argument('--fonts',type=Path,default=FONTS)
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--cache',type=Path,default=Path('font_cache'))
    ap.add_argument('--glyph',action='store_true',help='글자 하나의 글꼴·문자 동시 추정')
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    banks=make_library(args.fonts,args.cache)
    print(f'글꼴 {len(banks)}종, 초기 색인 {time.perf_counter()-start:.1f}초',flush=True)
    inputs=[f for p in args.images for f in (sorted(p.glob('*.png')) if p.is_dir() else [p])]
    complete,memo={},{}
    for path in inputs:
        t=time.perf_counter()
        if args.glyph:
            g=ImageOps.invert(Image.open(path).convert('L'))
            b=g.point(CUT).getbbox()
            if not b: raise ValueError('빈 이미지입니다.')
            g=g.crop(b)
            ranks,_=probe(banks,[dict(q=feature(g))])
            for d,font,c,_ in ranks[:5]:print(c,font.name,round(d,4))
            continue
        result=read_page(path,banks,args.cache,complete,memo)
        result['seconds']=round(time.perf_counter()-t,3)
        result['font_count']=len(banks)
        (args.out/(path.stem+'.json')).write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
        (args.out/(path.stem+'.txt')).write_text(result['text']+'\n',encoding='utf8')
        print(path.name,result['seconds'],'초',[(m['name'],m['sizes']) for m in result['groups']],flush=True)

if __name__=='__main__':main()

