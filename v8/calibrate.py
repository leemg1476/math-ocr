"""Alternative v7.1 decoder. Stroke baselines and numerical layout are inferred on each input."""
from seven import *
from readlatin import line_data,token_decode,CH,ix,A
import cv2
from scanocr import runs
def clean(raw,p):
    ink,mask,bands=raw
    # Remove long horizontal strokes including underlining broken by sampling.
    keep=mask.copy()
    big=mask.astype('uint8')
    lines=cv2.morphologyEx(big,cv2.MORPH_OPEN,np.ones((1,max(30,round(p*2.9))),'uint8'))
    # Only erase near-flat rows. Preserve connected lines of type.
    for y in np.flatnonzero(lines.any(1)):
        for x,r in runs(lines[y]>0):
            if mask[y,x:r].mean()<.73:continue
            for t in range(y-1,y+2):
                if 0<=t<len(keep) and mask[t,x:r].mean()>.70:keep[t,x-2 if x>=2 else 0:r+2]=False
    # Split bands with multiple peaks, never split single-height descenders.
    bands2=[]
    for y,b,_ in bands:
        proj=keep[y:b].sum(1)
        points=[y,b]
        if b-y>p*3.35:
            f=max(4,round(.82*p))
            for j in range(f,b-y-f):
                if proj[j]!=min(proj[j-2:j+3]):continue
                if proj[j]>.46*min(max(proj[j-f:j]),max(proj[j:j+f])):continue
                z=j+y
                if z-points[-2]>1.28*p and b-z>1.28*p:points.insert(-1,z)
        for l,r in zip(points,points[1:]):
            xx=runs(keep[l:r].any(0))
            if xx and keep[l:r].any(1).sum()>.45*p:bands2.append((l,r,xx))
    return ink*cv2.dilate(keep.astype('uint8'),np.ones((3,3),'uint8')),keep,bands2

def field(path,sim,p):
    # For fixed-pitch data, the position of a separator is strong optical evidence.
    box,k=zip(*path)
    x,s,r,t=np.array(box).T
    S=sim[list(k)]
    h=(t-s)/p;w=(r-x)/p
    n=len(k)
    score=S[:,52:62].copy()
    label=A[S.argmax(1)]
    for v,d,f in [('oOQD',0,.034),('Il]',1,.023),('T',7,.047),('khL',4,.085),('>',5,.066),('B',8,.088),('Z',2,.085)]:
        score[:,d]=np.maximum(score[:,d],S[:,ix(v)].max(1)-f)
    z=score.argmax(1)
    strength=S.max(1)-score.max(1)
    a=[]
    for i,c in enumerate(label):
        if w[i]<.65 and .54<h[i]<1.18 and 0<i<n-1 and c in ":;=lI1>?!.":
            v=':'
        elif h[i]<.56 and w[i]<.58:v='.'
        elif h[i]<.43 and w[i]>.6 and not i:v='-'
        else:
            v=str(z[i])
            if c in '>5' and h[i]>.94:v='5'
        if not v.isdigit():strength[i]=0
        a.append(v)
    v=''.join(a)
    if label[-1]=='*' and h[-1]<1.05 or v.count(':')>=2 and h[-1]<.97 and w[-1]>.52 and label[-1] not in 'oO0':return None
    if n>=4 and v.count(':') and (n in (5,6,8,9)) and strength.mean()<.16:
        sep=[n-3]+([n-6] if n>=8 else [])
        for u in sep:
            if w[u]<.66 and h[u]>.46:a[u]=':'
        v=''.join(a)
    if n>=4 and re.fullmatch(r'[\-.]?\d{1,3}:\d\d(:\d\d)?(\.\d+)?',v) and strength.mean()<.13:
        return v.lstrip('.-') if v.count(':')==2 else v
    if n>=3 and re.fullmatch(r'-?\d+\.\d+',v) and strength.mean()<.09:return v
    return None

def fixed(parsed,voc):
    p,rows,sim=parsed
    result=[]
    for row in rows:
        y,b,H,paths=line_data(row,sim,p)
        tokens=[]
        for path in paths:
            box,k=zip(*path)
            x,s,r,t=np.array(box).T
            if np.max(t-s)<.65*p and len(path)>2:continue
            if len(k)==1 and (t[0]-s[0])<p*.43 and r[0]-x[0]<.61*p:continue
            value=field(path,sim,p) if len(path)>=3 else None
            if not value:value=token_decode(path,sim,H,p,voc,y,b)
            if not value:continue
            if len(path)==1 and value in '-~' and (r[0]-x[0])>.6*p and (t[0]-s[0])<.43*p:value='-'
            if len(path)==1 and value in ['L',']'] and (t[0]-s[0])>p*.88:value='1'
            if value:tokens.append((value,x[0],r[-1],np.mean(sim[list(k)].max(1))))
        timefields=[i for i,(v,x,r,c) in enumerate(tokens) if re.fullmatch(r'\d{1,3}:\d\d:\d\d',v)]
        if timefields and len(tokens)>2 and len(tokens)<10:
            j=timefields[-1]
            tokens=[a for i,a in enumerate(tokens) if not (i!=j and a[-1]<.36 and (i>j or (i>0 and a[1]-tokens[i-1][2]>2*p)))]
        if tokens:result.append(' '.join(v[0] for v in tokens))
    return '\n'.join(result)


def proportional(row,sim,voc):
    y,b,H,paths=line_data(row,sim,0)
    if not paths:return '',[]
    cand=[]
    for path in paths:
        box,k=zip(*path)
        x,s,r,t=np.array(box).T
        v=token_decode(path,sim,H,0,voc,y,b)
        if len(k)==1 and (r-x)[0]<H*.42 and (t-s)[0]>H*.67 and v in (']','I','l','!'):v='1'
        if len(k)==1 and (r-x)[0]>H*.53 and (t-s)[0]<H*.25 and v=='~':v='-'
        if v and cand and x[0]-cand[-1][2]<H*.55:
            prev=cand[-1][0]
            if (prev.isdigit() and v[0].isdigit() and (prev.endswith('1') or v[0]=='1') or prev.isdigit() and re.fullmatch(r'\.\d+\)?',v)):
                v=cand.pop()[0]+v
        if v:cand.append((v,x[0],r[-1],np.median(t)))
    v=' '.join(c[0] for c in cand)
    v=re.sub(r'(?<=\d)~ +(?=\d)','~',v)
    v=re.sub(r'(?<=[A-Z])[~\-]{2,}(?=[A-Z])','—',v)
    v=re.sub(r'(?<=[a-z]) \. (?=[A-Z])',' • ',v)
    if v.startswith('[') and v.endswith('J'):v=v[:-1]+']'
    v=re.sub(r'(?<![a-zA-Z])\[\)(?=[a-z])','D',v)
    return v,cand

class Plus(Seven):
    def page(self,gray):
        self.info={}
        raw=prepare(gray)
        groups=scale_lines(raw[1],raw[2])
        p=pitch(groups)
        if p:
            self.info={'pitch':round(p,3)}
            return fixed(parse(self.index,clean(raw,p),p),self.vocab)
        prev=Adaptive.page(self,gray)
        lines=prev.split('\n')
        if len(lines)!=len(groups) and is_kr.search(prev):return prev
        english=sum(len(is_kr.findall(s)) for s in lines)<.015*len(prev)
        if english:lines=['']*len(groups)
        selected={i for i,s in enumerate(lines) if len(is_kr.findall(s))<=1 or len(re.findall('[a-zA-Z0-9]',s))>=3 or re.search('[nN][가-힣]',s)}
        p,rows,sim=parse(self.index,raw,0,selected)
        details={}
        for i in selected:
            s,details[i]=proportional(rows[i],sim,self.vocab)
            if is_kr.search(lines[i]) and len(is_kr.findall(lines[i]))>1:
                # Preserve a letter shared with Hangul, but restore the narrow digit pair in a numeric unit.
                s0=lines[i]
                s0=re.sub(r'(?<=\d)%\*(?=\s|$)','%,',s0)
                s0=re.sub(r'(?<![a-zA-Z])[nN](?=[~-]\d)','11',s0)
                s0=re.sub(r'(?<=[A-Za-z])1(?=[a-z])','l',s0)
                lines[i]=s0
            lines[i]=combine(lines[i],s)
            if is_kr.search(lines[i]):
                lines[i]=re.sub(r'(?<=\d)%\*(?=\s|$)','%,',lines[i])
            if len(lines[i])>12 and len(re.sub('[~—_ .-]','',lines[i]))<.14*len(lines[i]):lines[i]=''
        # Two-line headers with raised central group name and vertically centered side labels.
        for i in sorted(selected):
            if i+1 not in details or len(details[i])<3 or not details[i+1] or is_kr.search(lines[i]+lines[i+1]):continue
            parts=details[i]
            H=groups[i][-1]
            mid=np.array([c[-1] for c in parts])
            if mid.max()-mid.min()<H*.65:continue
            first=[c for c in parts if c[-1]<mid.max()-H*.55]
            rest=[c for c in parts if c not in first]
            if not first or len(rest)<2 or not (rest[0][2]<first[0][1] and rest[-1][1]>first[-1][2]):continue
            if not all(rest[0][2]<c[1] and c[2]<rest[-1][1] for c in details[i+1]):continue
            lines[i]=' '.join(c[0] for c in first)
            lines[i+1]=' '.join(c[0] for c in sorted(rest+details[i+1],key=lambda c:c[1]))
        return '\n'.join(filter(None,lines))

