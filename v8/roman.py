"""Standalone English and number recognition from scan projections and printed glyph statistics."""
from roman_index import *
from romanprep import prepare,runs
from scanocr import bounds,scale_lines
import re,math
from collections import Counter
N=len(CH)
DIG=CH[52:62]
A=np.array(list(CH))
def pitch(groups):
    if not groups:return 0
    height=np.median([g[-1] for g in groups])
    data=[]
    for y,b,raw,H in groups:
        centers=[(x+r)*.5 for x,s,r,t in raw if (r-x)<height*1.11 and t-s>height*.40]
        data.extend([z for z in np.diff(centers) if height*.31<z<height*6])
    if len(data)<20:return 0
    p=np.arange(.49*height,1.13*height,.05)
    sc=np.cos(2*np.pi*np.array(data)[None,:]/p[:,None]).mean(1)
    return float(p[sc.argmax()]) if sc.max()>.713 else 0.
def lattice(mask,group,p):
    y,b,boxes,H=group
    if p:H=p*1.31
    raw=[]
    for x,s,r,t in boxes:
        if r-x<=.13*H and (t-s>.43*H or t-s<.23*H) and p and r-x<.20*p:continue
        raw.append((x,s,r,t))
    if not raw:return []
    tokens=[]
    gap=p*.69 if p else .37*H
    for bb in raw:
        if not tokens or bb[0]-tokens[-1][-1][2]>gap:tokens.append([])
        tokens[-1].append(bb)
    out=[]
    for token in tokens:
        start=token[0][0];end=token[-1][2]
        width=end-start
        patch=mask[y:b,start:end]
        col=patch.sum(0)
        join=(patch[:,1:]&patch[:,:-1]).sum(0)
        seam=np.r_[0,join+.11*(col[1:]+col[:-1]),0]
        if p:
            n=max(1,round((width+.125*p)/p))
            # The ink can start/end at the center of a fixed-pitch punctuation cell.
            if len(token)>1:
                left,right=token[0],token[-1]
                q1=min(.46,(p-(left[2]-left[0]))/(2*p)) if left[2]-left[0]<p else 0.
                q2=min(.46,(p-(right[2]-right[0]))/(2*p)) if right[2]-right[0]<p else 0.
                n=max(1,round(width/p+q1+q2))
            else:q1=q2=0
            edges=[0]
            for j in range(1,n):
                u=j*p+(width-p*n)*.5+p*(q2-q1)*.5
                window=np.arange(max(edges[-1]+2,round(u-p*.24)),min(width-1,round(u+p*.24)+1))
                if not len(window):continue
                i=window[np.argmin(seam[window]+.43*(window-u)**2)]
                edges.append(int(i))
            edges.append(width)
        else:
            edges=[0,width]
            for j,(x,s,r,t) in enumerate(token):
                if j:edges.append((x+token[j-1][2])//2-start)
                if r-x<.57*H or t-s<.41*H:continue
                l=x-start;rr=r-start
                d=max(2,round(.14*H))
                for z in range(l+d,rr-d+1):
                    v=seam[z]
                    if v>.34*H:continue
                    if v<=min(seam[z-d+1:z+d]) and v<seam[z-1]:
                        edges.append(z)
                if r-x>H*.89:
                    for u in range(2,max(3,round((r-x)/(.40*H))+1)):
                        for k in range(1,u):
                            xx=l+(r-x)*k/u
                            L=max(l+d,round(xx-H*.14));R=min(rr-d,round(xx+H*.14))
                            if R>=L:
                                z=L+int(np.argmin(seam[L:R+1]+.14*(np.arange(L,R+1)-xx)**2))
                                if min(abs(z-vv) for vv in edges)>=.14*H:edges.append(z)
            edges=sorted(set(edges))
        options=[]
        for i,L in enumerate(edges[:-1]):
            for j in range(i+1,min(len(edges),i+(2 if p else 8))):
                R=edges[j]
                if not p and j>i+1 and R-L>H*1.66:break
                box=bounds(mask,y,b,start+L,start+R)
                if box is None:continue
                x,s,r,t=box
                if not p and j>i+1 and r-x>1.33*H and t-s>.27*H:break
                if p and t-s>1.35*H:
                    rows=patch[:,L:R].sum(1)
                    ac=np.flatnonzero(rows>max(2,(R-L)*.2))
                    if len(ac)>2:box=(x,y+int(ac.min()),r,y+int(ac.max())+1)
                options.append((i,j,box,float(seam[L]/H),j-i-1))
        if options:out.append((len(edges)-1,options))
    return out
class Index:
    def __init__(self):
        with np.load(OUT/'latin.npz') as z:
            assert str(z['alphabet'])==CH
            for key in ['center','W','Y','Z','ridge']:setattr(self,key,z[key])
    def predict(self,tiles):
        out=[]
        for k in range(0,len(tiles),768):
            f=desc(np.asarray(tiles[k:k+768]))-self.center
            u=unit(f@self.W)
            cosine=u@self.Y.T
            fnt=(u@self.Z.T).reshape(len(f),-1,N)
            s=.35*cosine+.49*fnt.max(1)+.16*(f@self.ridge)
            out.append(s)
        return np.vstack(out)
def parse(index,raw,mono=None,allowed=None):
    ink,mask,bands=raw
    groups=scale_lines(mask,bands)
    p=pitch(groups) if mono is None else mono
    rows=[];tiles=[]
    for li,group in enumerate(groups):
        y,b,boxes,H=group
        if allowed is not None and li not in allowed:rows.append(None);continue
        tokens=lattice(mask,group,p);spans=[]
        for n,parts in tokens:
            props=[]
            for i,j,box,cut,extra in parts:
                x,s,r,t=box
                pic=ink[s:t,x:r]
                props.append((i,j,box,cut,extra,len(tiles)))
                tiles.append(cv2.resize(pic,(18,18),interpolation=cv2.INTER_LINEAR))
            spans.append((n,props))
        rows.append((group,spans))
    sim=index.predict(tiles) if tiles else np.empty((0,N),'f')
    return p,rows,sim

