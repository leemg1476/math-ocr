"""Alternative segment paths and a local table model. No input metadata is used."""
from dataclasses import dataclass,field
import re,math
from collections import Counter
import cv2, numpy as np
from digits import C, Numerals
from roman import A, CH, pitch, lattice
from readlatin import choose,token_decode
from tableprep import project,bands,outlines
from scanocr import runs
from roman import Index

@dataclass
class Option:
    s:str
    q:float
    x:int
    r:int
    geom:list=field(default_factory=list)
    label:str='latin'
    align:float=0
    def digits(self):return sum(c.isdigit() for c in self.s)
    def form(self):return re.sub(r'\d+','#',self.s)
    def anchors(self):
        yield 'R',self.r
        yield 'L',self.x
        yield 'C',(self.r+self.x)*.5
        for c,(x,y,r,b) in zip(self.s,self.geom):
            if c in '.,:±':yield c,(x+r)*.5
@dataclass
class Line:
    lo:int
    hi:int
    H:float
    cells:list
    Q:float=0
    def best(self):
        return [max(c,key=lambda o:o.q+o.align)for c in self.cells]
    def line(self):return ' '.join(o.s for o in self.best() if o.s)
    def nd(self):return sum(c.isdigit() for c in self.line())

MAPPING=[CH.index(c) if c in CH else 0 for c in C]
BOTH=np.array([c in CH for c in C])[None,:]
def make(index,nums,gray):
    info=project(gray)
    if not info:return None
    ink,m,rules,H,angle=info
    levels=bands(m,H)
    gg=outlines(m,levels)
    selected={}
    im=[]
    for g in gg:
        y,b,boxes,h=g
        if h>H*1.85:continue
        if h<H*.44:continue
        # Reject dense rows of square syllables except for numbers within a text line.
        small=sum(r-x<.79*h for x,s,r,t in boxes)
        if len(boxes)>11 and small<.29*len(boxes):continue
        if len(boxes)>180:continue
        props=[]
        for n,parts in lattice(m,g,0):
            opts=[]
            if n>76:continue
            for i,j,box,cut,skip in parts:
                x,s,r,t=box
                tile=cv2.resize(ink[s:t,x:r],(18,18),interpolation=cv2.INTER_LINEAR)
                opts.append((i,j,box,cut,skip,len(im)))
                im.append(tile)
            props.append((n,opts))
        selected[y,b]=g,props
    if not im:return None
    sim=index.predict(im)
    z=nums.compare(im)
    comb=np.where(BOTH,.63*z+.37*sim[:,MAPPING],z-.012)
    for v,d,f in [('Oo',0,.018),('Il]',1,.032),('hL',4,.125),('T',7,.085),('k',4,.11)]:
        comb[:,d]=np.maximum(comb[:,d],sim[:,[CH.index(c)for c in v]].max(1)-f)
    return levels,selected,sim,comb,info

def edgescore(bundle):
    levels,groups,sim,num,info=bundle
    # Add the digit baseline and aspect likelihoods to the template response.
    hw=np.zeros((len(num),4),'f')
    for (y,b),((_,_,raw,H),spans) in groups.items():
        ref=[t for x,s,r,t in raw if t-s>=.7*H]
        base=float(np.median(ref))if ref else b-2
        for n,opts in spans:
            for i,j,(x,s,r,t),cut,e,k in opts:
                hw[k]=(r-x,t-s,t-base,H)
    w,h,dy,H=hw.T
    h=h/H;w=w/H;dy=dy/H
    val=num.copy()
    val[:,:10]-=(.42*np.maximum(0,np.abs(h-.98)-.155)+.46*np.maximum(0,w-.806)+.10*np.abs(dy))[:,None]
    val[:,:10]-=(.22*np.maximum(0,.32-w))[:,None]
    def special(c,desired_h,desired_w,tol_h,tol_w,base=None):
        j=C.index(c)
        val[:,j]-=.48*np.maximum(0,np.abs(h-desired_h)-tol_h)+.42*np.maximum(0,np.abs(w-desired_w)-tol_w)
        if base!=None:val[:,j]-=.23*np.maximum(0,np.abs(dy-base)-.15)
    for c in '()':special(c,1.16,.32,.23,.14)
    special('.',.19,.18,.10,.1,0)
    special(',',.4,.22,.13,.1,.12)
    special('-',.10,.70,.08,.32,-.35)
    special(':',.70,.20,.18,.10)
    special('~',.25,.8,.13,.23)
    special('±',.86,.78,.18,.24)
    special('+',.72,.72,.20,.23)
    for c in '<>≤≥':special(c,.83,.66,.26,.16)
    special('%',.96,1.02,.18,.35)
    special('/',1.,.43,.20,.21)
    special('=',.40,.8,.17,.2)
    # Periods and low commas have almost no gradient. Use their bounding box and ink center.
    for c,q in [('.',(h<.33)&(w<.38)&(dy>-.16)),(',',(h>=.30)&(h<.58)&(w<.35)&(dy>.045)),('-', (w>.36)&(h<.18)&(dy<-.12))]:
        val[q,C.index(c)]=np.maximum(.65,val[q,C.index(c)])
    val[((h>.60)&(w>.50)),C.index('±')]+=.022
    sl=val.argmax(1)
    return sl,val.max(1),sim.max(1),val

def numeric(span,score,H):
    labels,high,generic,full=score
    n,props=span
    D=[(-1e4,[])]*(n+1);D[0]=(0,[])
    for i,j,box,cut,extra,k in props:
        x,s,r,t=box;w=(r-x)/H;h=(t-s)/H
        z=high[k];c=C[labels[k]]
        penalty=.86*cut+.002*extra+(.02 if cut>.08 else 0)
        if h>.53 and w<.16:penalty+=.11
        if c in '()<>≤≥' and i and j!=n:penalty+=.106
        if c in '.-:~' and h>.55 and c!=':':penalty+=.21
        if c.isdigit() and h<.54:penalty+=.36
        gain=D[i][0]+(z-.393-penalty)*(.63+.52*w)
        if gain>D[j][0]:D[j]=(gain,D[i][1]+[(box,k,c)])
    a=D[n][1]
    if not a:return None
    s=''.join(c for b,k,c in a)
    ids=[k for b,k,c in a]
    boxes=[b for b,k,c in a]
    if not any(c.isdigit()for c in s)and s not in ('+','±','-','~','(',')','%','<','>','≤','≥',':','=',',','.','/','(%)'):return None
    if not re.fullmatch(r"[()<>≤≥=+\-±.,~%:/]*\d*([,.:±~+/\-(]\d+)*[%()<>≤≥.,:]*",s):return None
    if any(c.isdigit() and b[3]-b[1]<.48*H for b,k,c in a):return None
    q=np.mean([high[k]-.68*generic[k] for k in ids])-.132
    q-=.09*sum(generic[k]-high[k]>.23 for k in ids)/len(a)
    if any(c.isdigit()for c in s):
        if len(s)>=3 and sum(c.isdigit()for c in s)>=len(s)*.6:q+=.024
        if sum(c.isdigit() for c in s)<len(s)*.42:q-=.048
    if re.search('[.][.]|[,][,]|[-+±:~]{2}',s):q-=.13
    return Option(s,float(q),boxes[0][0],boxes[-1][2],boxes,'num')

def alternatives(bundle,voc):
    levels,groups,sim,num,info=bundle
    scores=edgescore(bundle)
    lines={}
    for (y,b),((_,_,raw,H),spans) in groups.items():
        cells=[]
        for span in spans:
            path=choose(span,sim,H,0,y,b)
            if not path:continue
            text=token_decode(path,sim,H,0,voc,y,b)
            boxes,k=zip(*path)
            start=Option(text,0,boxes[0][0],boxes[-1][2],list(boxes))
            alt=numeric(span,scores,H)
            cell=[start]
            if alt:
                if text==alt.s:alt.q=max(alt.q,.021)
                if sum(c.isalpha()for c in text)>=2:alt.q-=.06
                if text.isdigit():alt.q-=.01
                cell.append(alt)
                if re.fullmatch(r'\d+[.,]\d{3}[(]?',alt.s):
                    j=max(alt.s.find(','),alt.s.find('.'))
                    sep=alt.geom[j]
                    gap=(sep[3]-sep[1])/H
                    target=',' if gap>=.31 else '.'
                    if alt.s[j]!=target:
                        cell.append(Option(alt.s[:j]+target+alt.s[j+1:],alt.q+.024,alt.x,alt.r,alt.geom,'num'))
            cells.append(cell)
        lines[y,b]=Line(y,b,H,cells)
    return lines


def unify(l):
    # Construct edges joining adjacent fragments. The lattice also retains a split option.
    edges=[]
    for i,cell in enumerate(l.cells):
        edges.append([(i+1,c)for c in cell])
        active=[o for o in cell if o.label=='num' and o.q>-.1]
        for j in range(i+1,min(i+4,len(l.cells))):
            if not active:break
            more=[]
            for a in active:
                for o in l.cells[j]:
                    if o.label!='num' or o.q<-.12:continue
                    gap=(o.x-a.r)/l.H
                    if gap>.76:continue
                    s,t=a.s,o.s
                    same=(s[-1] in ',.:' and t[0].isdigit() or s[-1].isdigit() and t[0] in ',.')
                    narrow=(s[-1].isdigit() and t[0].isdigit() and (s[-1]=='1' or t[0]=='1') and gap<.53)
                    if not (same or narrow or s[-1].isdigit() and t==')' and gap<.52):continue
                    gain=(.118 if same else .062)-.32*max(0,gap-.43)
                    if s==':' or s.endswith(':')and not s[:-1].isdigit():continue
                    if s.endswith(':')and gap>.35:continue
                    b=Option(s+t,a.q+o.q+gain,a.x,o.r,a.geom+o.geom,'num')
                    more.append(b);edges[i].append((j+1,b))
            active=more
    return edges

def columns(lines,chosen):
    idx={}
    for key in chosen:
        l=lines[key]
        for o in l.best():
            if not o.digits() or len(o.s)>18:continue
            shape=o.form()
            for anchor,x in o.anchors():
                idx.setdefault((anchor,round(x/6)),[]).append((x,l,shape))
    return idx

def optimize(l,edges,idx,H,rules):
    # Compare local character paths under the current column assignments.
    dp=[(-1e5,[])]*(len(edges)+1);dp[0]=(0.,[])
    for i,ex in enumerate(edges):
        for j,o in ex:
            reward=o.q
            if o.digits() and idx:
                strength=0;fit=0
                for tag,x in o.anchors():
                    binid=round(x/6)
                    votes=0.
                    for u in range(binid-1,binid+2):
                        for xx,ll,form in idx.get((tag,u),()):
                            if ll is l or abs(ll.lo-l.lo)>H*14 or abs(xx-x)>.36*l.H:continue
                            weight=1-abs(xx-x)/(.43*l.H)
                            votes+=weight*(1. if o.form()==form else .18)
                    strength=max(strength,min(1.,votes*.55))
                    if tag in '±.,:':fit=max(fit,min(1.,votes*.7))
                reward+=.065*strength+.095*fit
                if o.label=='num' and re.fullmatch('[0-9,.±:+~-]+',o.s):reward+=.024*strength
            if o.label=='num':
                if o.s in '±+' and i>0 and j<len(edges)and l.cells[i-1][0].digits()and l.cells[j][0].digits():reward+=.09
                if o.s in ('.',',','-')and o.r-o.x<.26*l.H:reward-=.15
                for x,y,w,h,vert in rules:
                    if vert and o.x<x<o.r and y<l.hi and y+h>l.lo:reward-=.33
            if reward+dp[i][0]>dp[j][0]:
                dp[j]=(reward+dp[i][0],dp[i][1]+[o])
    score,path=dp[-1]
    # Joint row cost penalizes implausible cap height and rewards agreement among read cells.
    q=(score+.03*min(10,len(path))-.035)*min(1.,H/l.H)-.55*abs(math.log(l.H/H))
    if l.hi-l.lo>2*H:q-=.16
    return q,path

def solve(bundle,lines):
    levels,_,_,_,(ink,m,rules,H,angle)=bundle
    graph={k:unify(l) for k,l in lines.items()}
    orig={k:l.cells for k,l in lines.items()}
    chosen=[a[0]for a in levels if a[0] in lines]
    for it in range(3):
        idx={} if not it else columns(lines,chosen)
        chosen=[]
        for key,l in lines.items():
            l.cells=orig[key]
            q,path=optimize(l,graph[key],idx,H,rules)
            l.Q=q
            l.cells=[[p]for p in path]
        for paths in levels:
            whole=paths[0]
            kids=[k for k in paths[1:] if k in lines]
            if not kids and whole not in lines:continue
            if whole not in lines or (len(kids)>=2 and sum(lines[k].Q for k in kids)-.12*(len(kids)-1)>lines[whole].Q):
                chosen.extend(kids)
            else:chosen.append(whole)
    return [lines[k] for k in chosen]

