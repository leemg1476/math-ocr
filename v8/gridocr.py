"""Joint table and numerical recognition. The core interface is Grid.page(gray)."""
from region import Region, is_kr
from joint import *
from rapidfuzz.distance import Levenshtein as LE
from collections import defaultdict

def align(left,right):
    # Optimal alignment, with explicit charges for missing and spurious rows.
    n,m=len(left),len(right)
    d=np.zeros((n+1,m+1));back=np.zeros_like(d,dtype=np.uint8)
    def fee(s):return .57 if len(s)>3 else .28
    a=[s.replace(' ','')for s in left];b=[s.replace(' ','')for s in right]
    for i in range(1,n+1):
        d[i,0]=d[i-1,0]+fee(a[i-1]);back[i,0]=1
    for j in range(1,m+1):
        d[0,j]=d[0,j-1]+fee(b[j-1]);back[0,j]=2
    for i,s in enumerate(a,1):
        for j,t in enumerate(b,1):
            match=LE.normalized_distance(s,t)
            if is_kr.search(s):match=min(.74,match)
            vals=(d[i-1,j-1]+.88*match,d[i-1,j]+fee(s),d[i,j-1]+fee(t))
            d[i,j]=min(vals);back[i,j]=vals.index(d[i,j])
    result=[]
    while n or m:
        op=back[n,m]
        i=n-1 if op!=2 else None;j=m-1 if op!=1 else None
        result.append((i,j))
        if i is not None:n-=1
        if j is not None:m-=1
    return result[::-1]
def nd(s):return sum(c.isdigit()for c in s)
def fixsym(s):
    s=re.sub(r'(?<=\d)\s+~\s+(?=\d)',' - ',s)
    s=re.sub(r'(?<=\d)\.\(', ' (',s)
    s=re.sub(r'(?<=\d)\(\)(?=$| )','0',s)
    s=re.sub(r'(?<=\d)\s+(?=,\d{3})','',s)
    return s
def values(l,rules):
    # Suppress rule remnants along a cell boundary.
    out=[]
    for o in l.best():
        if not o.s:continue
        w=o.r-o.x
        if o.geom and len(o.s)<=2:
            top=min(b[1]for b in o.geom);bottom=max(b[3]for b in o.geom)
            if not o.digits() and o.s not in '±+%()><' and w<l.H*.61 and bottom-top<.31*l.H and o.s!='-':continue
            if o.x<=l.H*1.2 and w<l.H*.33:continue
            if not nd(o.s) and any(t and y<=bottom and y+h>=top and abs(x-o.r)<l.H*.6 for x,y,a,h,t in rules) and w<.45*l.H:continue
            if o.s=='-' and w<.51*l.H and bottom-top<.15*l.H:continue
        out.append(o)
    return out
def context(ls,rules):
    words=[]
    for l in ls:
        choices=values(l,rules)
        q=[o.s for o in choices]
        words.append(fixsym(' '.join(q)))
    # Numeric grouping and decimal structure repeated across neighboring rows.
    for i,txt in enumerate(words):
        near=' '.join(words[max(0,i-4):i]+words[i+1:i+5])
        if len(re.findall(r'\b\d+,\d{3}\b',near))>=2:
            txt=re.sub(r'\b(\d+)\. ?(\d{3})(?!\d)',r'\1,\2',txt)
            txt=re.sub(r'\b(\d+), +(\d{3})(?!\d)',r'\1,\2',txt)
        if near.count('±')>=2:
            txt=re.sub(r'(?<=\d)( *)[+t*]( *)(?=\d)',r'\1±\2',txt)
        words[i]=txt
    return words
def numeric_fields_in_line(s):
    return re.findall(r'[+±\-]?\d+(?:[.,:/~±]\d+)*(?:%)?',s)

def inline(old,l,a):
    # Use the original glyph choices on letter-number boundaries. Refine the
    # adjoining numeric span while retaining the syllables from the Korean path.
    spans=a[1][l.lo,l.hi][1]
    sim,num=a[2:4]
    anchors=[]; rawseq=[]; numseq=[]
    for span in spans:
        path=choose(span,sim,l.H,0,l.lo,l.hi)
        if not path:continue
        ids=[k for _,k in path]
        raw=''.join(A[sim[ids].argmax(1)])
        digits=''.join(C[j]for j in num[ids].argmax(1))
        rawseq.append(raw);numseq.append(digits)
        for z in re.finditer(r'\d{1,3}(?:,\d{3})+(?:~\d+,\d{3})?',raw):
            anchors.append(z[0])
        for z in re.finditer(r'\d+\.\d+±\d+\.\d',digits):
            if max(num[ids[z.start()+z[0].index('±')]])>.22:anchors.append(z[0])
        if re.search(r'[./][a-zA-Z]{1,4}3',raw) and '³' not in old:
            mm=re.search(r'(/[a-zA-Z]{1,4})3',raw)
            if mm and (path[mm.end()-1][0][3]-path[mm.end()-1][0][1])<.77*l.H:
                k=old.find(mm[1]+'3')
                if k>=0:old=old[:k]+mm[1]+'³'+old[k+len(mm[1])+1:]
        for z in re.finditer(r'\d+(?:\.\d+)?%',raw):
            if '.' in z[0]:
                old=old.replace(z[0].replace('.',''),z[0])
                old=re.sub(re.escape(z[0][:-1])+r'[^0-9(% ](?=\))',z[0],old)
    for raw,ds in zip(rawseq,numseq):
        matched=re.fullmatch(r'([A-Z])[_-](\d{2,})',raw)
        if matched:
            prefix,z=matched.groups()
            old=re.sub(r'\b'+prefix+r'-[A-Z0-9]{'+str(len(z))+r'}\b',prefix+'-'+z,old)
        if re.fullmatch(r'\[\d+\]',raw)and '[' in old and ']' not in old:
            old=re.sub(r'\[\d+(?=[., ]|$)',raw,old)
        if re.match(r'^[lI0-9]+~[lI0-9]+',raw):
            a0=re.match(r'^[lI0-9]+~[lI0-9]+',raw)[0].replace('l','1').replace('I','1')
            old=old.replace(a0.replace('~','-'),a0)
        for unit in re.finditer(r'(\d+,\d{3})/([A-Za-z]{1,4})3',raw):
            old=re.sub(re.escape(unit[1].replace(',','.'))+r'/[A-Za-z.,/3³]{1,8}',unit[1]+'/'+unit[2]+'³',old)
    for i,(x,y) in enumerate(zip(rawseq,rawseq[1:])):
        if x.isdigit() and re.fullmatch(r'[0-9]%[,\.]?',y):
            old=old.replace(x+y[:2],x+'.'+y[:2])
    # The plus-minus character may be interpreted as a letter at small scale.
    pm=re.findall(r'±\d+\.\d+', ''.join(numseq))
    if pm and not is_kr.search(old):
        units=list(re.finditer(r'[(*+±I][A-Za-z0-9]+\.[a-zA-Z0-9]+(?=-[a-zA-Z])',old))
        if len(units)==len(pm):
            for z,v in reversed(list(zip(units,pm))):
                old=old[:z.start()]+('(' if z[0][0]=='('else '')+v+old[z.end():]
    for a0 in anchors:
        if a0 in old:continue
        if '±' in a0:
            x,y=a0.split('±')
            j=old.find(x);k=old.find(y,j+len(x))
            if j>=0 and k>=j+len(x)and k-j-len(x)<=2:old=old[:j]+a0+old[k+len(y):]
        else:
            if a0.replace(',','.')in old:old=old.replace(a0.replace(',','.'),a0)
            elif '~' in a0:
                p=old.find('~'+a0.split('~')[1].replace(',','.'))
                if p<0:p=old.find('~'+a0.split('~')[1])
                if p>0:
                    j=old.rfind(' ',0,p)+1
                    if old[j].isdigit()and p-j<=8:old=old[:j]+a0+old[p+1+len(a0.split('~')[1]):]
    return old

def combine_text(old,new,l,a,grid,mono):
    if not new:return old
    if '±' in new or re.search(r'[A-Z]-[A-Z]{2,}',old):old=inline(old,l,a)
    if is_kr.search(old):
        old=inline(old,l,a)
        # Numeric tails of Korean table rows, using both boundaries.
        z=re.search(r'(?: (?:\d+\.\d+|-)){3,}$',new)
        if z:
            k=z[0].count(' ')
            if len(old.split())>k:
                head,tail=old.rsplit(' ',k)[0],' '.join(old.rsplit(' ',k)[1:])
                if not is_kr.search(tail) and re.fullmatch(r'[\d .\-n]+',tail) and len(tail.replace(' ',''))<=len(z[0])+1:old=head+z[0]
        old=re.sub(r'(\d+\.\d+):(\d)(?=[가-힣])',r'\1 : \2',old)
        if re.search(r'\d+:\d+~\d+:\d+',old):old=re.sub(r'(\d+):(\d+)',r'\1 : \2',old)
        return old
    if grid:
        return new
    if '±' in new and nd(new)>=3 and is_kr.search(new) is None:
        f=lambda s:re.search(r'[+±(\d][0-9,. ±+%()\-]+$',s)
        a1,b1=f(old),f(new)
        if b1 and b1[0].count('±')>=1 and nd(b1[0])>=max(3,nd(old)-2) and (a1 or len(new.split())==len(old.split())):
            if a1 and a1.start()<=b1.start()+2 and not re.search('[A-Za-z]',old[a1.start():]):return old[:a1.start()]+b1[0]
            if not a1 or len(new.split())==len(old.split()):
                pre=new[:b1.start()].split()
                if len(pre)<=3:return ' '.join(old.split()[:len(pre)]+[b1[0]])
    if mono and '±' not in new:
        if re.search(r'\d>[0-9]{2}\b',old) and old.count(':')>=1:old=re.sub(r'(?<=\d)>(?=\d{2}\b)',':',old)
        # Retain the fixed-pitch spelling but restore clearly visible leading signs.
        q=old.split();z=new.split()
        if len(q)==len(z) and nd(new)>=4:
            for i,(x,y)in enumerate(zip(q,z)):
                if re.fullmatch(r'[+±-](?:\d+)?\.\d+',y) and not x.startswith(y[0]) and (x.endswith(y[1:]) or x.lstrip('t+-*').replace(',','.')==y[1:]):q[i]=y
            old=' '.join(q)
        return old
    if re.search(r'\d{1,3}(?:,\d{3})',new) and re.search(r'\d [,]?\d|[.,] \d',old) and nd(new)>=nd(old) and not re.search('[A-Za-z]',new):return new
    if re.fullmatch(r'[<>≤≥]\d+ .*',new)and nd(new)>nd(old) and nd(new)>=4:return new
    if nd(new)<1:return old
    if re.search(r'\d\s*<\d+\s*\.\s*\]',old) and re.search(r'\(\d+\.\d+\)',new):
        return new
    # Resolve conflicts at the word level so names and labels are undisturbed.
    o=old.split();s=new.split()
    if mono and (len(o)!=len(s) or len(numeric_fields_in_line(old))<=1 and '±'not in new):
        return old
    if nd(new)<nd(old)*.74 and '±'not in new:return old
    if len(o)==len(s):
        for i,(p,q)in enumerate(zip(o,s)):
            if p==q:continue
            if q=='±'and i>0 and i+1<len(s)and nd(s[i-1]) and nd(s[i+1]):o[i]=q;continue
            if q=='-' and p=='~' and i and i+1<len(s):o[i]='-';continue
            if not nd(q) or re.search('[a-zA-Z]',q):continue
            if nd(p)>0 and p.count('(')!=q.count('(') and len(p)<=2:continue
            if p.endswith((':','~','%')) and q[-1]!=p[-1]:continue
            if re.search(r'[a-zA-Z]{2,}',p)and not any(c in q for c in '.,±:')and nd(new)<4:continue
            if re.fullmatch(r'[\d.,:)(/~%±<>+\-]+',p):
                if p.replace('.',',')==q.replace('.',','):
                    if re.search(r'\d,\d{3}(?!\d)',q):o[i]=q
                    continue
                if re.fullmatch(r'\d+',p)and re.fullmatch(r'\d+',q):continue
                if re.fullmatch(r'[-+]?\d+(\.\d+)?',p)and re.fullmatch(r'[-+]?\d+(\.\d+)?',q)and '.' in p:continue
                if re.fullmatch(r'[\d:]+\.\d+\*?',p)and ':'in p:continue
                if nd(q)<nd(p)-1:continue
            if q[0].isdigit() and p.startswith(('-','+','±')):continue
            if re.fullmatch(r'\d+,\d{3}\(?',q)and len(p)==len(q) and p[0]==q[0] and p[-3:]==q[-3:]:
                o[i]=q
                continue
            if nd(q)>=nd(p) or '±'in q:
                if len(p)==len(q)==1 and p.isalpha():continue
                o[i]=q
        return ' '.join(o)
    if nd(new)>=4 and nd(new)>=nd(old) and sum(c.isalpha()for c in new)<=2 and len(s)>=3 and ('±'in new or nd(new)>nd(old)or re.search(r'\d[,]\d{3}',new)):
        return new
    return old

def restore(old,a,voc,meta):
    raw=old.splitlines()
    levels,groups,sim,num,(ink,mask,rules,H,angle)=a
    ls=solve(a,alternatives(a,voc))
    if not ls:return old
    words=context(ls,rules)
    vertical=[(x,y,w,h)for x,y,w,h,t in rules if t and h>=3*H and x>5]
    def ruled(l):
        return sum(y-2<=.5*(l.lo+l.hi)<=y+h+2 for x,y,w,h in vertical)>=3
    mono='pitch'in meta or 'block_pitch'in meta
    isgrid=lambda l:ruled(l)and l.H>11
    gridrows=[isgrid(l) and (not mono or '±' in s or abs(l.H/max(1,meta.get('pitch',0))-1.45)<.105 and (s.count('.')>=3 and ':'not in s or nd(s)<6)) for l,s in zip(ls,words)]
    if mono and not any('±' in s and nd(s)>=4 for s in words):gridrows=[False]*len(ls)
    mapping=align(raw,words)
    result=[]
    changes=0
    for k,(i,j) in enumerate(mapping):
        if j is None:
            if len(raw[i])<=3 and any(t is not None and gridrows[t] for _,t in mapping[max(0,k-2):k+3]):continue
            result.append(raw[i]);continue
        s=words[j]
        if i is None:
            if gridrows[j]and (nd(s)>2 or len(s)>5):result.append(s)
            continue
        z=combine_text(raw[i],s,ls[j],a,gridrows[j],mono)
        if z!=raw[i]:changes+=1
        if z:result.append(z)
    meta.update(grid_rows=sum(gridrows),lines=len(ls),alternatives=len(groups),changed=changes,angle=round(angle,2))
    return '\n'.join(result)
def margins(gray):
    # Discard isolated scan shadows only beyond a long, unprinted vertical gutter.
    h,w=gray.shape
    if h<700 or w<750:return gray
    out=gray.copy()
    for img in (out,out[:,::-1]):
        m=(img[:,:int(w*.18)]<145)
        v=m.sum(0)
        high=np.flatnonzero(v[:int(w*.06)]>.075*h)
        if len(high)<3:continue
        for L,R in runs(v<.006*h):
            if L>high.min()and R-L>.028*w and L<.08*w:
                img[:,:L]=255;break
    return out
class Grid(Region):
    def __init__(self,prior=True):
        super().__init__(prior=prior)
        self.nums=Numerals()
    def page(self,gray):
        gray=margins(gray)
        old=super().page(gray)
        if 'block_pitch' in self.info:return old
        if 'pitch'in self.info:
            # Clean single-pitch running text needs no second pass.
            if old.count(':')>len(old.splitlines())*.85 and self.info['pitch']>10 and not re.search(r'\d[>+][0-9]{2}',old):return old
            if old.count(':')>len(old.splitlines())*.8 and self.info['pitch']<10:
                old=re.sub(r'(?<=\d)>(?=\d{2}\b)',':',old)
            if len(old)>1200 and sum(c.isdigit() for c in old)<len(old)*.05:return old
        if nd(old)<6 or sum(len(is_kr.findall(x))for x in old.splitlines())>.28*len(old) and nd(old)<.09*len(old):return old
        a=make(self.index,self.nums,gray)
        return restore(old,a,self.vocab,self.info) if a is not None else old

