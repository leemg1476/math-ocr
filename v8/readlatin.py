from roman import *
from vocabulary import Vocab
def ix(s):return [CH.index(c) for c in s]
DIGI=ix('0123456789')
HEIGHT=np.array([1 if c in string.ascii_uppercase+string.digits+'bdfhijklt/()[]$' else .71 if c in string.ascii_lowercase else 0 for c in CH],'f')
WIDTH=np.array([.32 if c in "iljI1!()[]:;ftr'." else .94 if c in 'mMWw%@&' else .70 if c.isupper() else .56 for c in CH],'f')
def choose(span,sim,H,p,y,b):
    n,props=span
    d=[(-1e6,[])]*(n+1);d[0]=(0.,[])
    for i,j,(x,s,r,t),cut,extra,k in props:
        if p:
            d[j]=(0,d[i][1]+[((x,s,r,t),k)])
            continue
        w=(r-x)/H;h=(t-s)/H
        v=sim[k]
        c=CH[v.argmax()]
        val=float(v.max())
        penalty=.97*cut+.002*extra
        if c in "():;[]<>" and (i!=0 and j!=n or h<.89):penalty+=.153
        if cut>.085:penalty+=.039
        if h>.48 and h<1.48:
            asp=(r-x)/(t-s)
            if w<.15:penalty+=.15
            if w>.84 and c not in 'WwMm%':penalty+=.13
            if c in ".,'\"_-":penalty+=.22
            if w<.36 and c in '()[]:;Iil1/!':penalty+=.029
            if h>.92 and w>.73 and c in 'mnwM':penalty+=.02
        else:
            if w<.15 and h<.12:penalty+=.075
            if w>.31 and h<.22 and c in '._-"\'' :val=max(val,.57)
            if h<.47 and c.isalnum():penalty+=.16
            if h<.46 and (s-y)/H<.60 and (t-y)/H>.37 and w<.33:penalty+=.14
        # Pay a cost for each new glyph, allowing weak ligatures to separate.
        value=d[i][0]+(val-.425-penalty)*(.58+.52*w)
        if value>d[j][0]:d[j]=(value,d[i][1]+[((x,s,r,t),k)])
    return d[n][1]
def num_word(S,lab,h,w,p,center):
    # Greyscale digit evidence, decimal punctuation and closed numeric runs.
    scores=S[:,52:62].copy()
    for c,d,f in [('oO',0,.017),('Il]',1,.022),('T',7,.058),('kb',4,.125),('Z',2,.11),('sS',5,.105),('B',8,.13)]:
        scores[:,d]=np.maximum(scores[:,d],S[:,ix(c)].max(1)-f)
    if p:
        scores[:,4]=np.maximum(scores[:,4],S[:,ix('huL')].max(1)-.131)
    alt=scores.argmax(1)
    choices=[str(n) for n in alt]
    support=scores.max(1)-S.max(1)
    for i,c in enumerate(lab):
        if c in '+-/:.,~*%()[]<>' and (support[i]<-.095 or c in '()'):
            choices[i]=c;support[i]=0
        if c=='_' or h[i]<.34 and w[i]>.4:choices[i]='~' if c=='~' else '-';support[i]=0
        if h[i]<.46 and w[i]<.5:
            choices[i]=',' if h[i]>.39 and h[i]>1.46*w[i] else '.'
            support[i]=0
        if c in ':;' and w[i]<.53:choices[i]=':';support[i]=0
    z=''.join(choices)
    if not any(c.isdigit() for c in z):return None
    if sum(support)<-(.055*len(lab)+.036):return None
    if sum(c.isdigit() or c in 'oOTlI' for c in lab)==0:return None
    if not any(c.isdigit() for c in lab) and not any(c in ':.' for c in lab) and not (len(lab)<=2 and all(c in 'Il1oO]' for c in lab)):return None
    if '(' in z[1:] and not ('/' in z or any(c.isdigit() for c in lab)):return None
    if lab[-1]=='*':z=z[:-1]+'*'
    if len(z)>1 and not p and z.count('.')==1 and z[-1]=='.' and lab[-1]=='~':return None
    if z.endswith('.') and len(z)>2 and '.' in z[:-1]:z=z[:-1]+'*'
    return z
def token_decode(path,sim,cap,p,voc,y,b,allcaps=False,debug=False):
    boxes,ids=zip(*path)
    S=sim[list(ids)].copy()
    x,s,r,t=np.array(boxes).T
    h=(t-s)/cap;w=(r-x)/cap
    center=(s+t)*.5-y
    lab=A[S.argmax(1)]
    for i,c in enumerate(lab):
        if h[i]<.48 and w[i]>.39:
            if w[i]>1.20:lab[i]='—'
            elif c in ['~','='] or w[i]>.65 and not p and h[i]>.14 and c!='-':lab[i]='~' if c!='=' else '='
            else:lab[i]='-'
        elif h[i]<.43 and w[i]<.48 and c not in '*':
            lab[i]="'" if center[i]<cap*.53 else ',' if h[i]>.33 and h[i]>w[i]*1.19 else '.'
        elif c in '_':lab[i]='-'
    base=''.join(lab)
    if p and re.fullmatch(r'[0-9T]-[Ii1VlXxv]+[.]-',base):
        return base[0].replace('T','7')+'-'+base[2:-2].upper().replace('L','I').replace('1','I')+'.-'
    if p and base.count(':')>=2 and h[-1]<.79 and w[-1]>.43 and len(base)>5 and lab[-1] not in 'oO0':
        lab[-1]='*';base=''.join(lab)
    if p and len(base)>3 and lab[0] in '*#+' and h[0]<.72 and (s[0]-y)<.35*cap and w[0]>.40:
        lab[0]='*';base=''.join(lab)
    if not p and len(base)>4 and base[0] in 'Il' and h[1]<.25 and w[1]>.29 and (t[1]-y)/cap<1.03 and all(c in 'lIoO0123456789' for c in base[2:]):
        return 'I-'+''.join(str(q) for q in S[2:,52:62].argmax(1))
    a=num_word(S,lab,h,w,p,center)
    if a is not None:return a
    if base in ('—','-','~','*','+','(',')','%','(%)','.') or len(base)==1 and not base[0].isalnum():return base
    if len(base)==1 and base in 'Il':return '1'
    raw=S[:,:26];lower=S[:,26:52]
    for i,c in enumerate('abcdefghijklmnopqrstuvwxyz'):
        if c in 'cosuvwxzykp':
            raw[:,i]=np.maximum(raw[:,i],lower[:,i]-.025)
            lower[:,i]=np.maximum(lower[:,i],raw[:,i]-.025)
    for c,src,k in [('l','1I]',.045),('i','1!',.13),('g','8',.09),('o','0',.04),('s','8',.11),('a','&',.11)]:
        j=ord(c)-97
        lower[:,j]=np.maximum(lower[:,j],S[:,ix(src)].max(1)-k)
    if not p:
        lower-=.20*np.abs(w[:,None]-WIDTH[26:52])
        raw-=.18*np.abs(w[:,None]-WIDTH[:26])
    raw-=.52*np.maximum(0,.93-h[:,None])
    lower-=.36*np.maximum(0,np.abs(h[:,None]-HEIGHT[26:52])-.10)
    best=np.maximum(raw,lower).max(1)
    orig=S.max(1)
    out=list(base)
    letters=[]
    for i,c in enumerate(base):
        if c in '-—~/:;()[]+%*.,' and ((orig[i]-best[i]>.16 and not(p and h[i]>.68 and c in ',.+')) or c in '-—~' or c=='*' and i==0 or c==']' and i==len(base)-1):
            if c=='-' and h[i]>.62:letters.append(i)
            continue
        if c in ".,'\"" and h[i]<.63:continue
        if h[i]<.42:continue
        letters.append(i)
    if not letters:return base
    if len(base)>=4 and base[0]=='(' and base[-1]==')' and len(letters)>=3 and all(h[i]>.8 for i in letters) and raw[letters[0]].max()>.43:
        return '('+CH[raw[letters[0]].argmax()]+''.join(str(S[i,52:62].argmax()) for i in letters[1:])+')'
    R=raw[letters];L=lower[letters]
    combined=np.maximum(R,L)
    top=combined.argmax(1)
    # Select the case pattern from the cap height and the evidence for individual capitals.
    up=R.max(1);lo=L.max(1)
    capitals=allcaps or len(top)>=2 and ((np.sum(up-lo)>.017*len(top) and (h[letters]>.83).mean()>.77) or (np.sum(raw[letters].max(1)-lower[letters].max(1))>.02*len(top) and len(top)>=4 and (h[letters]>.68).mean()>.85))
    if len(top)==2 and lo[-1]-up[-1]>.14:capitals=False
    if p and (sum(h[letters]<.83)>=2 or sum(c.islower() for c in base)>.53*len(base)):capitals=False
    if capitals:W=R.copy()
    else:
        W=L.copy()
        if up[0]-.04>lo[0] or (h[letters[0]]>.84 and up[0]>=lo[0]-.03):W[0]=R[0]
    best_ids=W.argmax(1)
    a=best_ids
    matches=sum(letters[i]+1!=letters[i+1] for i in range(len(letters)-1))
    if voc and len(letters)>=2 and not matches:
        trial=voc.nearest(W)
        if trial is not None:
            cand,freq=trial
            cost=W.max(1)-W[np.arange(len(cand)),cand]
            if cost.sum()<.205+.045*len(letters)+.021*(freq-15) and cost.max()<.61:
                a=cand
    for j,i in enumerate(letters):
        uc=capitals or j==0 and (up[0]>lo[0]+.035 or (h[i]>.84 and up[0]>=lo[0]-.03 and a[0] not in ix('BDFHIKLT')))
        if not capitals and j==0 and a[0] in (15,9,6,24) and (s[i]-y>cap*.39 or p and a[0]==9 and h[i]>1.11):uc=False
        out[i]=chr((65 if uc else 97)+a[j])
    for i,c in enumerate(base):
        if c in 'éÉ' and S[i,CH.index(c)]>.43 and h[i]>.92:out[i]=c
    if p and base.endswith('.') and h[-1]>.42 and t[-1]>np.median(t)+cap*.12:out[-1]=','
    result=''.join(out)
    if '()' in result and any(c.isalpha() for c in result):
        result=re.sub(r'\(\)(?=[a-zA-Z])','O' if result.startswith('()') or capitals else 'o',result)
    if not p and h[-1]<.75 and base.endswith(')') and len(base)>4:
        j=len(base)-1
        while j>2 and h[j-1]<.68 and (base[j-1] in '0lI123456789' or h[j-1]<.69 and base[j-1] in 'oO'):j-=1
        if j<len(base)-1:result=result[:j]+''.join(str(S[i,52:62].argmax()) for i in range(j,len(base)-1))+')'
    return result
def line_data(row,sim,p):
    (y,b,raw,H),spans=row
    paths=[choose(v,sim,H,p,y,b) for v in spans]
    paths=[ps for ps in paths if ps]
    cap=1.3*p if p else H
    return y,b,cap,paths
def forward(row,sim,p,voc):
    y,b,H,paths=line_data(row,sim,p)
    if not paths:return ''
    cand=[token_decode(path,sim,H,p,voc,y,b) for path in paths]
    if p:
        cand=[v for i,v in enumerate(cand) if v!='.' or i==len(cand)-1]
    line=' '.join(filter(None,cand))
    line=re.sub(r'(?<=\d)~ +(?=\d)','~',line)
    line=re.sub(r'(?<=[A-Z])[~\-]{2,}(?=[A-Z])','—',line)
    line=re.sub(r'(?<=[a-z]) \. (?=[A-Z])',' • ',line)
    if line.startswith('[') and line.endswith('J'):line=line[:-1]+']'
    return line
def text(data,voc):
    p,rows,sim=data
    return '\n'.join(forward(row,sim,p,voc) if row else '' for row in rows)

