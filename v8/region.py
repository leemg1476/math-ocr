from calibrate import *
from readlatin import num_word
def proportional(row,sim,voc):
    y,b,H,paths=line_data(row,sim,0)
    if not paths:return '',[]
    cand=[]
    for path in paths:
        box,k=zip(*path)
        x,s,r,t=np.array(box).T
        v=token_decode(path,sim,H,0,voc,y,b)
        labels=''.join(A[sim[list(k)].argmax(1)])
        # A word immediately followed by a numerical range or an equation needs two decoders.
        mm=re.fullmatch(r"([a-zA-Z]{2,})([(]|=+)([0-9OlI.,~]+)",labels)
        if mm and any(c.isdigit() for c in mm[3]):
            prefix=token_decode(path[:len(mm[1])],sim,H,0,voc,y,b)
            value=mm[3].translate(str.maketrans('OlI','011'))
            v=prefix+mm[2][0]+value
        if re.fullmatch(r"[0-9]+[.][0-9]{3}[(].*",v) and len(path)==len(v):
            i=v.index('.')
            if labels[i]==',' or (t[i]-s[i])>.32*H:v=v[:i]+','+v[i+1:]
        if len(k)==1 and (r-x)[0]<H*.42 and (t-s)[0]>H*.67 and v in (']','I','l','!'):v='1'
        if len(k)==1 and (r-x)[0]>H*.53 and (t-s)[0]<H*.25 and v=='~':v='-'
        if v and cand and x[0]-cand[-1][2]<H*.55:
            prev=cand[-1][0]
            if (prev.endswith('.') and prev[:-1].isdigit() and v[0].isdigit() or prev.isdigit() and v[0].isdigit() and (prev.endswith('1') or v[0]=='1') or prev.isdigit() and re.fullmatch(r'\.\d+\)?',v)):
                v=cand.pop()[0]+v
        if v:cand.append((v,x[0],r[-1],np.median(t)))
    v=' '.join(c[0] for c in cand)
    v=re.sub(r'(?<=\d)~ +(?=\d)','~',v)
    v=re.sub(r'(?<=[A-Z])[~\-]{2,}(?=[A-Z])','—',v)
    v=re.sub(r'(?<=[a-z]) \. (?=[A-Z])',' • ',v)
    if v.startswith('[') and v.endswith('J'):v=v[:-1]+']'
    v=re.sub(r'(?<![a-zA-Z])\[\)(?=[a-z])','D',v)
    return v,cand

class Region(Plus):
    def page(self,gray):
        self.info={}
        raw=prepare(gray)
        groups=scale_lines(raw[1],raw[2])
        p=pitch(groups)
        if p:
            if len(groups)>=9:
                H=np.median([g[-1] for g in groups])
                # If there are two blocks with different periods, re-estimate skew and pitch separately.
                for j in range(4,len(groups)-3):
                    prev,nxt=groups[j-1][1],groups[j][0]
                    if nxt-prev<6*H:continue
                    u,v=pitch(groups[:j]),pitch(groups[j:])
                    if not u or not v or abs(u-v)<.085*p:continue
                    cut=(prev+nxt)//2
                    chunks=[]
                    for a in (gray[:cut],gray[cut:]):
                        dark=a<120
                        # Dark edge left by the scanner outside the printed page.
                        border=np.flatnonzero(dark.mean(1)>.62)
                        stop=int(min((x for x in border if x>.92*len(a)),default=len(a)))
                        border=np.flatnonzero(dark.mean(0)>.46)
                        right=int(min((x for x in border if x>.96*a.shape[1]),default=a.shape[1]))
                        if right<a.shape[1]:right-=3
                        if stop<len(a):stop-=3
                        sub=prepare(a[:stop,:right])
                        step=pitch(scale_lines(sub[1],sub[2]))
                        if not step:break
                        chunks.append(fixed(parse(self.index,clean(sub,step),step),self.vocab))
                    if len(chunks)==2:
                        self.info={'block_pitch':[round(u,3),round(v,3)]}
                        return '\n'.join(chunks)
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
            if len(lines[i])>12 and len(re.sub('[~—_ .-]','',lines[i]))<.32*len(lines[i]):lines[i]=''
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

