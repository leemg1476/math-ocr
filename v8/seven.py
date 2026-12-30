"""Self-contained page recognizer. No external OCR or page-specific information."""
from adaptive import Adaptive
from readlatin import Index, Vocab, prepare, pitch, parse, forward, text, scale_lines
import re
import numpy as np

is_kr=re.compile('[가-힣]')
numerical=re.compile(r'^[0-9IlO.,:()/%+*~\-]+$')
def combine(old,new):
    nk=len(is_kr.findall(old))
    if not nk:return new or old
    a,b=old.split(),new.split()
    if nk==1 and len(a)>2 and len(a)==len(b) and is_kr.fullmatch(a[0]) and sum(c.isalpha() for c in new)>6:
        return ' '.join(a[:1]+b[1:])
    if len(a)!=len(b):return old
    out=[]
    for first,second in zip(a,b):
        if is_kr.search(first):
            # Thin pairs of numerals often become one n-shaped component.
            mm=re.match(r'^[nN](?=[가-힣])',first)
            if mm and re.match(r'^[1Il][1Il]',second):first='11'+first[1:]
            out.append(first)
        elif numerical.fullmatch(second) and any(c.isdigit() for c in second):
            if first in ('-','~') or re.fullmatch(r'\d+[.,]\d+',first) and '.' not in second:out.append(first)
            else:out.append(second)
        elif re.search('[a-zA-Z]{2}',first) and re.fullmatch('[a-zA-Z]{2,}',second):out.append(second)
        else:out.append(first)
    return ' '.join(out)
class Seven(Adaptive):
    def __init__(self,prior=True):
        super().__init__(prior=prior)
        self.index=Index()
        self.vocab=Vocab() if prior else None
    def page(self,gray):
        self.info={}
        raw=prepare(gray)
        groups=scale_lines(raw[1],raw[2])
        p=pitch(groups)
        if p:
            self.info={'pitch':round(p,3)}
            return text(parse(self.index,raw,p),self.vocab)
        prev=super().page(gray)
        lines=prev.split('\n')
        # Avoid changing the vertical segmentation of a Korean page on a disagreement.
        if len(lines)!=len(groups) and is_kr.search(prev):return prev
        english=sum(len(is_kr.findall(s)) for s in lines)<.015*len(prev)
        if english:return text(parse(self.index,raw,0),self.vocab)
        def needs(s):
            return (len(is_kr.findall(s))<=1 or len(re.findall('[a-zA-Z0-9]',s))>=3 or
                    bool(re.search('[nN][가-힣]',s)))
        selected={i for i,line in enumerate(lines) if needs(line)}
        p,rows,sim=parse(self.index,raw,0,selected)
        for i in selected:
            lines[i]=combine(lines[i],forward(rows[i],sim,p,self.vocab))
        return '\n'.join(lines)

