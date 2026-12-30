from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
import json,unicodedata,csv,sys,statistics as st,collections,re,hashlib
ROOT=Path(__file__).resolve().parent.parent
CASES=json.loads((ROOT/'v8'/'final.json').read_text(encoding='utf-8-sig'))
CASES+=json.loads((ROOT/'v8'/'holdout.json').read_text(encoding='utf-8-sig'))
def norm(s):
    return unicodedata.normalize('NFC',s.replace('\r\n','\n').replace('\r','\n'))
def no_ws(s):return ''.join(s.split())
def category(c):
    if '가'<=c<='힣':return 'ko'
    if c.isascii() and c.isalpha():return 'latin'
    if '0'<=c<='9':return 'digit'
    if c==' ':return 'space'
    if c=='\n':return 'LF'
    return 'other'
cats=['ko','latin','digit','space','LF','other']
def metric(ref,hyp):
    r,h=norm(ref),norm(hyp)
    a,b=no_ws(r),no_ws(h)
    ops=L.editops(r,h)
    eq=''.join(r[z.src_start:z.src_end] for z in ops.as_opcodes() if z.tag=='equal')
    z=dict(n=len(r),pred=len(h),err=len(ops),plain=len(a),plain_err=L.distance(a,b),lines=r.count('\n')+1,
           exact_lines=Lcs_lines(r,h))
    for k,s in [('ref',r),('out',h),('match',eq)]:
        ctr=collections.Counter(map(category,s))
        for c in cats:z[c+'_'+k]=ctr[c]
    ct=collections.Counter(t.tag for t in ops)
    for op in ['delete','insert','replace']:z[op]=ct[op]
    return z
def Lcs_lines(r,h):
    from rapidfuzz.distance import LCSseq
    return LCSseq.similarity(r.split('\n'),h.split('\n'))
def add(z):
    z['strict']=round(100*(1-z['err']/z['n']),4)
    z['no_ws']=round(100*(1-z['plain_err']/z['plain']),4)
    for c in cats:
        s=z[c+'_ref']+z[c+'_out']
        z[c+'_f1']=round(200*z[c+'_match']/s,4) if s else None
    return z
def reference(cid):
    return (ROOT/'scanref'/f'{cid}.txt').read_text(encoding='utf-8-sig').removesuffix('\n')
