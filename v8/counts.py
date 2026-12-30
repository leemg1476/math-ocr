"""Optional general Korean character counts. No page, photo or evaluation file is read."""
import io,zipfile,sys,hashlib,re,math
from pathlib import Path
from collections import Counter
import numpy as np
URL="https://raw.githubusercontent.com/lovit/sejong_corpus/master/dictionary/tokentable/tokentable.zip"
ROOT=Path(__file__).resolve().parent.parent
def read(path=None):
    if path is None:
        import urllib.request
        with urllib.request.urlopen(URL,timeout=180) as f:buf=f.read()
    else:buf=Path(path).read_bytes()
    if hashlib.sha256(buf).hexdigest()!='fa1ce410026660a213c6c01320e1e36c9d225c5bac5b629ff736da483c4ae13a':raise ValueError('Source changed. Check file hash.')
    un,bi,tri=Counter(),Counter(),Counter()
    with zipfile.ZipFile(io.BytesIO(buf)) as z,z.open('tokentable_simple.txt') as f:
        for s in io.TextIOWrapper(f,encoding='utf-8'):
            a=s.rstrip().split('\t')
            if len(a)!=4:continue
            for word in re.findall('[가-힣]+',a[0]):
                w=' '+word+' ';weight=int(a[3])**.82
                for k,ch in enumerate(w[1:],1):
                    un[ch]+=weight
                    bi[w[k-1:k+1]]+=weight
                    if k>=2:tri[w[k-2:k+1]]+=weight
    out=ROOT/'v5cache'
    out.mkdir(exist_ok=True)
    with (out/'counts.tsv').open('w',encoding='utf-8',newline='\n') as f:
        for ctr,minv in [(un,1),(bi,2),(tri,8)]:
            for k,v in ctr.items():
                if v>=minv:f.write(k+'\t'+str(round(v,3))+'\n')
    print(len(un),len(bi),len(tri),flush=True)
if __name__=='__main__':read(*sys.argv[1:])

