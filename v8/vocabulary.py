"""Optional word frequency index, no evaluation text used."""
from roman_index import *
import sys
url='https://norvig.com/ngrams/count_1w.txt'
def build(path=None):
    if path is None:
        from urllib.request import urlopen
        b=urlopen(url,timeout=120).read()
    else:b=Path(path).read_bytes()
    assert hashlib.sha256(b).hexdigest()=='51df159fd3de12b20e403c108f526e96dbd723d9cabdd5f17955cdc16059e690'
    groups={}
    for i,line in enumerate(b.decode('utf8').splitlines()):
        if i>210000:break
        word,n=line.split()
        if not (2<=len(word)<=21 and word.isascii() and word.isalpha()):continue
        if (len(word)==2 and i>5500) or (len(word)==3 and i>35000):continue
        groups.setdefault(len(word),[]).append((word,int(n)))
    arr={}
    for k,pairs in groups.items():
        arr['w'+str(k)]=np.frombuffer(''.join(w for w,c in pairs).encode(),np.uint8).reshape(-1,k)-ord('a')
        arr['n'+str(k)]=np.log(np.array([c for w,c in pairs],'f'))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'frequency.npz',**arr)
    print('words',sum(len(v) for v in groups.values()))
class Vocab:
    def __init__(self):
        with np.load(OUT/'frequency.npz') as d:self.index={i:(d['w'+str(i)],d['n'+str(i)]) for i in range(2,22) if 'w'+str(i) in d}
    def nearest(self,a):
        n=len(a)
        if n not in self.index:return None
        X,f=self.index[n]
        score=np.zeros(len(X),'f')
        for i,row in enumerate(a):score+=row[X[:,i]]
        idx=np.argmax(score+.017*(f-15))
        return X[idx].astype(int),float(f[idx])
if __name__=='__main__':build(*sys.argv[1:])

